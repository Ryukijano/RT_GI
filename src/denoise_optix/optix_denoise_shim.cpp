// C ABI around the OptiX built-in AI denoiser, for offline use from Python (see optix_denoiser.py).
//
// One handle owns one denoiser of fixed size. Host float32 images go in, the denoised image comes out.
// Row 0 is the top of the image. Functions return 0 on success; odn_last_error() explains a failure.
//
// Built against the OptiX 9.0.0 headers (ABI 105), the newest public tag that driver 580 accepts.

#include <cuda.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>

#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <string>

#define ODN_API extern "C" __attribute__((visibility("default")))

namespace {

thread_local std::string g_error;

struct Denoiser {
    unsigned width = 0, height = 0;
    bool temporal = false;
    bool have_history = false;
    int cur = 0;  // which of the double-buffered images the next frame writes

    CUdevice device = 0;
    CUcontext context = nullptr;
    CUstream stream = nullptr;
    CUevent invoke_start = nullptr, invoke_end = nullptr;
    OptixDeviceContext optix = nullptr;
    OptixDenoiser denoiser = nullptr;
    OptixDenoiserSizes sizes = {};
    CUdeviceptr color = 0, albedo = 0, normal = 0, flow = 0, state = 0, scratch = 0;
    CUdeviceptr output[2] = {}, internal_guide[2] = {};
    std::string log;  // OptiX warnings and errors since the last API call
};

void log_callback(unsigned level, const char* tag, const char* message, void* user) {
    if (level <= 3) static_cast<Denoiser*>(user)->log += std::string(" [") + tag + "] " + message;
}

void check_cuda(CUresult r, const char* what) {
    if (r == CUDA_SUCCESS) return;
    const char* name = nullptr;
    cuGetErrorName(r, &name);
    throw std::runtime_error(std::string(what) + ": " + (name ? name : std::to_string(r)));
}

void check_optix(OptixResult r, const char* what, const Denoiser* d) {
    if (r == OPTIX_SUCCESS) return;
    // optixGetErrorName needs a loaded function table, which a failed optixInit does not provide.
    const char* name = OPTIX_FUNCTION_TABLE_SYMBOL.optixGetErrorName ? optixGetErrorName(r) : "optixInit failed";
    throw std::runtime_error(std::string(what) + ": " + name + " (" + std::to_string(r) + ")" + d->log);
}

// Creating a context opens OptiX's per-user cache in /var/tmp. The denoiser stores nothing there, so keep it closed,
// but only for this context: other OptiX users in the process keep their setting.
struct CacheOff {
    const bool active = !std::getenv("OPTIX_CACHE_MAXSIZE");
    CacheOff() {
        if (active) setenv("OPTIX_CACHE_MAXSIZE", "0", 1);
    }
    ~CacheOff() {
        if (active) unsetenv("OPTIX_CACHE_MAXSIZE");
    }
};

#define CU(call) check_cuda(call, #call)
#define OX(call) check_optix(call, #call, d)

// Runs f with the denoiser's CUDA context current, so the caller's own context is left untouched.
template <class F>
int guarded(Denoiser* d, F&& f) {
    g_error.clear();
    d->log.clear();
    bool pushed = false;
    try {
        if (d->context) {
            CU(cuCtxPushCurrent(d->context));
            pushed = true;
        }
        f();
    } catch (const std::exception& e) {
        g_error = e.what();
    }
    CUcontext popped;
    if (pushed) cuCtxPopCurrent(&popped);
    return g_error.empty() ? 0 : -1;
}

OptixImage2D image(const Denoiser* d, CUdeviceptr data, OptixPixelFormat format, unsigned pixel_bytes) {
    return {data, d->width, d->height, d->width * pixel_bytes, pixel_bytes, format};
}

}  // namespace

ODN_API const char* odn_last_error() { return g_error.c_str(); }

ODN_API int odn_destroy(Denoiser* d) {
    if (!d) return 0;
    const int result = guarded(d, [&] {
        if (d->stream) cuStreamSynchronize(d->stream);
        if (d->denoiser) optixDenoiserDestroy(d->denoiser);
        if (d->optix) optixDeviceContextDestroy(d->optix);
        for (CUdeviceptr p : {d->color, d->albedo, d->normal, d->flow, d->state, d->scratch, d->output[0], d->output[1],
                              d->internal_guide[0], d->internal_guide[1]})
            if (p) cuMemFree(p);
        for (CUevent e : {d->invoke_start, d->invoke_end})
            if (e) cuEventDestroy(e);
        if (d->stream) cuStreamDestroy(d->stream);
    });
    if (d->context) cuDevicePrimaryCtxRelease(d->device);
    delete d;
    return result;
}

// Returns nullptr on failure.
ODN_API Denoiser* odn_create(int width, int height, int temporal, int aov) {
    auto* d = new Denoiser;
    d->width = width;
    d->height = height;
    d->temporal = temporal != 0;

    int failed = guarded(d, [&] {
        CU(cuInit(0));
        CU(cuDeviceGet(&d->device, 0));
        CU(cuDevicePrimaryCtxRetain(&d->context, d->device));
    });
    failed = failed || guarded(d, [&] {
        CU(cuStreamCreate(&d->stream, CU_STREAM_DEFAULT));
        CU(cuEventCreate(&d->invoke_start, CU_EVENT_DEFAULT));
        CU(cuEventCreate(&d->invoke_end, CU_EVENT_DEFAULT));

        OX(optixInit());
        OptixDeviceContextOptions context_options = {};
        context_options.logCallbackFunction = log_callback;
        context_options.logCallbackData = d;
        context_options.logCallbackLevel = 3;
        {
            CacheOff cache_off;
            OX(optixDeviceContextCreate(d->context, &context_options, &d->optix));
        }

        const OptixDenoiserModelKind kind =
            d->temporal ? (aov ? OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV : OPTIX_DENOISER_MODEL_KIND_TEMPORAL)
                        : (aov ? OPTIX_DENOISER_MODEL_KIND_AOV : OPTIX_DENOISER_MODEL_KIND_HDR);
        OptixDenoiserOptions options = {};
        options.guideAlbedo = 1;
        options.guideNormal = 1;
        OX(optixDenoiserCreate(d->optix, kind, &options, &d->denoiser));
        OX(optixDenoiserComputeMemoryResources(d->denoiser, d->width, d->height, &d->sizes));

        const size_t pixels = size_t(d->width) * d->height;
        CU(cuMemAlloc(&d->state, d->sizes.stateSizeInBytes));
        CU(cuMemAlloc(&d->scratch, d->sizes.withoutOverlapScratchSizeInBytes));
        for (CUdeviceptr* p : {&d->color, &d->albedo, &d->normal, &d->output[0]})
            CU(cuMemAlloc(p, pixels * 3 * sizeof(float)));
        if (d->temporal) {
            CU(cuMemAlloc(&d->flow, pixels * 2 * sizeof(float)));
            CU(cuMemAlloc(&d->output[1], pixels * 3 * sizeof(float)));
            if (d->sizes.internalGuideLayerPixelSizeInBytes)  // 0 for the TEMPORAL model, which has no such layer
                for (CUdeviceptr& p : d->internal_guide)
                    CU(cuMemAlloc(&p, pixels * d->sizes.internalGuideLayerPixelSizeInBytes));
        }
        OX(optixDenoiserSetup(d->denoiser, d->stream, d->width, d->height, d->state, d->sizes.stateSizeInBytes,
                              d->scratch, d->sizes.withoutOverlapScratchSizeInBytes));
        CU(cuStreamSynchronize(d->stream));
    });
    if (failed) {
        const std::string error = g_error;
        odn_destroy(d);
        g_error = error;
        return nullptr;
    }
    return d;
}

// Forget the previous frame: the next denoise starts a new sequence.
ODN_API void odn_reset(Denoiser* d) { d->have_history = false; }

// color, albedo, normal, out: height x width x 3. flow: height x width x 2, current minus previous position in
// pixels, +x right and +y down; may be null (no motion) and is ignored on the first frame of a sequence.
// ms receives {GPU time of the invoke, host wall time of the invoke including the final synchronise}.
ODN_API int odn_denoise(Denoiser* d, const float* color, const float* albedo, const float* normal, const float* flow,
                        float* out, double ms[2]) {
    const int failed = guarded(d, [&] {
        const size_t rgb_bytes = size_t(d->width) * d->height * 3 * sizeof(float);
        const size_t flow_bytes = size_t(d->width) * d->height * 2 * sizeof(float);
        const unsigned guide_pixel = unsigned(d->sizes.internalGuideLayerPixelSizeInBytes);
        const bool first = !d->have_history;
        const int cur = d->cur, prev = d->temporal ? 1 - cur : cur;

        CU(cuMemcpyHtoD(d->color, color, rgb_bytes));
        CU(cuMemcpyHtoD(d->albedo, albedo, rgb_bytes));
        CU(cuMemcpyHtoD(d->normal, normal, rgb_bytes));

        OptixDenoiserGuideLayer guide = {};
        guide.albedo = image(d, d->albedo, OPTIX_PIXEL_FORMAT_FLOAT3, 3 * sizeof(float));
        guide.normal = image(d, d->normal, OPTIX_PIXEL_FORMAT_FLOAT3, 3 * sizeof(float));
        OptixDenoiserLayer layer = {};
        layer.input = image(d, d->color, OPTIX_PIXEL_FORMAT_FLOAT3, 3 * sizeof(float));
        layer.output = image(d, d->output[cur], OPTIX_PIXEL_FORMAT_FLOAT3, 3 * sizeof(float));
        // Exposure pointers stay null: OptiX then derives the exposure from the input. On driver 580.173.02 this gives
        // the same bits as passing the results of optixDenoiserComputeIntensity and optixDenoiserComputeAverageColor.
        OptixDenoiserParams params = {};

        if (d->temporal) {
            // A new sequence needs zero flow, a zeroed internal guide layer and the noisy image as previous output.
            if (first || !flow)
                CU(cuMemsetD8(d->flow, 0, flow_bytes));
            else
                CU(cuMemcpyHtoD(d->flow, flow, flow_bytes));
            guide.flow = image(d, d->flow, OPTIX_PIXEL_FORMAT_FLOAT2, 2 * sizeof(float));
            if (guide_pixel) {
                if (first) CU(cuMemsetD8(d->internal_guide[prev], 0, size_t(d->width) * d->height * guide_pixel));
                guide.previousOutputInternalGuideLayer =
                    image(d, d->internal_guide[prev], OPTIX_PIXEL_FORMAT_INTERNAL_GUIDE_LAYER, guide_pixel);
                guide.outputInternalGuideLayer =
                    image(d, d->internal_guide[cur], OPTIX_PIXEL_FORMAT_INTERNAL_GUIDE_LAYER, guide_pixel);
            }
            layer.previousOutput =
                first ? layer.input : image(d, d->output[prev], OPTIX_PIXEL_FORMAT_FLOAT3, 3 * sizeof(float));
            params.temporalModeUsePreviousLayers = first ? 0 : 1;
        }
        CU(cuStreamSynchronize(d->stream));
        const auto start = std::chrono::steady_clock::now();
        CU(cuEventRecord(d->invoke_start, d->stream));
        OX(optixDenoiserInvoke(d->denoiser, d->stream, &params, d->state, d->sizes.stateSizeInBytes, &guide, &layer, 1,
                               0, 0, d->scratch, d->sizes.withoutOverlapScratchSizeInBytes));
        CU(cuEventRecord(d->invoke_end, d->stream));
        CU(cuStreamSynchronize(d->stream));
        const std::chrono::duration<double, std::milli> wall = std::chrono::steady_clock::now() - start;

        float invoke_ms = 0;
        CU(cuEventElapsedTime(&invoke_ms, d->invoke_start, d->invoke_end));
        ms[0] = invoke_ms;
        ms[1] = wall.count();

        CU(cuMemcpyDtoH(out, d->output[cur], rgb_bytes));
        d->cur = prev;
        d->have_history = d->temporal;
    });
    if (failed) d->have_history = false;
    return failed;
}
