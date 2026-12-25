// Offline DLSS Ray Reconstruction through the CUDA entry points of the NGX SDK.
//
// The driver core on this machine (libnvidia-ngx.so.1, 580.173.02) exports
// CUDA Init_ProjectID, CreateFeature, EvaluateFeature and Shutdown, but none of the
// per-device variants (Init_Ext1, CreateFeature1, Shutdown1), so only the first set is used.
#include "dlssrr_cuda.h"

#include <cuda.h>

#include <nvsdk_ngx.h>
#include <nvsdk_ngx_helpers.h>
#include <nvsdk_ngx_helpers_dlssd_cuda.h>

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace {

// Made-up identifier. NGX only checks that a CUSTOM-engine project id looks like a GUID.
constexpr const char *kProjectId = "5f0c2b1e-7a44-4d0b-9c61-2e8d3a9f1b70";
constexpr const char *kEngineVersion = "1.0.0";
constexpr unsigned kCudaErrorBase = 0xCDA00000u;

std::string g_error;
std::mutex g_log_mutex;
FILE *g_log = nullptr;
CUdevice g_device = 0;
CUcontext g_context = nullptr;
int g_init_count = 0;

unsigned fail(unsigned code, const char *format, ...)
{
    char buffer[1024];
    va_list args;
    va_start(args, format);
    vsnprintf(buffer, sizeof(buffer), format, args);
    va_end(args);
    g_error = buffer;
    return code;
}

unsigned cudaFail(CUresult result, const char *what)
{
    const char *name = nullptr;
    cuGetErrorName(result, &name);
    return fail(kCudaErrorBase | unsigned(result), "%s: %s", what, name ? name : "unknown CUDA error");
}

unsigned ngxFail(NVSDK_NGX_Result result, const char *what)
{
    return fail(unsigned(result), "%s: %s (0x%08X)", what, dlssrr_result_name(unsigned(result)), unsigned(result));
}

#define CU_TRY(call)                                      \
    do {                                                  \
        CUresult cu_result_ = (call);                     \
        if (cu_result_ != CUDA_SUCCESS)                   \
            return cudaFail(cu_result_, #call);           \
    } while (0)

#define NGX_TRY(call)                                     \
    do {                                                  \
        NVSDK_NGX_Result ngx_result_ = (call);            \
        if (ngx_result_ != NVSDK_NGX_Result_Success)      \
            return ngxFail(ngx_result_, #call);           \
    } while (0)

struct ContextScope {
    ContextScope() { cuCtxPushCurrent(g_context); }
    ~ContextScope() { CUcontext popped; cuCtxPopCurrent(&popped); }
};

void ngxLog(const char *message, NVSDK_NGX_Logging_Level level, NVSDK_NGX_Feature source)
{
    std::lock_guard<std::mutex> lock(g_log_mutex);
    if (!g_log)
        return;
    size_t n = strlen(message);
    fprintf(g_log, "[level %d][source %d] %s%s", int(level), int(source), message,
            (n && message[n - 1] == '\n') ? "" : "\n");
    fflush(g_log);
}

double nowMs()
{
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// One image as a CUDA array. NGX reads inputs through a CUtexObject (point filter, clamp,
// unnormalised coordinates) and writes the output through a CUsurfObject.
struct Image {
    CUarray array = nullptr;
    CUtexObject texture = 0;
    CUsurfObject surface = 0;
    int width = 0, height = 0, channels = 0;

    unsigned create(int w, int h, int c)
    {
        width = w, height = h, channels = c;
        CUDA_ARRAY3D_DESCRIPTOR desc{};
        desc.Width = size_t(w);
        desc.Height = size_t(h);
        desc.Format = CU_AD_FORMAT_FLOAT;
        desc.NumChannels = unsigned(c);
        desc.Flags = CUDA_ARRAY3D_SURFACE_LDST;
        CU_TRY(cuArray3DCreate(&array, &desc));

        CUDA_RESOURCE_DESC resource{};
        resource.resType = CU_RESOURCE_TYPE_ARRAY;
        resource.res.array.hArray = array;
        CUDA_TEXTURE_DESC sampler{};
        sampler.addressMode[0] = sampler.addressMode[1] = sampler.addressMode[2] = CU_TR_ADDRESS_MODE_CLAMP;
        sampler.filterMode = CU_TR_FILTER_MODE_POINT;
        CU_TRY(cuTexObjectCreate(&texture, &resource, &sampler, nullptr));
        CU_TRY(cuSurfObjectCreate(&surface, &resource));
        return 1;
    }

    void destroy()
    {
        if (surface) cuSurfObjectDestroy(surface);
        if (texture) cuTexObjectDestroy(texture);
        if (array) cuArrayDestroy(array);
        *this = Image{};
    }
};

struct Feature {
    DlssRRCreate desc{};
    CUstream stream = nullptr;
    CUevent begin = nullptr, end = nullptr;
    NVSDK_NGX_Parameter *params = nullptr;
    NVSDK_NGX_Handle *handle = nullptr;
    Image color, diffuse, specular, normal, roughness, depth, motion, specularMotion, hitDistance, output;
    float *staging = nullptr;  // pinned, large enough for one RGBA32F image of either size
    float worldToView[16]{}, viewToClip[16]{};

    ~Feature()
    {
        if (handle) NVSDK_NGX_CUDA_ReleaseFeature(handle);
        if (params) NVSDK_NGX_CUDA_DestroyParameters(params);
        for (Image *image : {&color, &diffuse, &specular, &normal, &roughness, &depth, &motion, &specularMotion,
                             &hitDistance, &output})
            image->destroy();
        if (staging) cuMemFreeHost(staging);
        if (begin) cuEventDestroy(begin);
        if (end) cuEventDestroy(end);
        if (stream) cuStreamDestroy(stream);
    }
};

// Copies a packed host image into an array, padding 3-channel data to RGBA.
unsigned upload(Feature &f, Image &image, const float *source, int sourceChannels)
{
    const size_t pixels = size_t(image.width) * size_t(image.height);
    if (sourceChannels == image.channels) {
        memcpy(f.staging, source, pixels * size_t(image.channels) * sizeof(float));
    } else {
        for (size_t i = 0; i < pixels; ++i) {
            f.staging[4 * i + 0] = source[3 * i + 0];
            f.staging[4 * i + 1] = source[3 * i + 1];
            f.staging[4 * i + 2] = source[3 * i + 2];
            f.staging[4 * i + 3] = 1.0f;
        }
    }
    CUDA_MEMCPY2D copy{};
    copy.srcMemoryType = CU_MEMORYTYPE_HOST;
    copy.srcHost = f.staging;
    copy.srcPitch = size_t(image.width) * size_t(image.channels) * sizeof(float);
    copy.dstMemoryType = CU_MEMORYTYPE_ARRAY;
    copy.dstArray = image.array;
    copy.WidthInBytes = copy.srcPitch;
    copy.Height = size_t(image.height);
    CU_TRY(cuMemcpy2D(&copy));
    return 1;
}

unsigned download(Feature &f, const Image &image, float *target)
{
    CUDA_MEMCPY2D copy{};
    copy.srcMemoryType = CU_MEMORYTYPE_ARRAY;
    copy.srcArray = image.array;
    copy.dstMemoryType = CU_MEMORYTYPE_HOST;
    copy.dstHost = f.staging;
    copy.dstPitch = size_t(image.width) * 4 * sizeof(float);
    copy.WidthInBytes = copy.dstPitch;
    copy.Height = size_t(image.height);
    CU_TRY(cuMemcpy2D(&copy));
    const size_t pixels = size_t(image.width) * size_t(image.height);
    for (size_t i = 0; i < pixels; ++i) {
        target[3 * i + 0] = f.staging[4 * i + 0];
        target[3 * i + 1] = f.staging[4 * i + 1];
        target[3 * i + 2] = f.staging[4 * i + 2];
    }
    return 1;
}

// Nearest documented mode for the requested scale (guide section 3.2).
NVSDK_NGX_PerfQuality_Value qualityFromScale(const DlssRRCreate &d)
{
    const float scale = float(d.render_w) / float(d.out_w);
    if (scale > 0.99f) return NVSDK_NGX_PerfQuality_Value_DLAA;
    if (scale > 0.62f) return NVSDK_NGX_PerfQuality_Value_MaxQuality;
    if (scale > 0.54f) return NVSDK_NGX_PerfQuality_Value_Balanced;
    if (scale > 0.42f) return NVSDK_NGX_PerfQuality_Value_MaxPerf;
    return NVSDK_NGX_PerfQuality_Value_UltraPerformance;
}

// NGX core launches nvidia-ngx-updater on every init. allow_ngx_updater = false, documented in the driver
// README (chapter "NGX") together with __NGX_CONF_FILE, does not stop the launch: the core log still reports
// it. Under strace the launched updater opened no internet socket with this setting. The point is to avoid
// network requests and a model that changes between two measurements.
// A configuration file chosen by the caller is respected.
void disableUpdater(const std::string &log_dir)
{
    if (getenv("__NGX_CONF_FILE"))
        return;
    const std::string path = log_dir + "/nvidia-ngx-conf.json";
    if (FILE *file = fopen(path.c_str(), "w")) {
        fprintf(file,
                "{\n  \"file_format_version\": \"1.0.0\",\n  \"ngx_models_path\": \"%s\",\n"
                "  \"allow_ngx_updater\": false\n}\n",
                log_dir.c_str());
        fclose(file);
        setenv("__NGX_CONF_FILE", path.c_str(), 0);
    }
}

std::wstring widen(const char *text)
{
    return std::wstring(text, text + strlen(text));  // ASCII paths only
}

}  // namespace

extern "C" const char *dlssrr_last_error(void) { return g_error.c_str(); }

extern "C" const char *dlssrr_result_name(unsigned result)
{
    switch (result) {
#define NAME(x) case unsigned(x): return #x;
        NAME(NVSDK_NGX_Result_Success)
        NAME(NVSDK_NGX_Result_Fail)
        NAME(NVSDK_NGX_Result_FAIL_FeatureNotSupported)
        NAME(NVSDK_NGX_Result_FAIL_PlatformError)
        NAME(NVSDK_NGX_Result_FAIL_FeatureAlreadyExists)
        NAME(NVSDK_NGX_Result_FAIL_FeatureNotFound)
        NAME(NVSDK_NGX_Result_FAIL_InvalidParameter)
        NAME(NVSDK_NGX_Result_FAIL_ScratchBufferTooSmall)
        NAME(NVSDK_NGX_Result_FAIL_NotInitialized)
        NAME(NVSDK_NGX_Result_FAIL_UnsupportedInputFormat)
        NAME(NVSDK_NGX_Result_FAIL_RWFlagMissing)
        NAME(NVSDK_NGX_Result_FAIL_MissingInput)
        NAME(NVSDK_NGX_Result_FAIL_UnableToInitializeFeature)
        NAME(NVSDK_NGX_Result_FAIL_OutOfDate)
        NAME(NVSDK_NGX_Result_FAIL_OutOfGPUMemory)
        NAME(NVSDK_NGX_Result_FAIL_UnsupportedFormat)
        NAME(NVSDK_NGX_Result_FAIL_UnableToWriteToAppDataPath)
        NAME(NVSDK_NGX_Result_FAIL_UnsupportedParameter)
        NAME(NVSDK_NGX_Result_FAIL_Denied)
        NAME(NVSDK_NGX_Result_FAIL_NotImplemented)
#undef NAME
    }
    return (result & 0xFFF00000u) == kCudaErrorBase ? "CUDA error" : "unknown result";
}

extern "C" unsigned dlssrr_init(const char *feature_dir, const char *log_dir, int log_level)
{
    if (g_init_count > 0) {
        ++g_init_count;
        return 1;
    }
    CU_TRY(cuInit(0));
    CU_TRY(cuDeviceGet(&g_device, 0));
    CU_TRY(cuDevicePrimaryCtxRetain(&g_context, g_device));
    ContextScope scope;

    if (log_level > 0 && !g_log)
        g_log = fopen((std::string(log_dir) + "/ngx_callback.log").c_str(), "w");

    disableUpdater(log_dir);

    const std::wstring features = widen(feature_dir), logs = widen(log_dir);
    const wchar_t *paths[] = {features.c_str()};
    NVSDK_NGX_FeatureCommonInfo info{};
    info.PathListInfo.Path = paths;
    info.PathListInfo.Length = 1;
    info.LoggingInfo.LoggingCallback = ngxLog;
    info.LoggingInfo.MinimumLoggingLevel = NVSDK_NGX_Logging_Level(std::clamp(log_level, 0, 2));
    // The other sinks include stdout, which would mix with the output of the calling program.
    info.LoggingInfo.DisableOtherLoggingSinks = g_log != nullptr;

    NVSDK_NGX_Result result = NVSDK_NGX_CUDA_Init_with_ProjectID(
        kProjectId, NVSDK_NGX_ENGINE_TYPE_CUSTOM, kEngineVersion, logs.c_str(), &info);
    if (result != NVSDK_NGX_Result_Success) {
        unsigned code = ngxFail(result, "NVSDK_NGX_CUDA_Init_with_ProjectID");
        cuDevicePrimaryCtxRelease(g_device);
        g_context = nullptr;
        return code;
    }
    g_init_count = 1;
    return 1;
}

extern "C" unsigned dlssrr_shutdown(void)
{
    if (g_init_count == 0)
        return fail(unsigned(NVSDK_NGX_Result_FAIL_NotInitialized), "dlssrr_shutdown: not initialised");
    if (--g_init_count > 0)
        return 1;
    NVSDK_NGX_Result result;
    {
        ContextScope scope;
        result = NVSDK_NGX_CUDA_Shutdown();
    }
    cuDevicePrimaryCtxRelease(g_device);
    g_context = nullptr;
    return result == NVSDK_NGX_Result_Success ? 1 : ngxFail(result, "NVSDK_NGX_CUDA_Shutdown");
}

extern "C" unsigned dlssrr_caps(DlssRRCaps *out)
{
    *out = DlssRRCaps{};
    if (!g_init_count)
        return fail(unsigned(NVSDK_NGX_Result_FAIL_NotInitialized), "dlssrr_caps: not initialised");
    ContextScope scope;
    NVSDK_NGX_Parameter *params = nullptr;
    NGX_TRY(NVSDK_NGX_CUDA_GetCapabilityParameters(&params));
    int initResult = 0;
    out->get_available = params->Get(NVSDK_NGX_Parameter_SuperSamplingDenoising_Available, &out->available);
    out->get_needs_driver = params->Get(NVSDK_NGX_Parameter_SuperSamplingDenoising_NeedsUpdatedDriver, &out->needs_updated_driver);
    params->Get(NVSDK_NGX_Parameter_SuperSamplingDenoising_MinDriverVersionMajor, &out->min_driver_major);
    params->Get(NVSDK_NGX_Parameter_SuperSamplingDenoising_MinDriverVersionMinor, &out->min_driver_minor);
    out->get_init_result = params->Get(NVSDK_NGX_Parameter_SuperSamplingDenoising_FeatureInitResult, &initResult);
    out->feature_init_result = unsigned(initResult);
    NVSDK_NGX_CUDA_DestroyParameters(params);
    return 1;
}

extern "C" unsigned dlssrr_create(const DlssRRCreate *desc, void **out_handle)
{
    *out_handle = nullptr;
    if (!g_init_count)
        return fail(unsigned(NVSDK_NGX_Result_FAIL_NotInitialized), "dlssrr_create: not initialised");
    ContextScope scope;
    Feature *f = new Feature;
    f->desc = *desc;
    auto build = [&]() -> unsigned {
        const int rw = desc->render_w, rh = desc->render_h, ow = desc->out_w, oh = desc->out_h;
        CU_TRY(cuStreamCreate(&f->stream, CU_STREAM_DEFAULT));
        CU_TRY(cuEventCreate(&f->begin, CU_EVENT_DEFAULT));
        CU_TRY(cuEventCreate(&f->end, CU_EVENT_DEFAULT));
        struct { Image *image; int w, h, c; } const images[] = {
            {&f->color, rw, rh, 4},     {&f->diffuse, rw, rh, 4},        {&f->specular, rw, rh, 4},
            {&f->normal, rw, rh, 4},    {&f->roughness, rw, rh, 1},      {&f->depth, rw, rh, 1},
            {&f->motion, rw, rh, 2},    {&f->specularMotion, rw, rh, 2}, {&f->hitDistance, rw, rh, 1},
            {&f->output, ow, oh, 4},
        };
        for (auto &i : images) {
            unsigned result = i.image->create(i.w, i.h, i.c);
            if (result != 1) return result;
        }
        const size_t pixels = std::max(size_t(rw) * rh, size_t(ow) * oh);
        CU_TRY(cuMemHostAlloc(reinterpret_cast<void **>(&f->staging), pixels * 4 * sizeof(float), 0));

        NGX_TRY(NVSDK_NGX_CUDA_GetCapabilityParameters(&f->params));
        for (const char *name : {NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_DLAA,
                                 NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Quality,
                                 NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Balanced,
                                 NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Performance,
                                 NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraPerformance,
                                 NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraQuality})
            NVSDK_NGX_Parameter_SetUI(f->params, name, unsigned(desc->preset));
        NVSDK_NGX_Parameter_SetI(f->params, NVSDK_NGX_Parameter_FreeMemOnReleaseFeature, 1);

        NVSDK_NGX_CUDA_DLSSD_Create_Params create{};
        create.Feature.InDenoiseMode = NVSDK_NGX_DLSS_Denoise_Mode_DLUnified;
        create.Feature.InRoughnessMode = NVSDK_NGX_DLSS_Roughness_Mode_Unpacked;
        create.Feature.InUseHWDepth = desc->hw_depth ? NVSDK_NGX_DLSS_Depth_Type_HW : NVSDK_NGX_DLSS_Depth_Type_Linear;
        create.Feature.InWidth = unsigned(rw);
        create.Feature.InHeight = unsigned(rh);
        create.Feature.InTargetWidth = unsigned(ow);
        create.Feature.InTargetHeight = unsigned(oh);
        create.Feature.InPerfQualityValue =
            desc->quality >= 0 ? NVSDK_NGX_PerfQuality_Value(desc->quality) : qualityFromScale(*desc);
        create.Feature.InFeatureCreateFlags = NVSDK_NGX_DLSS_Feature_Flags_IsHDR | NVSDK_NGX_DLSS_Feature_Flags_MVLowRes
            | (desc->depth_inverted ? NVSDK_NGX_DLSS_Feature_Flags_DepthInverted : 0)
            | (desc->mv_jittered ? NVSDK_NGX_DLSS_Feature_Flags_MVJittered : 0);
        create.InCUContext = g_context;
        create.InCUStream = f->stream;
        NGX_TRY(NGX_CUDA_CREATE_DLSSD_EXT(&f->handle, f->params, &create));
        CU_TRY(cuCtxSynchronize());
        return 1;
    };
    unsigned result = build();
    if (result != 1) {
        delete f;
        return result;
    }
    *out_handle = f;
    return 1;
}

extern "C" unsigned dlssrr_evaluate(void *handle, const DlssRRFrame *frame, float *out_rgb, DlssRRTiming *timing)
{
    if (!handle || !g_init_count)
        return fail(unsigned(NVSDK_NGX_Result_FAIL_NotInitialized), "dlssrr_evaluate: no feature");
    Feature &f = *static_cast<Feature *>(handle);
    ContextScope scope;
    DlssRRTiming local{};

    double t = nowMs();
    struct { Image *image; const float *data; int channels; bool required; } const inputs[] = {
        {&f.color, frame->color, 3, true},
        {&f.diffuse, frame->diffuse_albedo, 3, true},
        {&f.specular, frame->specular_albedo, 3, true},
        {&f.normal, frame->normal, 3, true},
        {&f.roughness, frame->roughness, 1, true},
        {&f.depth, frame->depth, 1, true},
        {&f.motion, frame->motion, 2, true},
        {&f.specularMotion, frame->specular_motion, 2, false},
        {&f.hitDistance, frame->specular_hit_distance, 1, false},
    };
    for (auto &i : inputs) {
        if (!i.data) {
            if (i.required)
                return fail(unsigned(NVSDK_NGX_Result_FAIL_MissingInput), "dlssrr_evaluate: a required input is NULL");
            continue;
        }
        unsigned result = upload(f, *i.image, i.data, i.channels);
        if (result != 1) return result;
    }
    CU_TRY(cuCtxSynchronize());
    local.upload_ms = nowMs() - t;

    NVSDK_NGX_CUDA_DLSSD_Eval_Params eval{};
    eval.pInColor = &f.color.texture;
    eval.pInDiffuseAlbedo = &f.diffuse.texture;
    eval.pInSpecularAlbedo = &f.specular.texture;
    eval.pInNormals = &f.normal.texture;
    eval.pInRoughness = &f.roughness.texture;
    eval.pInDepth = &f.depth.texture;
    eval.pInMotionVectors = &f.motion.texture;
    eval.pInMotionVectorsReflections = frame->specular_motion ? &f.specularMotion.texture : nullptr;
    eval.pInSpecularHitDistance = frame->specular_hit_distance ? &f.hitDistance.texture : nullptr;
    eval.pInOutput = &f.output.surface;
    if (frame->world_to_view) {
        memcpy(f.worldToView, frame->world_to_view, sizeof(f.worldToView));
        eval.pInWorldToViewMatrix = f.worldToView;
    }
    if (frame->view_to_clip) {
        memcpy(f.viewToClip, frame->view_to_clip, sizeof(f.viewToClip));
        eval.pInViewToClipMatrix = f.viewToClip;
    }
    eval.InJitterOffsetX = frame->jitter_x;
    eval.InJitterOffsetY = frame->jitter_y;
    eval.InMVScaleX = frame->mv_scale_x;
    eval.InMVScaleY = frame->mv_scale_y;
    eval.InFrameTimeDeltaInMsec = frame->frame_time_ms;
    eval.InReset = frame->reset;
    eval.InRenderSubrectDimensions = {unsigned(f.desc.render_w), unsigned(f.desc.render_h)};

    t = nowMs();
    CU_TRY(cuEventRecord(f.begin, f.stream));
    NGX_TRY(NGX_CUDA_EVALUATE_DLSSD_EXT(f.handle, f.params, &eval));
    CU_TRY(cuEventRecord(f.end, f.stream));
    local.submit_ms = nowMs() - t;
    CU_TRY(cuCtxSynchronize());
    local.sync_ms = nowMs() - t;
    float elapsed = 0.0f;
    CU_TRY(cuEventElapsedTime(&elapsed, f.begin, f.end));
    local.event_ms = elapsed;

    t = nowMs();
    unsigned result = download(f, f.output, out_rgb);
    if (result != 1) return result;
    local.download_ms = nowMs() - t;
    if (timing) *timing = local;
    return 1;
}

extern "C" unsigned dlssrr_stats(void *handle, unsigned long long *vram_bytes)
{
    *vram_bytes = 0;
    if (!handle || !g_init_count)
        return fail(unsigned(NVSDK_NGX_Result_FAIL_NotInitialized), "dlssrr_stats: no feature");
    ContextScope scope;
    NGX_TRY(NGX_DLSSD_GET_STATS(static_cast<Feature *>(handle)->params, vram_bytes));
    return 1;
}

extern "C" unsigned dlssrr_destroy(void *handle)
{
    if (!handle)
        return 1;
    ContextScope scope;
    cuCtxSynchronize();
    delete static_cast<Feature *>(handle);
    return 1;
}
