// C ABI of the offline DLSS Ray Reconstruction (DLSS-D) shim, CUDA path.
//
// All images are tightly packed float32, row 0 = top of the image.
// Every function returns an NVSDK_NGX_Result (1 = success, 0xBAD0xxxx = NGX failure)
// or a CUDA error encoded as 0xCDA00000 | CUresult.
#pragma once
#ifdef __cplusplus
extern "C" {
#endif

typedef struct DlssRRCaps {
    int available;            // SuperSamplingDenoising.Available
    int needs_updated_driver; // SuperSamplingDenoising.NeedsUpdatedDriver
    unsigned min_driver_major, min_driver_minor;
    unsigned feature_init_result;  // SuperSamplingDenoising.FeatureInitResult
    unsigned get_available;   // result code of each query, to tell "0" from "not set"
    unsigned get_needs_driver;
    unsigned get_init_result;
} DlssRRCaps;

typedef struct DlssRRCreate {
    int render_w, render_h, out_w, out_h;
    int quality;        // NVSDK_NGX_PerfQuality_Value; -1 = choose from the scale
    int preset;         // NVSDK_NGX_RayReconstruction_Hint_Render_Preset; 0 = default
    int hw_depth;       // 0 = linear view-space depth, 1 = hardware depth
    int depth_inverted; // only meaningful with hw_depth
    int mv_jittered;    // 1 = motion vectors include the jitter
} DlssRRCreate;

typedef struct DlssRRFrame {
    const float *color;                 // h*w*3  noisy linear HDR
    const float *diffuse_albedo;        // h*w*3
    const float *specular_albedo;       // h*w*3
    const float *normal;                // h*w*3
    const float *roughness;             // h*w
    const float *depth;                 // h*w
    const float *motion;                // h*w*2  previous minus current, render pixels
    const float *specular_motion;       // h*w*2  or NULL
    const float *specular_hit_distance; // h*w    or NULL
    const float *world_to_view;         // 16     or NULL, passed to NGX unchanged
    const float *view_to_clip;          // 16     or NULL, passed to NGX unchanged
    float jitter_x, jitter_y;           // render pixels
    float mv_scale_x, mv_scale_y;       // 1 = motion used as given
    float frame_time_ms;                // 0 = not provided
    int reset;
} DlssRRFrame;

typedef struct DlssRRTiming {
    double event_ms;   // CUDA events around Evaluate on the feature's stream
    double sync_ms;    // wall clock from idle GPU to cuCtxSynchronize after Evaluate
    double submit_ms;  // CPU time spent inside Evaluate
    double upload_ms, download_ms;
} DlssRRTiming;

unsigned dlssrr_init(const char *feature_dir, const char *log_dir, int log_level);
unsigned dlssrr_shutdown(void);
unsigned dlssrr_caps(DlssRRCaps *out);
unsigned dlssrr_create(const DlssRRCreate *desc, void **out_handle);
unsigned dlssrr_evaluate(void *handle, const DlssRRFrame *frame, float *out_rgb, DlssRRTiming *timing);
unsigned dlssrr_stats(void *handle, unsigned long long *vram_bytes);
unsigned dlssrr_destroy(void *handle);
const char *dlssrr_last_error(void);
const char *dlssrr_result_name(unsigned result);

#ifdef __cplusplus
}
#endif
