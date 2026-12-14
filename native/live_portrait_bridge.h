#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LPEngine LPEngine;

typedef struct LPMotionRaw {
    float kp[63];     // canonical 21x3
    float exp[63];    // expression 21x3
    float pose[3];    // pitch, yaw, roll (degrees)
    float t[3];       // tx, ty, tz
    float scale;      // scalar scale
} LPMotionRaw;

typedef struct LPDeviceInfo {
    bool turbo_available;
    bool studio_available;
    bool ane_decoder_ok;
    float ane_decoder_psnr;
    float gpu_decoder_psnr;
    bool custom_ft_available;
    float custom_ft_ane_psnr;
} LPDeviceInfo;

typedef struct LPPipeTimings {
    float motion_ms;
    float warp_ms;
    float decode_ms;
    float wall_ms;
    bool  overlapped_ane_gpu;
} LPPipeTimings;

// Create native Apple CoreML LivePortrait engine from `models_root` (e.g. "models/liveportrait").
// Compiles .mlpackage -> .mlmodelc automatically if needed and runs the startup ANE PSNR gate.
LPEngine* sf_lp_create(const char* models_root, LPDeviceInfo* out_info);
void sf_lp_destroy(LPEngine* eng);

// Clear all cached multi-view source 3D feature volumes.
void sf_lp_clear_views(LPEngine* eng);

// Encode a 256x256 RGB24 source portrait into view slot `view_idx` (0 = frontal primary, 1..4 = PoseBank).
bool sf_lp_encode_source_view(
    LPEngine* eng,
    int32_t view_idx,
    const uint8_t* src_rgb256,
    LPMotionRaw* out_motion,
    float* out_app_ms,
    float* out_mot_ms
);

// Select active cached source view slot (0-based; clamped safely to valid range).
void sf_lp_select_view(LPEngine* eng, int32_t view_idx);

// Enable or disable persona fine-tuned Turbo CoreML models (auto-loaded from *_custom_ft.mlpackage).
void sf_lp_set_use_custom_ft(LPEngine* eng, bool use_custom);

// Run 512x512 RobustVideoMatting (MobileNetV3 CoreML ANE, ~4.5 ms) on a rendered swapped head:
// outputs neurally de-spilled foreground RGB (`out_fgr_rgb512`) and strand-level hair alpha (`out_pha512`).
bool sf_lp_run_rvm_512(
    LPEngine* eng,
    const uint8_t* rgb512,
    uint8_t* out_fgr_rgb512,
    float* out_pha512
);

// Encode a 256x256 RGB24 source portrait ONCE (caches 3D feature volume f_s in slot 0).
bool sf_lp_encode_source(
    LPEngine* eng,
    const uint8_t* src_rgb256,
    LPMotionRaw* out_motion,
    float* out_app_ms,
    float* out_mot_ms
);

// Extract driving motion from a 256x256 RGB24 driving frame on Apple Neural Engine (ANE).
bool sf_lp_extract_motion(
    LPEngine* eng,
    const uint8_t* drv_rgb256,
    LPMotionRaw* out_motion,
    float* out_mot_ms
);

// Synchronous single-frame render (tier: 0 = Turbo 28M, 1 = Studio 101M Lossless).
bool sf_lp_render_sync(
    LPEngine* eng,
    int32_t tier,
    const float kp_s[63],
    const float kp_d[63],
    uint8_t* out_rgb512,
    float* out_warp_ms,
    float* out_dec_ms
);

// Reset heterogeneous streaming ring state (call when starting live stream or switching tier/source).
void sf_lp_pipeline_reset(LPEngine* eng);

// One tick of the 3-Stage Heterogeneous Apple Silicon Pipeline:
//   Turbo + ANE-verified: [LPMotion(ANE) + TurboDecoder(ANE)] || [TurboWarp(GPU)]
//   Studio 101M / GPU:    [LPMotion(ANE)] || [Warp+Decode(GPU)]
// Returns true on success; *out_has_frame is true once pipeline is primed (after 1-2 warmup frames).
bool sf_lp_pipeline_step(
    LPEngine* eng,
    int32_t tier,
    const uint8_t* drv_rgb256,
    const float kp_s[63],
    const float kp_d_for_warp[63],
    bool has_kp_for_warp,
    LPMotionRaw* out_next_motion,
    uint8_t* out_rgb512,
    bool* out_has_frame,
    LPPipeTimings* out_timings
);

#ifdef __cplusplus
}
#endif
