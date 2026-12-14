#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MetalCtx MetalCtx;
typedef struct MacCamera MacCamera;
typedef struct MacVirtualCam MacVirtualCam;
typedef struct MacWindow MacWindow;

// --- Metal GPU Compute Context ---
MetalCtx* sf_metal_create(const char* shader_source);
void sf_metal_destroy(MetalCtx* ctx);
const char* sf_metal_device_name(MetalCtx* ctx);

// Upload full RGB24 frame once into Metal shared buffer so SCRFD letterbox,
// craniofacial warp, dual 256+512 affine warps, and final composite reuse it
// without redundant full-frame memcpys.
bool sf_metal_upload_frame(
    MetalCtx* ctx,
    const uint8_t* frame_rgb,
    uint32_t frame_w,
    uint32_t frame_h
);

// Run SCRFD letterbox resize + NCHW normalization directly on the uploaded GPU frame.
bool sf_metal_scrfd_letterbox(
    MetalCtx* ctx,
    uint32_t det_size,
    float* out_nchw,
    float* out_det_scale
);

// Warp RGB24 full frame [frame_w x frame_h] using inverse affine inv_m[6]
// (maps dst(x,y) -> src(x,y)) into NCHW float32 [3 x dst_size x dst_size]
// normalized by (rgb/255.0 - mean) / std, AND also writes RGB f32 [0..1] HWC
// to out_rgb_crop (if non-null) for blending/color-transfer.
bool sf_metal_warp_align_nchw(
    MetalCtx* ctx,
    const uint8_t* frame_rgb,
    uint32_t frame_w,
    uint32_t frame_h,
    const float inv_m[6],
    uint32_t dst_size,
    const float mean[3],
    const float std_dev[3],
    float* out_nchw,
    float* out_rgb_crop_opt
);

// Fused dual-crop warp (256px + optional 512px) on already-uploaded GPU frame
// in a single Metal command buffer (1 GPU sync instead of 2, zero frame memcpy).
bool sf_metal_warp_dual_nchw_uploaded(
    MetalCtx* ctx,
    const float inv_m_256[6],
    const float mean_256[3],
    const float std_256[3],
    float* out_nchw_256,
    float* out_hwc_256_opt,
    bool run_512,
    const float inv_m_512[6],
    const float mean_512[3],
    const float std_512[3],
    float* out_nchw_512_opt,
    float* out_hwc_512_opt
);

// GPU postprocess + skin-only CIE Lab color transfer + 4-level Laplacian pyramid
// (or feathered alpha) + edge-aware sharpening/pore transfer + inverse warp
// directly onto full-frame RGB24 output buffer.
typedef struct BlendParams {
    uint32_t crop_size;          // 256 or 512
    float    inv_m[6];           // forward M: maps frame(x,y) -> crop(u,v)
    float    color_strength;     // 0.0..1.0 (Lab skin-only luminance transfer)
    float    chroma_ratio;       // 0.0..1.0 (chroma fraction: 0.35 keeps source complexion!)
    float    sharpen_strength;   // 0.0..1.0 (unsharp clarity)
    float    pore_transfer;      // 0.0..0.5 (target high-freq pore injection)
    uint32_t use_laplacian;      // 1 = 4-level Laplacian pyramid, 0 = feathered alpha
    uint32_t split_screen;       // 1 = left half original, right half swapped
    float    src_lab_mean[3];    // precomputed over skin-only pixels
    float    src_lab_std[3];
    float    tgt_lab_mean[3];
    float    tgt_lab_std[3];
    float    neck_delta_a;       // gentle chroma harmonization for upper neck & ears
    float    neck_delta_b;
    uint32_t roi_x;              // tight ROI in frame coords
    uint32_t roi_y;
    uint32_t roi_w;
    uint32_t roi_h;
} BlendParams;

bool sf_metal_cranio_shape_warp(
    MetalCtx* ctx,
    uint8_t* frame_rgb_inout,
    uint32_t frame_w,
    uint32_t frame_h,
    const float m_256[6],        // forward M: frame -> 256px aligned space
    const float inv_m_256[6],    // inverse M: 256px aligned space -> frame
    uint32_t roi_x,
    uint32_t roi_y,
    uint32_t roi_w,
    uint32_t roi_h,
    float expand_x,
    float compact_y,
    uint32_t split_screen
);

bool sf_metal_cranio_shape_warp_uploaded(
    MetalCtx* ctx,
    uint8_t* frame_rgb_inout,
    uint32_t frame_w,
    uint32_t frame_h,
    const float m_256[6],
    const float inv_m_256[6],
    uint32_t roi_x,
    uint32_t roi_y,
    uint32_t roi_w,
    uint32_t roi_h,
    float expand_x,
    float compact_y,
    uint32_t split_screen
);

bool sf_metal_blend_and_composite(
    MetalCtx* ctx,
    const float* fake_rgb_crop,   // [crop_size x crop_size x 3] float32 in [0..1]
    const float* tgt_rgb_crop,    // [crop_size x crop_size x 3] float32 in [0..1]
    const float* mask_crop,       // [crop_size x crop_size] float32 in [0..1]
    const float* eye_protect,     // [crop_size x crop_size] float32 in [0..1] (1=eye, reduce color shift)
    const float* neck_ear_mask,   // [crop_size x crop_size] float32 in [0..1] (optional, may be null)
    const BlendParams* params,
    uint8_t* frame_rgb_inout,     // [frame_w x frame_h x 3] uint8 RGB modified in place
    uint32_t frame_w,
    uint32_t frame_h
);

bool sf_metal_blend_and_composite_ex(
    MetalCtx* ctx,
    const float* fake_rgb_crop,
    const float* tgt_rgb_crop,
    const float* mask_crop,
    const float* eye_protect,
    const float* neck_ear_mask,
    const BlendParams* params,
    uint8_t* frame_rgb_inout,
    uint32_t frame_w,
    uint32_t frame_h,
    bool frame_already_uploaded
);

// Hardware-SIMD Accelerate vImage RGB24 -> BGRA8888 (opaque alpha=255) for GPUI RenderImage.
void sf_rgb_to_bgra(
    const uint8_t* rgb,
    uint8_t* bgra,
    uint32_t w,
    uint32_t h
);

// --- Full-Head LivePortrait Metal GPU Kernels ---
// Similarity-transform RGB24 frame -> dst_size x dst_size RGB24 on Apple Metal GPU.
bool sf_metal_lp_crop_rgb(
    MetalCtx* ctx,
    const uint8_t* frame_rgb,
    uint32_t frame_w,
    uint32_t frame_h,
    const float inv_m[6],
    uint32_t dst_size,
    uint8_t* out_rgb
);

// Edge-gated micro-clarity sharpen on 512x512 RGB24 + optional seamless inverse-affine paste-back
// onto base_frame_rgb (if out_frame_rgb != NULL && m_o2c != NULL).
bool sf_metal_lp_postprocess(
    MetalCtx* ctx,
    const uint8_t* crop_512_rgb,
    float sharpen_amount,
    uint8_t* out_512_rgb,
    const uint8_t* base_frame_rgb_opt,
    uint32_t frame_w,
    uint32_t frame_h,
    const float m_o2c_opt[6],
    uint8_t* out_frame_rgb_opt
);

// Native Apple Metal 5D trilinear grid_sample_3d (NCDHW, align_corners=false, zero-pad).
bool sf_metal_grid_sample_3d(
    MetalCtx* ctx,
    const float* inp,
    const float* grid,
    float* out,
    uint32_t n, uint32_t c, uint32_t d, uint32_t h, uint32_t w,
    uint32_t d_out, uint32_t h_out, uint32_t w_out
);

// Full-Resolution Live-Background Full-Head Swap GPU Compositor.
bool sf_metal_lp_headswap_composite(
    MetalCtx* ctx,
    const uint8_t* live_rgb,
    uint32_t frame_w,
    uint32_t frame_h,
    const uint8_t* bg_clean_rgb,
    uint32_t bg_w,
    uint32_t bg_h,
    const uint8_t* head_512_rgb,
    const float* head_alpha_512,
    const float* live_erase_256,
    const float* live_collar_256,
    const float m_t2s[6],
    float chin_y_512,
    float noise_sigma,
    uint8_t* out_rgb
);

// --- Native macOS AVFoundation Webcam Capture ---
int32_t sf_cam_list_count(void);
bool sf_cam_list_name(int32_t idx, char* buf, uint32_t buf_len);
MacCamera* sf_cam_open(int32_t device_idx, uint32_t req_w, uint32_t req_h, uint32_t req_fps);
void sf_cam_close(MacCamera* cam);
// Non-blocking / timed wait for latest RGB24 frame.
// Returns: 1 = frame written, 0 = timeout/closed, -1 = buffer too small (out_w/out_h set to required dims).
int32_t sf_cam_grab_rgb(
    MacCamera* cam,
    uint8_t* out_rgb,
    size_t max_bytes,
    uint32_t* out_w,
    uint32_t* out_h,
    uint32_t timeout_ms
);

// --- Native macOS CoreMediaIO Virtual Camera Output (OBS CMIOExtension Sink) ---
bool sf_vcam_is_available(void);
MacVirtualCam* sf_vcam_open(uint32_t width, uint32_t height);
void sf_vcam_close(MacVirtualCam* vcam);
bool sf_vcam_send_rgb(MacVirtualCam* vcam, const uint8_t* rgb, uint32_t w, uint32_t h);

// --- Native macOS AppKit + CAMetalLayer Live Preview Window ---
// Key event codes returned by sf_win_poll_key
enum {
    SF_KEY_NONE = 0,
    SF_KEY_QUIT = 1,
    SF_KEY_TOGGLE_LAPLACIAN = 2,   // 'b'
    SF_KEY_TOGGLE_COLOR = 3,       // 'c'
    SF_KEY_TOGGLE_SPLIT = 4,       // 's'
    SF_KEY_TOGGLE_SEMANTIC = 5,    // 'm'
    SF_KEY_TOGGLE_STABILIZE = 6,   // 'o'
    SF_KEY_TOGGLE_PAUSE = 7,       // ' '
    SF_KEY_TOGGLE_SHARPEN = 8,     // 'h'
};

MacWindow* sf_win_create(const char* title, uint32_t width, uint32_t height);
void sf_win_destroy(MacWindow* win);
void sf_win_set_title(MacWindow* win, const char* title);
bool sf_win_present_rgb(MacWindow* win, const uint8_t* rgb, uint32_t w, uint32_t h);
bool sf_win_is_open(MacWindow* win);
int32_t sf_win_poll_key(MacWindow* win);

// --- Native macOS Desktop App Window (AppKit + WKWebView, zero Electron) ---
// Blocks on main thread NSApplication run loop until the user closes the window or presses Cmd+Q.
bool sf_webview_run(const char* url, const char* title, uint32_t width, uint32_t height);

#ifdef __cplusplus
}
#endif
