#import "apple_bridge.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#import <AppKit/AppKit.h>
#import <WebKit/WebKit.h>
#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreMediaIO/CoreMediaIO.h>
#import <CoreVideo/CoreVideo.h>
#import <Accelerate/Accelerate.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <queue>
#include <string>
#include <time.h>
#include <vector>

// ============================================================================
// Part 1: Metal Compute Engine (Unified Memory Shared Buffers, Zero-Alloc Loop)
// ============================================================================

struct WarpAlignArgs {
    uint32_t frame_w;
    uint32_t frame_h;
    uint32_t dst_size;
    uint32_t write_hwc;
    float inv_m0; float inv_m1; float inv_m2;
    float inv_m3; float inv_m4; float inv_m5;
    float mean_r; float mean_g; float mean_b;
    float std_r;  float std_g;  float std_b;
};

struct ScrfdLetterboxArgs {
    uint32_t frame_w;
    uint32_t frame_h;
    uint32_t det_size;
    uint32_t new_w;
    uint32_t new_h;
    float    sx_ratio;
    float    sy_ratio;
};

struct LabTransferArgs {
    uint32_t size;
    float strength;
    float chroma_ratio;
    float src_mean_l; float src_mean_a; float src_mean_b;
    float src_std_l;  float src_std_a;  float src_std_b;
    float tgt_mean_l; float tgt_mean_a; float tgt_mean_b;
    float tgt_std_l;  float tgt_std_a;  float tgt_std_b;
};

struct DetailArgs {
    uint32_t size;
    float sharpen_strength;
    float pore_transfer;
};

struct PyrArgs {
    uint32_t src_size;
    uint32_t dst_size;
    uint32_t channels;
    uint32_t clamp_output;
    float    mask_boost;
};

struct CompositeArgs {
    uint32_t frame_w;
    uint32_t frame_h;
    uint32_t crop_size;
    uint32_t roi_x;
    uint32_t roi_y;
    uint32_t roi_w;
    uint32_t roi_h;
    uint32_t use_preblended;
    uint32_t split_screen;
    float pore_transfer;
    float m0; float m1; float m2;
    float m3; float m4; float m5;
};

struct CranioWarpArgs {
    uint32_t frame_w;
    uint32_t frame_h;
    uint32_t roi_x;
    uint32_t roi_y;
    uint32_t roi_w;
    uint32_t roi_h;
    uint32_t split_screen;
    float expand_x;
    float compact_y;
    float m0; float m1; float m2;
    float m3; float m4; float m5;
    float im0; float im1; float im2;
    float im3; float im4; float im5;
};

struct NeckToneArgs {
    uint32_t frame_w;
    uint32_t frame_h;
    uint32_t crop_size;
    uint32_t roi_x;
    uint32_t roi_y;
    uint32_t roi_w;
    uint32_t roi_h;
    uint32_t split_screen;
    float delta_a;
    float delta_b;
    float m0; float m1; float m2;
    float m3; float m4; float m5;
};

struct LpCropArgs {
    uint32_t frame_w;
    uint32_t frame_h;
    uint32_t dst_size;
    float inv_m0; float inv_m1; float inv_m2;
    float inv_m3; float inv_m4; float inv_m5;
};

struct LpSharpenArgs {
    uint32_t size;
    float amount;
};

struct LpPasteBackArgs {
    uint32_t frame_w;
    uint32_t frame_h;
    uint32_t crop_size;
    float m0; float m1; float m2;
    float m3; float m4; float m5;
};

struct GridSample3DArgs {
    uint32_t N;
    uint32_t C;
    uint32_t D;
    uint32_t H;
    uint32_t W;
    uint32_t Do;
    uint32_t Ho;
    uint32_t Wo;
};

struct LpHeadSwapArgs {
    uint32_t frame_w;
    uint32_t frame_h;
    uint32_t bg_w;
    uint32_t bg_h;
    uint32_t head_size;
    uint32_t mask_size;
    float m0; float m1; float m2;
    float m3; float m4; float m5;
    float chin_y_512;
    float noise_sigma;
};

struct MetalCtx {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    std::string device_name;

    id<MTLComputePipelineState> pso_warp = nil;
    id<MTLComputePipelineState> pso_scrfd = nil;
    id<MTLComputePipelineState> pso_lab = nil;
    id<MTLComputePipelineState> pso_detail = nil;
    id<MTLComputePipelineState> pso_pyr_down = nil;
    id<MTLComputePipelineState> pso_pyr_lap = nil;
    id<MTLComputePipelineState> pso_pyr_base = nil;
    id<MTLComputePipelineState> pso_pyr_recon = nil;
    id<MTLComputePipelineState> pso_composite = nil;
    id<MTLComputePipelineState> pso_cranio = nil;
    id<MTLComputePipelineState> pso_neck = nil;
    id<MTLComputePipelineState> pso_lp_crop = nil;
    id<MTLComputePipelineState> pso_lp_unsharp = nil;
    id<MTLComputePipelineState> pso_lp_pasteback = nil;
    id<MTLComputePipelineState> pso_lp_gs3d = nil;
    id<MTLComputePipelineState> pso_lp_headswap = nil;

    id<MTLBuffer> buf_lp_crop = nil;
    size_t buf_lp_crop_cap = 0;
    id<MTLBuffer> buf_lp_512_in = nil;
    id<MTLBuffer> buf_lp_512_out = nil;
    id<MTLBuffer> buf_lp_base = nil;
    size_t buf_lp_base_cap = 0;
    id<MTLBuffer> buf_lp_out = nil;
    size_t buf_lp_out_cap = 0;
    id<MTLBuffer> buf_lp_hs_bg = nil;
    size_t buf_lp_hs_bg_cap = 0;
    id<MTLBuffer> buf_lp_hs_alpha = nil;
    id<MTLBuffer> buf_lp_hs_erase = nil;
    id<MTLBuffer> buf_lp_hs_collar = nil;

    // Reusable shared-memory buffers (grow on demand, zero per-frame alloc)
    id<MTLBuffer> buf_frame = nil;
    size_t buf_frame_cap = 0;
    uint32_t uploaded_w = 0;
    uint32_t uploaded_h = 0;
    id<MTLBuffer> buf_frame_aux = nil;
    size_t buf_frame_aux_cap = 0;

    id<MTLBuffer> buf_nchw = nil;
    size_t buf_nchw_cap = 0;
    id<MTLBuffer> buf_hwc = nil;
    size_t buf_hwc_cap = 0;

    id<MTLBuffer> buf_nchw_512 = nil;
    size_t buf_nchw_512_cap = 0;
    id<MTLBuffer> buf_hwc_512 = nil;
    size_t buf_hwc_512_cap = 0;

    // Fixed-size 256x256 or 512x512 blend & 4-level pyramid buffers
    uint32_t pyr_crop_size = 0;
    id<MTLBuffer> buf_fake = nil;
    id<MTLBuffer> buf_tgt = nil;
    id<MTLBuffer> buf_mask = nil;
    id<MTLBuffer> buf_eye = nil;
    id<MTLBuffer> buf_neck = nil;
    id<MTLBuffer> buf_color = nil;
    id<MTLBuffer> buf_detail = nil;

    // Pyramid levels 0..3: [256, 128, 64, 32]
    id<MTLBuffer> g_src[4] = {nil, nil, nil, nil};
    id<MTLBuffer> g_tgt[4] = {nil, nil, nil, nil};
    id<MTLBuffer> g_mask[4] = {nil, nil, nil, nil};
    id<MTLBuffer> lap[3] = {nil, nil, nil};
    id<MTLBuffer> recon[4] = {nil, nil, nil, nil};
};

static id<MTLBuffer> ensure_shared_buf(id<MTLDevice> dev, __strong id<MTLBuffer>& buf, size_t& cap, size_t needed) {
    if (buf != nil && cap >= needed) return buf;
    size_t alloc_sz = needed > 0 ? needed : 64;
    buf = [dev newBufferWithLength:alloc_sz options:MTLResourceStorageModeShared];
    cap = alloc_sz;
    return buf;
}

static bool ensure_pyramid_buffers(MetalCtx* ctx, uint32_t s) {
    if (s == 0) return false;
    if (ctx->pyr_crop_size == s && ctx->buf_fake != nil) return true;
    ctx->pyr_crop_size = s;
    auto mk = [&](size_t bytes) -> id<MTLBuffer> {
        return [ctx->device newBufferWithLength:(bytes > 0 ? bytes : 64) options:MTLResourceStorageModeShared];
    };
    size_t rgb0 = (size_t)s * s * 3 * sizeof(float);
    size_t m0   = (size_t)s * s * sizeof(float);
    ctx->buf_fake   = mk(rgb0);
    ctx->buf_tgt    = mk(rgb0);
    ctx->buf_mask   = mk(m0);
    ctx->buf_eye    = mk(m0);
    ctx->buf_neck   = mk(m0);
    ctx->buf_color  = mk(rgb0);
    ctx->buf_detail = mk(rgb0);
    if (!ctx->buf_fake || !ctx->buf_tgt || !ctx->buf_mask || !ctx->buf_eye || !ctx->buf_neck || !ctx->buf_color || !ctx->buf_detail) {
        return false;
    }

    for (int lvl = 0; lvl < 4; ++lvl) {
        uint32_t ls = s >> lvl;
        if (ls == 0) ls = 1;
        size_t lrgb = (size_t)ls * ls * 3 * sizeof(float);
        size_t lm   = (size_t)ls * ls * sizeof(float);
        ctx->g_src[lvl]  = mk(lrgb);
        ctx->g_tgt[lvl]  = mk(lrgb);
        ctx->g_mask[lvl] = mk(lm);
        ctx->recon[lvl]  = mk(lrgb);
        if (!ctx->g_src[lvl] || !ctx->g_tgt[lvl] || !ctx->g_mask[lvl] || !ctx->recon[lvl]) return false;
        if (lvl < 3) {
            ctx->lap[lvl] = mk(lrgb);
            if (!ctx->lap[lvl]) return false;
        }
    }
    return true;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char* fn) {
    NSError* err = nil;
    id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:fn]];
    if (!f) {
        fprintf(stderr, "[Metal] Missing shader function: %s\n", fn);
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:f error:&err];
    if (!pso) {
        fprintf(stderr, "[Metal] Pipeline error for %s: %s\n", fn, err.localizedDescription.UTF8String);
    }
    return pso;
}

static void dispatch_2d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, uint32_t w, uint32_t h) {
    [enc setComputePipelineState:pso];
    MTLSize grid = MTLSizeMake(w, h, 1);
    NSUInteger tw = 16;
    NSUInteger th = 16;
    if (tw * th > pso.maxTotalThreadsPerThreadgroup) {
        tw = 8; th = 8;
    }
    MTLSize tg = MTLSizeMake(tw, th, 1);
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
}

MetalCtx* sf_metal_create(const char* shader_source) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return nullptr;
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) return nullptr;

        NSError* err = nil;
        NSString* src = [NSString stringWithUTF8String:shader_source];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        }
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "[Metal] Shader compile failed: %s\n", err.localizedDescription.UTF8String);
            return nullptr;
        }

        auto* ctx = new MetalCtx();
        ctx->device = dev;
        ctx->queue = q;
        ctx->device_name = dev.name.UTF8String;

        ctx->pso_warp      = make_pso(dev, lib, "warp_align_nchw");
        ctx->pso_scrfd     = make_pso(dev, lib, "scrfd_letterbox_nchw");
        ctx->pso_lab       = make_pso(dev, lib, "lab_skin_color_transfer");
        ctx->pso_detail    = make_pso(dev, lib, "detail_and_pore_enhance");
        ctx->pso_pyr_down  = make_pso(dev, lib, "pyr_downsample");
        ctx->pso_pyr_lap   = make_pso(dev, lib, "pyr_laplacian_blend_level");
        ctx->pso_pyr_base  = make_pso(dev, lib, "pyr_blend_base");
        ctx->pso_pyr_recon = make_pso(dev, lib, "pyr_reconstruct");
        ctx->pso_composite = make_pso(dev, lib, "composite_inverse_warp");
        ctx->pso_cranio    = make_pso(dev, lib, "cranio_shape_warp_roi");
        ctx->pso_neck      = make_pso(dev, lib, "neck_ear_tone_harmonize");
        ctx->pso_lp_crop      = make_pso(dev, lib, "lp_crop_affine_rgb");
        ctx->pso_lp_unsharp   = make_pso(dev, lib, "lp_unsharp_512");
        ctx->pso_lp_pasteback = make_pso(dev, lib, "lp_pasteback_composite");
        ctx->pso_lp_gs3d      = make_pso(dev, lib, "lp_grid_sample_3d_trilinear");
        ctx->pso_lp_headswap  = make_pso(dev, lib, "lp_headswap_composite");

        if (!ctx->pso_warp || !ctx->pso_scrfd || !ctx->pso_lab || !ctx->pso_detail ||
            !ctx->pso_pyr_down || !ctx->pso_pyr_lap || !ctx->pso_pyr_base ||
            !ctx->pso_pyr_recon || !ctx->pso_composite || !ctx->pso_cranio || !ctx->pso_neck ||
            !ctx->pso_lp_crop || !ctx->pso_lp_unsharp || !ctx->pso_lp_pasteback || !ctx->pso_lp_gs3d ||
            !ctx->pso_lp_headswap) {
            delete ctx;
            return nullptr;
        }
        return ctx;
    }
}

void sf_metal_destroy(MetalCtx* ctx) {
    delete ctx;
}

const char* sf_metal_device_name(MetalCtx* ctx) {
    return ctx ? ctx->device_name.c_str() : "none";
}

bool sf_metal_upload_frame(
    MetalCtx* ctx,
    const uint8_t* frame_rgb,
    uint32_t frame_w,
    uint32_t frame_h
) {
    if (!ctx || !frame_rgb || frame_w == 0 || frame_h == 0) return false;
    @autoreleasepool {
        size_t frame_bytes = (size_t)frame_w * frame_h * 3;
        if (!ensure_shared_buf(ctx->device, ctx->buf_frame, ctx->buf_frame_cap, frame_bytes)) return false;
        std::memcpy(ctx->buf_frame.contents, frame_rgb, frame_bytes);
        ctx->uploaded_w = frame_w;
        ctx->uploaded_h = frame_h;
        return true;
    }
}

bool sf_metal_scrfd_letterbox(
    MetalCtx* ctx,
    uint32_t det_size,
    float* out_nchw,
    float* out_det_scale
) {
    if (!ctx || !out_nchw || !out_det_scale || det_size == 0 ||
        ctx->uploaded_w == 0 || ctx->uploaded_h == 0 || !ctx->buf_frame) {
        return false;
    }
    @autoreleasepool {
        uint32_t w = ctx->uploaded_w;
        uint32_t h = ctx->uploaded_h;
        float im_ratio = (float)h / (float)w;
        uint32_t new_w = det_size;
        uint32_t new_h = det_size;
        if (im_ratio > 1.0f) {
            new_h = det_size;
            int nw = (int)std::lroundf((float)new_h / im_ratio);
            new_w = (uint32_t)std::clamp(nw, 1, (int)det_size);
        } else {
            new_w = det_size;
            int nh = (int)std::lroundf((float)new_w * im_ratio);
            new_h = (uint32_t)std::clamp(nh, 1, (int)det_size);
        }
        float det_scale = (float)new_h / (float)h;

        size_t nchw_bytes = (size_t)3 * det_size * det_size * sizeof(float);
        if (!ensure_shared_buf(ctx->device, ctx->buf_nchw, ctx->buf_nchw_cap, nchw_bytes)) return false;

        ScrfdLetterboxArgs a;
        a.frame_w = w;
        a.frame_h = h;
        a.det_size = det_size;
        a.new_w = new_w;
        a.new_h = new_h;
        a.sx_ratio = (float)w / (float)new_w;
        a.sy_ratio = (float)h / (float)new_h;

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBuffer:ctx->buf_frame offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_nchw  offset:0 atIndex:1];
        [enc setBytes:&a length:sizeof(a) atIndex:2];
        dispatch_2d(enc, ctx->pso_scrfd, det_size, det_size);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;

        std::memcpy(out_nchw, ctx->buf_nchw.contents, nchw_bytes);
        *out_det_scale = det_scale;
        return true;
    }
}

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
) {
    if (!ctx || !inv_m_256 || !out_nchw_256 || ctx->uploaded_w == 0 || ctx->uploaded_h == 0 || !ctx->buf_frame) {
        return false;
    }
    if (run_512 && (!inv_m_512 || !out_nchw_512_opt)) return false;
    @autoreleasepool {
        size_t bytes_256 = (size_t)3 * 256 * 256 * sizeof(float);
        if (!ensure_shared_buf(ctx->device, ctx->buf_nchw, ctx->buf_nchw_cap, bytes_256)) return false;
        if (!ensure_shared_buf(ctx->device, ctx->buf_hwc,  ctx->buf_hwc_cap,  bytes_256)) return false;

        size_t bytes_512 = (size_t)3 * 512 * 512 * sizeof(float);
        if (run_512) {
            if (!ensure_shared_buf(ctx->device, ctx->buf_nchw_512, ctx->buf_nchw_512_cap, bytes_512)) return false;
            if (!ensure_shared_buf(ctx->device, ctx->buf_hwc_512,  ctx->buf_hwc_512_cap,  bytes_512)) return false;
        }

        WarpAlignArgs a256;
        a256.frame_w = ctx->uploaded_w;
        a256.frame_h = ctx->uploaded_h;
        a256.dst_size = 256;
        a256.write_hwc = out_hwc_256_opt ? 1u : 0u;
        a256.inv_m0 = inv_m_256[0]; a256.inv_m1 = inv_m_256[1]; a256.inv_m2 = inv_m_256[2];
        a256.inv_m3 = inv_m_256[3]; a256.inv_m4 = inv_m_256[4]; a256.inv_m5 = inv_m_256[5];
        a256.mean_r = mean_256[0]; a256.mean_g = mean_256[1]; a256.mean_b = mean_256[2];
        a256.std_r  = std_256[0];  a256.std_g  = std_256[1];  a256.std_b  = std_256[2];

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBuffer:ctx->buf_frame offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_nchw  offset:0 atIndex:1];
        [enc setBuffer:ctx->buf_hwc   offset:0 atIndex:2];
        [enc setBytes:&a256 length:sizeof(a256) atIndex:3];
        dispatch_2d(enc, ctx->pso_warp, 256, 256);

        if (run_512) {
            WarpAlignArgs a512;
            a512.frame_w = ctx->uploaded_w;
            a512.frame_h = ctx->uploaded_h;
            a512.dst_size = 512;
            a512.write_hwc = out_hwc_512_opt ? 1u : 0u;
            a512.inv_m0 = inv_m_512[0]; a512.inv_m1 = inv_m_512[1]; a512.inv_m2 = inv_m_512[2];
            a512.inv_m3 = inv_m_512[3]; a512.inv_m4 = inv_m_512[4]; a512.inv_m5 = inv_m_512[5];
            a512.mean_r = mean_512[0]; a512.mean_g = mean_512[1]; a512.mean_b = mean_512[2];
            a512.std_r  = std_512[0];  a512.std_g  = std_512[1];  a512.std_b  = std_512[2];

            [enc setBuffer:ctx->buf_frame    offset:0 atIndex:0];
            [enc setBuffer:ctx->buf_nchw_512 offset:0 atIndex:1];
            [enc setBuffer:ctx->buf_hwc_512  offset:0 atIndex:2];
            [enc setBytes:&a512 length:sizeof(a512) atIndex:3];
            dispatch_2d(enc, ctx->pso_warp, 512, 512);
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;

        std::memcpy(out_nchw_256, ctx->buf_nchw.contents, bytes_256);
        if (out_hwc_256_opt) {
            std::memcpy(out_hwc_256_opt, ctx->buf_hwc.contents, bytes_256);
        }
        if (run_512) {
            std::memcpy(out_nchw_512_opt, ctx->buf_nchw_512.contents, bytes_512);
            if (out_hwc_512_opt) {
                std::memcpy(out_hwc_512_opt, ctx->buf_hwc_512.contents, bytes_512);
            }
        }
        return true;
    }
}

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
) {
    if (!ctx || !frame_rgb || !out_nchw || frame_w == 0 || frame_h == 0 || dst_size == 0) return false;
    @autoreleasepool {
        size_t frame_bytes = (size_t)frame_w * frame_h * 3;
        size_t nchw_bytes  = (size_t)3 * dst_size * dst_size * sizeof(float);

        if (!ensure_shared_buf(ctx->device, ctx->buf_frame, ctx->buf_frame_cap, frame_bytes)) return false;
        if (!ensure_shared_buf(ctx->device, ctx->buf_nchw, ctx->buf_nchw_cap, nchw_bytes)) return false;
        if (!ensure_shared_buf(ctx->device, ctx->buf_hwc, ctx->buf_hwc_cap, nchw_bytes)) return false;

        std::memcpy(ctx->buf_frame.contents, frame_rgb, frame_bytes);
        ctx->uploaded_w = frame_w;
        ctx->uploaded_h = frame_h;

        WarpAlignArgs args;
        args.frame_w = frame_w;
        args.frame_h = frame_h;
        args.dst_size = dst_size;
        args.write_hwc = out_rgb_crop_opt ? 1u : 0u;
        args.inv_m0 = inv_m[0]; args.inv_m1 = inv_m[1]; args.inv_m2 = inv_m[2];
        args.inv_m3 = inv_m[3]; args.inv_m4 = inv_m[4]; args.inv_m5 = inv_m[5];
        args.mean_r = mean[0]; args.mean_g = mean[1]; args.mean_b = mean[2];
        args.std_r = std_dev[0]; args.std_g = std_dev[1]; args.std_b = std_dev[2];

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBuffer:ctx->buf_frame offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_nchw  offset:0 atIndex:1];
        [enc setBuffer:ctx->buf_hwc   offset:0 atIndex:2];
        [enc setBytes:&args length:sizeof(args) atIndex:3];
        dispatch_2d(enc, ctx->pso_warp, dst_size, dst_size);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;

        std::memcpy(out_nchw, ctx->buf_nchw.contents, nchw_bytes);
        if (out_rgb_crop_opt) {
            std::memcpy(out_rgb_crop_opt, ctx->buf_hwc.contents, nchw_bytes);
        }
        return true;
    }
}

static bool cranio_shape_warp_impl(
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
    uint32_t split_screen,
    bool already_uploaded
) {
    if (!ctx || !frame_rgb_inout || frame_w == 0 || frame_h == 0 || roi_w == 0 || roi_h == 0) return false;
    @autoreleasepool {
        size_t frame_bytes = (size_t)frame_w * frame_h * 3;
        if (!ensure_shared_buf(ctx->device, ctx->buf_frame, ctx->buf_frame_cap, frame_bytes)) return false;
        if (!ensure_shared_buf(ctx->device, ctx->buf_frame_aux, ctx->buf_frame_aux_cap, frame_bytes)) return false;
        if (!already_uploaded || ctx->uploaded_w != frame_w || ctx->uploaded_h != frame_h) {
            std::memcpy(ctx->buf_frame.contents, frame_rgb_inout, frame_bytes);
            ctx->uploaded_w = frame_w;
            ctx->uploaded_h = frame_h;
        }

        CranioWarpArgs a;
        a.frame_w = frame_w; a.frame_h = frame_h;
        a.roi_x = roi_x; a.roi_y = roi_y; a.roi_w = roi_w; a.roi_h = roi_h;
        a.split_screen = split_screen;
        a.expand_x = expand_x;
        a.compact_y = compact_y;
        a.m0 = m_256[0]; a.m1 = m_256[1]; a.m2 = m_256[2];
        a.m3 = m_256[3]; a.m4 = m_256[4]; a.m5 = m_256[5];
        a.im0 = inv_m_256[0]; a.im1 = inv_m_256[1]; a.im2 = inv_m_256[2];
        a.im3 = inv_m_256[3]; a.im4 = inv_m_256[4]; a.im5 = inv_m_256[5];

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBuffer:ctx->buf_frame     offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_frame_aux offset:0 atIndex:1];
        [enc setBytes:&a length:sizeof(a) atIndex:2];
        dispatch_2d(enc, ctx->pso_cranio, roi_w, roi_h);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;

        // Copy only the warped ROI rows back into both frame_rgb_inout and GPU buf_frame!
        const uint8_t* src_ptr = (const uint8_t*)ctx->buf_frame_aux.contents;
        uint8_t* gpu_frame_ptr = (uint8_t*)ctx->buf_frame.contents;
        size_t row_bytes = (size_t)roi_w * 3;
        size_t stride = (size_t)frame_w * 3;
        for (uint32_t y = 0; y < roi_h; ++y) {
            size_t off = (size_t)(roi_y + y) * stride + (size_t)roi_x * 3;
            std::memcpy(frame_rgb_inout + off, src_ptr + off, row_bytes);
            std::memcpy(gpu_frame_ptr + off, src_ptr + off, row_bytes);
        }
        return true;
    }
}

bool sf_metal_cranio_shape_warp(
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
) {
    return cranio_shape_warp_impl(
        ctx, frame_rgb_inout, frame_w, frame_h, m_256, inv_m_256,
        roi_x, roi_y, roi_w, roi_h, expand_x, compact_y, split_screen, false
    );
}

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
) {
    return cranio_shape_warp_impl(
        ctx, frame_rgb_inout, frame_w, frame_h, m_256, inv_m_256,
        roi_x, roi_y, roi_w, roi_h, expand_x, compact_y, split_screen, true
    );
}

bool sf_metal_blend_and_composite(
    MetalCtx* ctx,
    const float* fake_rgb_crop,
    const float* tgt_rgb_crop,
    const float* mask_crop,
    const float* eye_protect,
    const float* neck_ear_mask,
    const BlendParams* p,
    uint8_t* frame_rgb_inout,
    uint32_t frame_w,
    uint32_t frame_h
) {
    return sf_metal_blend_and_composite_ex(
        ctx, fake_rgb_crop, tgt_rgb_crop, mask_crop, eye_protect, neck_ear_mask,
        p, frame_rgb_inout, frame_w, frame_h, false
    );
}

bool sf_metal_blend_and_composite_ex(
    MetalCtx* ctx,
    const float* fake_rgb_crop,
    const float* tgt_rgb_crop,
    const float* mask_crop,
    const float* eye_protect,
    const float* neck_ear_mask,
    const BlendParams* p,
    uint8_t* frame_rgb_inout,
    uint32_t frame_w,
    uint32_t frame_h,
    bool frame_already_uploaded
) {
    if (!ctx || !fake_rgb_crop || !tgt_rgb_crop || !mask_crop || !eye_protect || !p || !frame_rgb_inout ||
        p->crop_size == 0 || frame_w == 0 || frame_h == 0) {
        return false;
    }
    @autoreleasepool {
        uint32_t s = p->crop_size;
        if (!ensure_pyramid_buffers(ctx, s)) return false;

        size_t rgb_bytes   = (size_t)s * s * 3 * sizeof(float);
        size_t mask_bytes  = (size_t)s * s * sizeof(float);
        size_t frame_bytes = (size_t)frame_w * frame_h * 3;
        if (!ensure_shared_buf(ctx->device, ctx->buf_frame, ctx->buf_frame_cap, frame_bytes)) return false;
        if (!ensure_shared_buf(ctx->device, ctx->buf_frame_aux, ctx->buf_frame_aux_cap, frame_bytes)) return false;

        std::memcpy(ctx->buf_fake.contents, fake_rgb_crop, rgb_bytes);
        std::memcpy(ctx->buf_tgt.contents, tgt_rgb_crop, rgb_bytes);
        std::memcpy(ctx->buf_mask.contents, mask_crop, mask_bytes);
        std::memcpy(ctx->buf_eye.contents, eye_protect, mask_bytes);
        bool run_neck = (neck_ear_mask != nullptr) && (fabsf(p->neck_delta_a) > 0.1f || fabsf(p->neck_delta_b) > 0.1f);
        if (run_neck) {
            std::memcpy(ctx->buf_neck.contents, neck_ear_mask, mask_bytes);
        }
        bool use_cached = frame_already_uploaded && ctx->uploaded_w == frame_w && ctx->uploaded_h == frame_h;
        if (!use_cached) {
            std::memcpy(ctx->buf_frame.contents, frame_rgb_inout, frame_bytes);
            ctx->uploaded_w = frame_w;
            ctx->uploaded_h = frame_h;
        }
        // Copy only the ROI rows (+1px halo) to read-only aux buffer for race-free full-res grain parity
        if (p->roi_w > 0 && p->roi_h > 0) {
            uint32_t y0 = (p->roi_y > 0) ? (p->roi_y - 1) : 0;
            uint32_t y1 = std::min(frame_h, p->roi_y + p->roi_h + 1);
            size_t row_stride = (size_t)frame_w * 3;
            size_t off = (size_t)y0 * row_stride;
            const uint8_t* aux_src = use_cached ? (const uint8_t*)ctx->buf_frame.contents : frame_rgb_inout;
            std::memcpy((uint8_t*)ctx->buf_frame_aux.contents + off, aux_src + off, (size_t)(y1 - y0) * row_stride);
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. CIE Lab skin-only color transfer (local directional shading + highlight roll-off + eye protection)
        LabTransferArgs lab_args;
        lab_args.size = s;
        lab_args.strength = p->color_strength;
        lab_args.chroma_ratio = p->chroma_ratio;
        lab_args.src_mean_l = p->src_lab_mean[0]; lab_args.src_mean_a = p->src_lab_mean[1]; lab_args.src_mean_b = p->src_lab_mean[2];
        lab_args.src_std_l  = p->src_lab_std[0];  lab_args.src_std_a  = p->src_lab_std[1];  lab_args.src_std_b  = p->src_lab_std[2];
        lab_args.tgt_mean_l = p->tgt_lab_mean[0]; lab_args.tgt_mean_a = p->tgt_lab_mean[1]; lab_args.tgt_mean_b = p->tgt_lab_mean[2];
        lab_args.tgt_std_l  = p->tgt_lab_std[0];  lab_args.tgt_std_a  = p->tgt_lab_std[1];  lab_args.tgt_std_b  = p->tgt_lab_std[2];

        [enc setBuffer:ctx->buf_fake  offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_eye   offset:0 atIndex:1];
        [enc setBuffer:ctx->buf_color offset:0 atIndex:2];
        [enc setBytes:&lab_args length:sizeof(lab_args) atIndex:3];
        [enc setBuffer:ctx->buf_tgt   offset:0 atIndex:4];
        dispatch_2d(enc, ctx->pso_lab, s, s);

        // 2. Edge-aware unsharp clarity + luminance micro-pore transfer
        DetailArgs det_args{ s, p->sharpen_strength, p->pore_transfer };
        [enc setBuffer:ctx->buf_color  offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_tgt    offset:0 atIndex:1];
        [enc setBuffer:ctx->buf_eye    offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_detail offset:0 atIndex:3];
        [enc setBytes:&det_args length:sizeof(det_args) atIndex:4];
        dispatch_2d(enc, ctx->pso_detail, s, s);

        id<MTLBuffer> final_crop_buf = ctx->buf_detail;
        bool ran_laplacian = false;

        // 3. Optional 4-level Multi-Band Laplacian Pyramid Blending (256->128->64->32)
        if (p->use_laplacian != 0u && s >= 32 && (s % 8 == 0)) {
            ran_laplacian = true;
            // Level 0 inputs are buf_detail, buf_tgt, buf_mask
            id<MTLBuffer> src_lvls[4]  = { ctx->buf_detail, ctx->g_src[1], ctx->g_src[2], ctx->g_src[3] };
            id<MTLBuffer> tgt_lvls[4]  = { ctx->buf_tgt,    ctx->g_tgt[1], ctx->g_tgt[2], ctx->g_tgt[3] };
            id<MTLBuffer> mask_lvls[4] = { ctx->buf_mask,   ctx->g_mask[1], ctx->g_mask[2], ctx->g_mask[3] };

            // Build Gaussian pyramids (down 0->1->2->3)
            for (int lvl = 0; lvl < 3; ++lvl) {
                uint32_t ss = s >> lvl;
                uint32_t ds = s >> (lvl + 1);
                PyrArgs pa3{ ss, ds, 3u, 0u, 1.0f };
                [enc setBuffer:src_lvls[lvl]   offset:0 atIndex:0];
                [enc setBuffer:src_lvls[lvl+1] offset:0 atIndex:1];
                [enc setBytes:&pa3 length:sizeof(pa3) atIndex:2];
                dispatch_2d(enc, ctx->pso_pyr_down, ds, ds);

                [enc setBuffer:tgt_lvls[lvl]   offset:0 atIndex:0];
                [enc setBuffer:tgt_lvls[lvl+1] offset:0 atIndex:1];
                [enc setBytes:&pa3 length:sizeof(pa3) atIndex:2];
                dispatch_2d(enc, ctx->pso_pyr_down, ds, ds);

                PyrArgs pa1{ ss, ds, 1u, 0u, 1.0f };
                [enc setBuffer:mask_lvls[lvl]   offset:0 atIndex:0];
                [enc setBuffer:mask_lvls[lvl+1] offset:0 atIndex:1];
                [enc setBytes:&pa1 length:sizeof(pa1) atIndex:2];
                dispatch_2d(enc, ctx->pso_pyr_down, ds, ds);
            }

            // Compute blended Laplacian bands at levels 0, 1, 2
            // Gentle 1.05x coarse boost prevents forehead bangs halo while keeping shading seamless
            for (int lvl = 0; lvl < 3; ++lvl) {
                uint32_t ds = s >> lvl;
                uint32_t cs = s >> (lvl + 1);
                PyrArgs pa{ cs, ds, 3u, 0u, (lvl >= 1) ? 1.05f : 1.0f };
                [enc setBuffer:src_lvls[lvl]    offset:0 atIndex:0];
                [enc setBuffer:src_lvls[lvl+1]  offset:0 atIndex:1];
                [enc setBuffer:tgt_lvls[lvl]    offset:0 atIndex:2];
                [enc setBuffer:tgt_lvls[lvl+1]  offset:0 atIndex:3];
                [enc setBuffer:mask_lvls[lvl]   offset:0 atIndex:4];
                [enc setBuffer:ctx->lap[lvl]    offset:0 atIndex:5];
                [enc setBytes:&pa length:sizeof(pa) atIndex:6];
                dispatch_2d(enc, ctx->pso_pyr_lap, ds, ds);
            }

            // Blend coarsest base level (lvl 3 = 32x32 or 64x64) with gentle 1.05x mask boost
            uint32_t s3 = s >> 3;
            PyrArgs pa_base{ s3, s3, 3u, 0u, 1.05f };
            [enc setBuffer:src_lvls[3]    offset:0 atIndex:0];
            [enc setBuffer:tgt_lvls[3]    offset:0 atIndex:1];
            [enc setBuffer:mask_lvls[3]   offset:0 atIndex:2];
            [enc setBuffer:ctx->recon[3]  offset:0 atIndex:3];
            [enc setBytes:&pa_base length:sizeof(pa_base) atIndex:4];
            dispatch_2d(enc, ctx->pso_pyr_base, s3, s3);

            // Reconstruct bottom-up 3->2->1->0 (clamp ONLY on final lvl==0)
            for (int lvl = 2; lvl >= 0; --lvl) {
                uint32_t cs = s >> (lvl + 1);
                uint32_t ds = s >> lvl;
                PyrArgs pa{ cs, ds, 3u, (lvl == 0) ? 1u : 0u, 1.0f };
                [enc setBuffer:ctx->recon[lvl+1] offset:0 atIndex:0];
                [enc setBuffer:ctx->lap[lvl]     offset:0 atIndex:1];
                [enc setBuffer:ctx->recon[lvl]   offset:0 atIndex:2];
                [enc setBytes:&pa length:sizeof(pa) atIndex:3];
                dispatch_2d(enc, ctx->pso_pyr_recon, ds, ds);
            }
            final_crop_buf = ctx->recon[0];
        }

        // 4. Inverse-affine composite (Catmull-Rom bicubic) onto tight ROI of frame
        if (p->roi_w > 0 && p->roi_h > 0) {
            CompositeArgs ca;
            ca.frame_w = frame_w;
            ca.frame_h = frame_h;
            ca.crop_size = s;
            ca.roi_x = p->roi_x;
            ca.roi_y = p->roi_y;
            ca.roi_w = p->roi_w;
            ca.roi_h = p->roi_h;
            ca.use_preblended = ran_laplacian ? 1u : 0u;
            ca.split_screen = p->split_screen;
            ca.pore_transfer = p->pore_transfer;
            ca.m0 = p->inv_m[0]; ca.m1 = p->inv_m[1]; ca.m2 = p->inv_m[2];
            ca.m3 = p->inv_m[3]; ca.m4 = p->inv_m[4]; ca.m5 = p->inv_m[5];

            [enc setBuffer:final_crop_buf     offset:0 atIndex:0];
            [enc setBuffer:ctx->buf_mask      offset:0 atIndex:1];
            [enc setBuffer:ctx->buf_frame     offset:0 atIndex:2];
            [enc setBytes:&ca length:sizeof(ca) atIndex:3];
            [enc setBuffer:ctx->buf_frame_aux offset:0 atIndex:4];
            [enc setBuffer:ctx->buf_eye       offset:0 atIndex:5];
            dispatch_2d(enc, ctx->pso_composite, p->roi_w, p->roi_h);

            // 5. Optional Upper-Neck & Ear Complexion Harmonization (zero face-to-neck color seam!)
            if (run_neck) {
                NeckToneArgs na;
                na.frame_w = frame_w; na.frame_h = frame_h;
                na.crop_size = s;
                na.roi_x = p->roi_x; na.roi_y = p->roi_y; na.roi_w = p->roi_w; na.roi_h = p->roi_h;
                na.split_screen = p->split_screen;
                na.delta_a = p->neck_delta_a;
                na.delta_b = p->neck_delta_b;
                na.m0 = p->inv_m[0]; na.m1 = p->inv_m[1]; na.m2 = p->inv_m[2];
                na.m3 = p->inv_m[3]; na.m4 = p->inv_m[4]; na.m5 = p->inv_m[5];
                [enc setBuffer:ctx->buf_neck  offset:0 atIndex:0];
                [enc setBuffer:ctx->buf_frame offset:0 atIndex:1];
                [enc setBytes:&na length:sizeof(na) atIndex:2];
                dispatch_2d(enc, ctx->pso_neck, p->roi_w, p->roi_h);
            }
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;

        // Copy only the modified face ROI rows back into frame_rgb_inout (saves ~75-85% memory bandwidth)
        if (p->roi_w > 0 && p->roi_h > 0 && p->roi_x < frame_w && p->roi_y < frame_h) {
            uint32_t copy_w = std::min(p->roi_w, frame_w - p->roi_x);
            uint32_t copy_h = std::min(p->roi_h, frame_h - p->roi_y);
            const uint8_t* gpu_src = (const uint8_t*)ctx->buf_frame.contents;
            size_t row_bytes = (size_t)copy_w * 3;
            size_t stride = (size_t)frame_w * 3;
            for (uint32_t y = 0; y < copy_h; ++y) {
                size_t off = (size_t)(p->roi_y + y) * stride + (size_t)p->roi_x * 3;
                std::memcpy(frame_rgb_inout + off, gpu_src + off, row_bytes);
            }
        }
        return true;
    }
}

void sf_rgb_to_bgra(
    const uint8_t* rgb,
    uint8_t* bgra,
    uint32_t w,
    uint32_t h
) {
    if (!rgb || !bgra || w == 0 || h == 0) return;
    vImage_Buffer src_v = { (void*)rgb, (vImagePixelCount)h, (vImagePixelCount)w, (size_t)w * 3 };
    vImage_Buffer dst_v = { (void*)bgra, (vImagePixelCount)h, (vImagePixelCount)w, (size_t)w * 4 };
    if (vImageConvert_RGB888toBGRA8888(&src_v, nullptr, 255, &dst_v, false, kvImageNoFlags) == kvImageNoError) {
        return;
    }
    size_t n = (size_t)w * h;
    for (size_t i = 0; i < n; ++i) {
        bgra[i * 4 + 0] = rgb[i * 3 + 2];
        bgra[i * 4 + 1] = rgb[i * 3 + 1];
        bgra[i * 4 + 2] = rgb[i * 3 + 0];
        bgra[i * 4 + 3] = 255;
    }
}

bool sf_metal_lp_crop_rgb(
    MetalCtx* ctx,
    const uint8_t* frame_rgb,
    uint32_t frame_w,
    uint32_t frame_h,
    const float inv_m[6],
    uint32_t dst_size,
    uint8_t* out_rgb
) {
    if (!ctx || !frame_rgb || !inv_m || !out_rgb || frame_w == 0 || frame_h == 0 || dst_size == 0) return false;
    @autoreleasepool {
        size_t fbytes = (size_t)frame_w * frame_h * 3;
        size_t obytes = (size_t)dst_size * dst_size * 3;
        if (!ensure_shared_buf(ctx->device, ctx->buf_frame, ctx->buf_frame_cap, fbytes)) return false;
        if (!ensure_shared_buf(ctx->device, ctx->buf_lp_crop, ctx->buf_lp_crop_cap, obytes)) return false;
        std::memcpy(ctx->buf_frame.contents, frame_rgb, fbytes);

        LpCropArgs args = {
            frame_w, frame_h, dst_size,
            inv_m[0], inv_m[1], inv_m[2],
            inv_m[3], inv_m[4], inv_m[5]
        };
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_lp_crop];
        [enc setBuffer:ctx->buf_frame offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_lp_crop offset:0 atIndex:1];
        [enc setBytes:&args length:sizeof(args) atIndex:2];
        dispatch_2d(enc, ctx->pso_lp_crop, dst_size, dst_size);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;
        std::memcpy(out_rgb, ctx->buf_lp_crop.contents, obytes);
        return true;
    }
}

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
) {
    if (!ctx || !crop_512_rgb) return false;
    @autoreleasepool {
        const uint32_t crop_size = 512;
        const size_t cbytes = (size_t)crop_size * crop_size * 3;
        if (!ctx->buf_lp_512_in) {
            ctx->buf_lp_512_in = [ctx->device newBufferWithLength:cbytes options:MTLResourceStorageModeShared];
            ctx->buf_lp_512_out = [ctx->device newBufferWithLength:cbytes options:MTLResourceStorageModeShared];
        }
        std::memcpy(ctx->buf_lp_512_in.contents, crop_512_rgb, cbytes);

        bool do_pb = (base_frame_rgb_opt != nullptr && m_o2c_opt != nullptr && out_frame_rgb_opt != nullptr && frame_w > 0 && frame_h > 0);
        size_t fbytes = do_pb ? (size_t)frame_w * frame_h * 3 : 0;
        if (do_pb) {
            if (!ensure_shared_buf(ctx->device, ctx->buf_lp_base, ctx->buf_lp_base_cap, fbytes)) return false;
            if (!ensure_shared_buf(ctx->device, ctx->buf_lp_out, ctx->buf_lp_out_cap, fbytes)) return false;
            std::memcpy(ctx->buf_lp_base.contents, base_frame_rgb_opt, fbytes);
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        LpSharpenArgs sargs = { crop_size, sharpen_amount };
        [enc setComputePipelineState:ctx->pso_lp_unsharp];
        [enc setBuffer:ctx->buf_lp_512_in offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_lp_512_out offset:0 atIndex:1];
        [enc setBytes:&sargs length:sizeof(sargs) atIndex:2];
        dispatch_2d(enc, ctx->pso_lp_unsharp, crop_size, crop_size);

        if (do_pb) {
            LpPasteBackArgs pargs = {
                frame_w, frame_h, crop_size,
                m_o2c_opt[0], m_o2c_opt[1], m_o2c_opt[2],
                m_o2c_opt[3], m_o2c_opt[4], m_o2c_opt[5]
            };
            [enc setComputePipelineState:ctx->pso_lp_pasteback];
            [enc setBuffer:ctx->buf_lp_512_out offset:0 atIndex:0];
            [enc setBuffer:ctx->buf_lp_base offset:0 atIndex:1];
            [enc setBuffer:ctx->buf_lp_out offset:0 atIndex:2];
            [enc setBytes:&pargs length:sizeof(pargs) atIndex:3];
            dispatch_2d(enc, ctx->pso_lp_pasteback, frame_w, frame_h);
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;

        if (out_512_rgb) {
            std::memcpy(out_512_rgb, ctx->buf_lp_512_out.contents, cbytes);
        }
        if (do_pb) {
            std::memcpy(out_frame_rgb_opt, ctx->buf_lp_out.contents, fbytes);
        }
        return true;
    }
}

bool sf_metal_grid_sample_3d(
    MetalCtx* ctx,
    const float* inp,
    const float* grid,
    float* out,
    uint32_t n, uint32_t c, uint32_t d, uint32_t h, uint32_t w,
    uint32_t d_out, uint32_t h_out, uint32_t w_out
) {
    if (!ctx || !inp || !grid || !out) return false;
    @autoreleasepool {
        size_t in_bytes = (size_t)n * c * d * h * w * sizeof(float);
        size_t gr_bytes = (size_t)n * d_out * h_out * w_out * 3 * sizeof(float);
        size_t ou_bytes = (size_t)n * c * d_out * h_out * w_out * sizeof(float);
        id<MTLBuffer> b_in = [ctx->device newBufferWithBytes:inp length:in_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_gr = [ctx->device newBufferWithBytes:grid length:gr_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ou = [ctx->device newBufferWithLength:ou_bytes options:MTLResourceStorageModeShared];
        if (!b_in || !b_gr || !b_ou) return false;

        GridSample3DArgs args = { n, c, d, h, w, d_out, h_out, w_out };
        uint32_t total = n * c * d_out * h_out * w_out;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_lp_gs3d];
        [enc setBuffer:b_in offset:0 atIndex:0];
        [enc setBuffer:b_gr offset:0 atIndex:1];
        [enc setBuffer:b_ou offset:0 atIndex:2];
        [enc setBytes:&args length:sizeof(args) atIndex:3];
        NSUInteger tg = std::min<NSUInteger>(256, ctx->pso_lp_gs3d.maxTotalThreadsPerThreadgroup);
        [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;
        std::memcpy(out, b_ou.contents, ou_bytes);
        return true;
    }
}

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
) {
    if (!ctx || !live_rgb || !bg_clean_rgb || !head_512_rgb || !head_alpha_512 ||
        !live_erase_256 || !live_collar_256 || !m_t2s || !out_rgb ||
        frame_w == 0 || frame_h == 0 || bg_w == 0 || bg_h == 0) {
        return false;
    }
    @autoreleasepool {
        const size_t fbytes = (size_t)frame_w * frame_h * 3;
        const size_t bgbytes = (size_t)bg_w * bg_h * 3;
        const size_t hbytes = 512 * 512 * 3;
        const size_t abytes = 512 * 512 * sizeof(float);
        const size_t mbytes = 256 * 256 * sizeof(float);

        if (!ensure_shared_buf(ctx->device, ctx->buf_lp_base, ctx->buf_lp_base_cap, fbytes)) return false;
        if (!ensure_shared_buf(ctx->device, ctx->buf_lp_out, ctx->buf_lp_out_cap, fbytes)) return false;
        if (!ensure_shared_buf(ctx->device, ctx->buf_lp_hs_bg, ctx->buf_lp_hs_bg_cap, bgbytes)) return false;
        if (!ctx->buf_lp_512_in) {
            ctx->buf_lp_512_in = [ctx->device newBufferWithLength:hbytes options:MTLResourceStorageModeShared];
            ctx->buf_lp_512_out = [ctx->device newBufferWithLength:hbytes options:MTLResourceStorageModeShared];
        }
        if (!ctx->buf_lp_hs_alpha) {
            ctx->buf_lp_hs_alpha  = [ctx->device newBufferWithLength:abytes options:MTLResourceStorageModeShared];
            ctx->buf_lp_hs_erase  = [ctx->device newBufferWithLength:mbytes options:MTLResourceStorageModeShared];
            ctx->buf_lp_hs_collar = [ctx->device newBufferWithLength:mbytes options:MTLResourceStorageModeShared];
        }
        if (!ctx->buf_lp_512_in || !ctx->buf_lp_hs_alpha || !ctx->buf_lp_hs_erase || !ctx->buf_lp_hs_collar) {
            return false;
        }

        std::memcpy(ctx->buf_lp_base.contents, live_rgb, fbytes);
        std::memcpy(ctx->buf_lp_hs_bg.contents, bg_clean_rgb, bgbytes);
        std::memcpy(ctx->buf_lp_512_in.contents, head_512_rgb, hbytes);
        std::memcpy(ctx->buf_lp_hs_alpha.contents, head_alpha_512, abytes);
        std::memcpy(ctx->buf_lp_hs_erase.contents, live_erase_256, mbytes);
        std::memcpy(ctx->buf_lp_hs_collar.contents, live_collar_256, mbytes);

        LpHeadSwapArgs args = {
            frame_w, frame_h, bg_w, bg_h, 512, 256,
            m_t2s[0], m_t2s[1], m_t2s[2],
            m_t2s[3], m_t2s[4], m_t2s[5],
            chin_y_512,
            noise_sigma
        };

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_lp_headswap];
        [enc setBuffer:ctx->buf_lp_base offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_lp_hs_bg offset:0 atIndex:1];
        [enc setBuffer:ctx->buf_lp_512_in offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_lp_hs_alpha offset:0 atIndex:3];
        [enc setBuffer:ctx->buf_lp_hs_erase offset:0 atIndex:4];
        [enc setBuffer:ctx->buf_lp_hs_collar offset:0 atIndex:5];
        [enc setBuffer:ctx->buf_lp_out offset:0 atIndex:6];
        [enc setBytes:&args length:sizeof(args) atIndex:7];
        dispatch_2d(enc, ctx->pso_lp_headswap, frame_w, frame_h);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;

        std::memcpy(out_rgb, ctx->buf_lp_out.contents, fbytes);
        return true;
    }
}

// ============================================================================
// Part 2: Native macOS AVFoundation Webcam Capture (1-Slot Latest Mailbox)
// ============================================================================

@interface SFCamDelegate : NSObject <AVCaptureVideoDataOutputSampleBufferDelegate>
{
@public
    std::mutex mtx;
    std::condition_variable cv;
    std::vector<uint8_t> latest_rgb;
    std::vector<uint8_t> staging_rgb;
    uint32_t latest_w;
    uint32_t latest_h;
    uint64_t frame_seq;
    bool closed;
}
@end

@implementation SFCamDelegate
- (instancetype)init {
    self = [super init];
    if (self) {
        latest_w = 0;
        latest_h = 0;
        frame_seq = 0;
        closed = false;
    }
    return self;
}

- (void)captureOutput:(AVCaptureOutput*)output
didOutputSampleBuffer:(CMSampleBufferRef)sampleBuffer
       fromConnection:(AVCaptureConnection*)connection
{
    (void)output; (void)connection;
    CVImageBufferRef imgBuf = CMSampleBufferGetImageBuffer(sampleBuffer);
    if (!imgBuf) return;
    if (CVPixelBufferIsPlanar(imgBuf) ||
        CVPixelBufferGetPixelFormatType(imgBuf) != kCVPixelFormatType_32BGRA) {
        return;
    }
    if (CVPixelBufferLockBaseAddress(imgBuf, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) {
        return;
    }
    uint32_t w = (uint32_t)CVPixelBufferGetWidth(imgBuf);
    uint32_t h = (uint32_t)CVPixelBufferGetHeight(imgBuf);
    size_t bpr = CVPixelBufferGetBytesPerRow(imgBuf);
    const uint8_t* base = (const uint8_t*)CVPixelBufferGetBaseAddress(imgBuf);

    if (base && w > 0 && h > 0 && bpr >= (size_t)w * 4) {
        // Hardware SIMD BGRA->RGB conversion into staging buffer OUTSIDE the lock
        size_t rgb_bytes = (size_t)w * h * 3;
        if (staging_rgb.size() != rgb_bytes) {
            staging_rgb.resize(rgb_bytes);
        }
        vImage_Buffer src_v = { (void*)base, (vImagePixelCount)h, (vImagePixelCount)w, bpr };
        vImage_Buffer dst_v = { (void*)staging_rgb.data(), (vImagePixelCount)h, (vImagePixelCount)w, (size_t)w * 3 };
        if (vImageConvert_BGRA8888toRGB888(&src_v, &dst_v, kvImageNoFlags) != kvImageNoError) {
            uint8_t* __restrict__ dst = staging_rgb.data();
            for (uint32_t y = 0; y < h; ++y) {
                const uint8_t* __restrict__ row = base + y * bpr;
                uint8_t* __restrict__ out_row = dst + (size_t)y * w * 3;
                #pragma clang loop vectorize(enable)
                for (uint32_t x = 0; x < w; ++x) {
                    out_row[x * 3 + 0] = row[x * 4 + 2];
                    out_row[x * 3 + 1] = row[x * 4 + 1];
                    out_row[x * 3 + 2] = row[x * 4 + 0];
                }
            }
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            latest_rgb.swap(staging_rgb);
            latest_w = w;
            latest_h = h;
            frame_seq += 1;
        }
        cv.notify_one();
    }
    CVPixelBufferUnlockBaseAddress(imgBuf, kCVPixelBufferLock_ReadOnly);
}
@end

struct MacCamera {
    AVCaptureSession* session = nil;
    SFCamDelegate* delegate = nil;
    dispatch_queue_t queue = nil;
    uint64_t last_seq = 0;
};

static NSArray<AVCaptureDevice*>* discover_cameras() {
    AVCaptureDeviceDiscoverySession* ds = [AVCaptureDeviceDiscoverySession
        discoverySessionWithDeviceTypes:@[AVCaptureDeviceTypeBuiltInWideAngleCamera, AVCaptureDeviceTypeExternal]
                              mediaType:AVMediaTypeVideo
                               position:AVCaptureDevicePositionUnspecified];
    NSMutableArray<AVCaptureDevice*>* filtered = [NSMutableArray array];
    for (AVCaptureDevice* dev in ds.devices) {
        NSString* uid = dev.uniqueID ?: @"";
        NSString* name = dev.localizedName ?: @"";
        if ([uid isEqualToString:@"7626645E-4425-469E-9D8B-97E0FA59AC75"] ||
            [name containsString:@"OBS Virtual Camera"]) {
            continue;
        }
        [filtered addObject:dev];
    }
    [filtered sortUsingComparator:^NSComparisonResult(AVCaptureDevice* a, AVCaptureDevice* b) {
        BOOL aBuiltIn = [a.deviceType isEqualToString:AVCaptureDeviceTypeBuiltInWideAngleCamera];
        BOOL bBuiltIn = [b.deviceType isEqualToString:AVCaptureDeviceTypeBuiltInWideAngleCamera];
        if (aBuiltIn != bBuiltIn) return aBuiltIn ? NSOrderedAscending : NSOrderedDescending;
        return [a.localizedName localizedStandardCompare:b.localizedName];
    }];
    return filtered;
}

int32_t sf_cam_list_count(void) {
    @autoreleasepool {
        return (int32_t)discover_cameras().count;
    }
}

bool sf_cam_list_name(int32_t idx, char* buf, uint32_t buf_len) {
    @autoreleasepool {
        NSArray<AVCaptureDevice*>* devs = discover_cameras();
        if (idx < 0 || (NSUInteger)idx >= devs.count || !buf || buf_len == 0) return false;
        const char* name = devs[(NSUInteger)idx].localizedName.UTF8String;
        std::snprintf(buf, buf_len, "%s", name ? name : "Unknown");
        return true;
    }
}

MacCamera* sf_cam_open(int32_t device_idx, uint32_t req_w, uint32_t req_h, uint32_t req_fps) {
    @autoreleasepool {
        (void)req_fps;
        NSArray<AVCaptureDevice*>* devs = discover_cameras();
        if (devs.count == 0) {
            fprintf(stderr, "[AVFoundation] No cameras found.\n");
            return nullptr;
        }
        if (device_idx < 0 || (NSUInteger)device_idx >= devs.count) device_idx = 0;
        AVCaptureDevice* dev = devs[(NSUInteger)device_idx];

        NSError* err = nil;
        AVCaptureDeviceInput* input = [AVCaptureDeviceInput deviceInputWithDevice:dev error:&err];
        if (!input) {
            fprintf(stderr, "[AVFoundation] Camera open error (check macOS Camera permission): %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            return nullptr;
        }

        AVCaptureSession* session = [[AVCaptureSession alloc] init];
        [session beginConfiguration];
        if (![session canAddInput:input]) {
            [session commitConfiguration];
            return nullptr;
        }
        [session addInput:input];

        AVCaptureVideoDataOutput* output = [[AVCaptureVideoDataOutput alloc] init];
        output.alwaysDiscardsLateVideoFrames = YES;
        uint32_t out_w = req_w > 0 ? req_w : 1280;
        uint32_t out_h = req_h > 0 ? req_h : 720;
        output.videoSettings = @{
            (id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_32BGRA),
            (id)kCVPixelBufferWidthKey: @(out_w),
            (id)kCVPixelBufferHeightKey: @(out_h),
        };
        SFCamDelegate* del = [[SFCamDelegate alloc] init];
        dispatch_queue_t q = dispatch_queue_create("silicon_face.cam", DISPATCH_QUEUE_SERIAL);
        [output setSampleBufferDelegate:del queue:q];
        if (![session canAddOutput:output]) {
            [session commitConfiguration];
            return nullptr;
        }
        [session addOutput:output];

        // On macOS, lock dev.activeFormat directly (AVCaptureSessionPreset1280x720 is ignored
        // by FaceTime HD Camera on Apple Silicon) and pair with videoSettings width/height so
        // 1280x720 requests genuinely deliver 1280x720 (2.25x fewer pixels than 1080p).
        AVCaptureDeviceFormat* bestFmt = nil;
        double bestScore = 1e18;
        for (AVCaptureDeviceFormat* fmt in dev.formats) {
            CMVideoDimensions dims = CMVideoFormatDescriptionGetDimensions(fmt.formatDescription);
            double maxFps = 0.0;
            for (AVFrameRateRange* r in fmt.videoSupportedFrameRateRanges) {
                if (r.maxFrameRate > maxFps) maxFps = r.maxFrameRate;
            }
            if (maxFps < 29.0) continue;
            double dw = std::abs((double)dims.width - (double)out_w);
            double dh = std::abs((double)dims.height - (double)out_h);
            double score = dw + dh;
            if (score < bestScore) {
                bestScore = score;
                bestFmt = fmt;
            }
        }
        bool lockedFormat = false;
        if (bestFmt) {
            NSError* lockErr = nil;
            if ([dev lockForConfiguration:&lockErr]) {
                dev.activeFormat = bestFmt;
                [dev unlockForConfiguration];
                lockedFormat = true;
            }
        }
        if (!lockedFormat) {
            if (req_w >= 1920 && [session canSetSessionPreset:AVCaptureSessionPreset1920x1080]) {
                session.sessionPreset = AVCaptureSessionPreset1920x1080;
            } else if (req_w >= 1280 && [session canSetSessionPreset:AVCaptureSessionPreset1280x720]) {
                session.sessionPreset = AVCaptureSessionPreset1280x720;
            } else if (req_h <= 480 && [session canSetSessionPreset:AVCaptureSessionPreset640x480]) {
                session.sessionPreset = AVCaptureSessionPreset640x480;
            }
        }
        [session commitConfiguration];
        [session startRunning];

        auto* cam = new MacCamera();
        cam->session = session;
        cam->delegate = del;
        cam->queue = q;
        return cam;
    }
}

void sf_cam_close(MacCamera* cam) {
    if (!cam) return;
    @autoreleasepool {
        if (cam->delegate) {
            std::lock_guard<std::mutex> lk(cam->delegate->mtx);
            cam->delegate->closed = true;
            cam->delegate->cv.notify_all();
        }
        if (cam->session) [cam->session stopRunning];
    }
    delete cam;
}

int32_t sf_cam_grab_rgb(
    MacCamera* cam,
    uint8_t* out_rgb,
    size_t max_bytes,
    uint32_t* out_w,
    uint32_t* out_h,
    uint32_t timeout_ms
) {
    if (!cam || !cam->delegate) return 0;
    std::unique_lock<std::mutex> lk(cam->delegate->mtx);
    bool got = cam->delegate->cv.wait_for(
        lk,
        std::chrono::milliseconds(timeout_ms),
        [&]() { return cam->delegate->closed || cam->delegate->frame_seq != cam->last_seq; }
    );
    if (!got || cam->delegate->closed) return 0;
    size_t sz = cam->delegate->latest_rgb.size();
    if (sz == 0) return 0;
    if (out_w) *out_w = cam->delegate->latest_w;
    if (out_h) *out_h = cam->delegate->latest_h;
    if (!out_rgb || sz > max_bytes) {
        return -1; // caller should resize buffer to out_w * out_h * 3 and retry
    }
    std::memcpy(out_rgb, cam->delegate->latest_rgb.data(), sz);
    cam->last_seq = cam->delegate->frame_seq;
    return 1;
}

// ============================================================================
// Part 2b: CoreMediaIO Virtual Camera Sink Output (OBS CMIOExtension)
// ============================================================================

static constexpr const char* kObsVirtualCamUID = "7626645E-4425-469E-9D8B-97E0FA59AC75";

static void vcam_queue_altered(CMIOStreamID, void*, void*) {}

static bool cfstring_to_cstr(CFStringRef s, char* buf, size_t cap) {
    if (!s || !buf || cap == 0) return false;
    buf[0] = '\0';
    return CFStringGetCString(s, buf, (CFIndex)cap, kCFStringEncodingUTF8);
}

static bool find_obs_vcam_device(CMIOObjectID* out_dev, CMIOStreamID* out_sink) {
    if (!out_dev || !out_sink) return false;
    *out_dev = 0;
    *out_sink = 0;

    CMIOObjectPropertyAddress addr = {
        kCMIOHardwarePropertyDevices,
        kCMIOObjectPropertyScopeGlobal,
        kCMIOObjectPropertyElementMain
    };
    UInt32 size = 0;
    UInt32 used = 0;
    if (CMIOObjectGetPropertyDataSize(kCMIOObjectSystemObject, &addr, 0, nullptr, &size) != noErr ||
        size < sizeof(CMIOObjectID)) {
        return false;
    }

    std::vector<CMIOObjectID> devices(size / sizeof(CMIOObjectID));
    if (CMIOObjectGetPropertyData(kCMIOObjectSystemObject, &addr, 0, nullptr, size, &used, devices.data()) != noErr) {
        return false;
    }

    CMIOObjectID matched_dev = 0;
    for (CMIOObjectID dev : devices) {
        CMIOObjectPropertyAddress uid_addr = {
            kCMIODevicePropertyDeviceUID,
            kCMIOObjectPropertyScopeGlobal,
            kCMIOObjectPropertyElementMain
        };
        CFStringRef uid_cf = nullptr;
        UInt32 psize = sizeof(CFStringRef);
        if (CMIOObjectGetPropertyData(dev, &uid_addr, 0, nullptr, psize, &used, &uid_cf) == noErr && uid_cf) {
            char buf[256];
            bool ok = cfstring_to_cstr(uid_cf, buf, sizeof(buf));
            CFRelease(uid_cf);
            if (ok && std::strcmp(buf, kObsVirtualCamUID) == 0) {
                matched_dev = dev;
                break;
            }
        }
    }

    // Fallback: match by device name containing "OBS Virtual Camera"
    if (matched_dev == 0) {
        for (CMIOObjectID dev : devices) {
            CMIOObjectPropertyAddress name_addr = {
                kCMIOObjectPropertyName,
                kCMIOObjectPropertyScopeGlobal,
                kCMIOObjectPropertyElementMain
            };
            CFStringRef name_cf = nullptr;
            UInt32 psize = sizeof(CFStringRef);
            if (CMIOObjectGetPropertyData(dev, &name_addr, 0, nullptr, psize, &used, &name_cf) == noErr && name_cf) {
                char buf[256];
                bool ok = cfstring_to_cstr(name_cf, buf, sizeof(buf));
                CFRelease(name_cf);
                if (ok && std::strstr(buf, "OBS Virtual Camera") != nullptr) {
                    matched_dev = dev;
                    break;
                }
            }
        }
    }

    if (matched_dev == 0) return false;

    CMIOObjectPropertyAddress streams_addr = {
        kCMIODevicePropertyStreams,
        kCMIOObjectPropertyScopeGlobal,
        kCMIOObjectPropertyElementMain
    };
    UInt32 ssize = 0;
    if (CMIOObjectGetPropertyDataSize(matched_dev, &streams_addr, 0, nullptr, &ssize) != noErr ||
        ssize < sizeof(CMIOStreamID)) {
        return false;
    }

    std::vector<CMIOStreamID> streams(ssize / sizeof(CMIOStreamID));
    if (CMIOObjectGetPropertyData(matched_dev, &streams_addr, 0, nullptr, ssize, &used, streams.data()) != noErr) {
        return false;
    }

    CMIOStreamID sink_stream = 0;
    for (CMIOStreamID st : streams) {
        CMIOObjectPropertyAddress dir_addr = {
            kCMIOStreamPropertyDirection,
            kCMIOObjectPropertyScopeGlobal,
            kCMIOObjectPropertyElementMain
        };
        UInt32 dir = 1;
        UInt32 dsize = sizeof(UInt32);
        if (CMIOObjectGetPropertyData(st, &dir_addr, 0, nullptr, dsize, &used, &dir) == noErr && dir == 0) {
            sink_stream = st;
            break;
        }
    }

    if (sink_stream == 0 && streams.size() >= 2) {
        sink_stream = streams[1];
    }
    if (sink_stream == 0) return false;

    *out_dev = matched_dev;
    *out_sink = sink_stream;
    return true;
}

struct MacVirtualCam {
    CMIOObjectID device_id = 0;
    CMIOStreamID stream_id = 0;
    CMSimpleQueueRef queue = nullptr;
    CVPixelBufferPoolRef pool = nullptr;
    CMVideoFormatDescriptionRef fmt = nullptr;
    uint32_t width = 0;
    uint32_t height = 0;
    bool started = false;
};

static bool recreate_vcam_pool(MacVirtualCam* vc, uint32_t w, uint32_t h) {
    if (!vc) return false;
    uint32_t ew = (w & ~1u);
    if (ew < 2) ew = 2;
    uint32_t eh = h < 2 ? 2 : h;

    if (vc->fmt) {
        CFRelease(vc->fmt);
        vc->fmt = nullptr;
    }
    if (vc->pool) {
        CVPixelBufferPoolRelease(vc->pool);
        vc->pool = nullptr;
    }

    @autoreleasepool {
        NSDictionary* pAttr = @{
            (id)kCVPixelBufferPoolMinimumBufferCountKey: @3
        };
        NSDictionary* pbAttr = @{
            (id)kCVPixelBufferPixelFormatTypeKey: @(kCVPixelFormatType_422YpCbCr8),
            (id)kCVPixelBufferWidthKey: @(ew),
            (id)kCVPixelBufferHeightKey: @(eh),
            (id)kCVPixelBufferIOSurfacePropertiesKey: @{}
        };
        CVReturn status = CVPixelBufferPoolCreate(
            kCFAllocatorDefault,
            (__bridge CFDictionaryRef)pAttr,
            (__bridge CFDictionaryRef)pbAttr,
            &vc->pool
        );
        if (status != kCVReturnSuccess || !vc->pool) {
            fprintf(stderr, "[CMIO] Failed to create CVPixelBufferPool (%d)\n", (int)status);
            return false;
        }
    }

    OSStatus ferr = CMVideoFormatDescriptionCreate(
        kCFAllocatorDefault,
        kCVPixelFormatType_422YpCbCr8,
        (int32_t)ew,
        (int32_t)eh,
        nullptr,
        &vc->fmt
    );
    if (ferr != noErr || !vc->fmt) {
        fprintf(stderr, "[CMIO] Failed to create CMVideoFormatDescription (%d)\n", (int)ferr);
        CVPixelBufferPoolRelease(vc->pool);
        vc->pool = nullptr;
        return false;
    }

    vc->width = ew;
    vc->height = eh;
    return true;
}

static inline uint8_t clamp_u8(int v) {
    return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
}

bool sf_vcam_is_available(void) {
    CMIOObjectID dev = 0;
    CMIOStreamID st = 0;
    return find_obs_vcam_device(&dev, &st);
}

MacVirtualCam* sf_vcam_open(uint32_t width, uint32_t height) {
    CMIOObjectID dev = 0;
    CMIOStreamID st = 0;
    if (!find_obs_vcam_device(&dev, &st)) {
        fprintf(stderr, "[CMIO] OBS Virtual Camera CMIOExtension not found. Install OBS and activate Camera Extensions in System Settings.\n");
        return nullptr;
    }

    MacVirtualCam* vc = new MacVirtualCam();
    vc->device_id = dev;
    vc->stream_id = st;

    OSStatus qerr = CMIOStreamCopyBufferQueue(st, vcam_queue_altered, nullptr, &vc->queue);
    if (qerr != noErr || !vc->queue) {
        fprintf(stderr, "[CMIO] CMIOStreamCopyBufferQueue failed (%d)\n", (int)qerr);
        delete vc;
        return nullptr;
    }

    uint32_t init_w = width > 0 ? width : 1280;
    uint32_t init_h = height > 0 ? height : 720;
    if (!recreate_vcam_pool(vc, init_w, init_h)) {
        sf_vcam_close(vc);
        return nullptr;
    }

    OSStatus serr = CMIODeviceStartStream(vc->device_id, vc->stream_id);
    if (serr != noErr) {
        fprintf(stderr, "[CMIO] CMIODeviceStartStream failed (%d)\n", (int)serr);
        sf_vcam_close(vc);
        return nullptr;
    }
    vc->started = true;
    fprintf(stderr, "[CMIO] Opened OBS Virtual Camera sink stream (%ux%u UYVY)\n", vc->width, vc->height);
    return vc;
}

void sf_vcam_close(MacVirtualCam* vc) {
    if (!vc) return;
    if (vc->started && vc->device_id != 0 && vc->stream_id != 0) {
        CMIODeviceStopStream(vc->device_id, vc->stream_id);
        vc->started = false;
    }
    if (vc->fmt) {
        CFRelease(vc->fmt);
        vc->fmt = nullptr;
    }
    if (vc->pool) {
        CVPixelBufferPoolRelease(vc->pool);
        vc->pool = nullptr;
    }
    if (vc->queue) {
        CFRelease(vc->queue);
        vc->queue = nullptr;
    }
    delete vc;
}

bool sf_vcam_send_rgb(MacVirtualCam* vc, const uint8_t* rgb, uint32_t w, uint32_t h) {
    if (!vc || !vc->started || !vc->queue || !rgb || w < 2 || h < 2) return false;

    uint32_t ew = (w & ~1u);
    if (ew != vc->width || h != vc->height) {
        if (!recreate_vcam_pool(vc, ew, h)) return false;
    }

    if (CMSimpleQueueGetCount(vc->queue) >= CMSimpleQueueGetCapacity(vc->queue)) {
        // Drop cleanly when downstream consumer is idle/full so we never stall or leak.
        return true;
    }

    CVPixelBufferRef pb = nullptr;
    CVReturn status = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, vc->pool, &pb);
    if (status != kCVReturnSuccess || !pb) {
        return false;
    }

    if (CVPixelBufferLockBaseAddress(pb, 0) != kCVReturnSuccess) {
        CVPixelBufferRelease(pb);
        return false;
    }

    uint8_t* dst_base = (uint8_t*)CVPixelBufferGetBaseAddress(pb);
    size_t dst_bpr = CVPixelBufferGetBytesPerRow(pb);
    size_t src_bpr = (size_t)w * 3;
    if (dst_base && dst_bpr >= (size_t)ew * 2) {
        for (uint32_t y = 0; y < h; ++y) {
            const uint8_t* __restrict__ srow = rgb + (size_t)y * src_bpr;
            uint8_t* __restrict__ drow = dst_base + (size_t)y * dst_bpr;
            #pragma clang loop vectorize(enable)
            for (uint32_t x = 0; x < ew; x += 2) {
                int r0 = srow[x * 3 + 0];
                int g0 = srow[x * 3 + 1];
                int b0 = srow[x * 3 + 2];
                int r1 = srow[(x + 1) * 3 + 0];
                int g1 = srow[(x + 1) * 3 + 1];
                int b1 = srow[(x + 1) * 3 + 2];

                int y0 = ((66 * r0 + 129 * g0 + 25 * b0 + 128) >> 8) + 16;
                int y1 = ((66 * r1 + 129 * g1 + 25 * b1 + 128) >> 8) + 16;
                int rm = (r0 + r1 + 1) >> 1;
                int gm = (g0 + g1 + 1) >> 1;
                int bm = (b0 + b1 + 1) >> 1;
                int cb = ((-38 * rm - 74 * gm + 112 * bm + 128) >> 8) + 128;
                int cr = ((112 * rm - 94 * gm - 18 * bm + 128) >> 8) + 128;

                size_t di = (size_t)x * 2;
                drow[di + 0] = clamp_u8(cb);
                drow[di + 1] = clamp_u8(y0);
                drow[di + 2] = clamp_u8(cr);
                drow[di + 3] = clamp_u8(y1);
            }
        }
    }

    CVPixelBufferUnlockBaseAddress(pb, 0);

    CMSampleBufferRef sample = nullptr;
    CMSampleTimingInfo timing = {
        .duration = kCMTimeInvalid,
        .presentationTimeStamp = CMTimeMake((int64_t)clock_gettime_nsec_np(CLOCK_UPTIME_RAW), 1000000000),
        .decodeTimeStamp = kCMTimeInvalid,
    };
    OSStatus sb_err = CMSampleBufferCreateForImageBuffer(
        kCFAllocatorDefault,
        pb,
        true,
        nullptr,
        nullptr,
        vc->fmt,
        &timing,
        &sample
    );
    CVPixelBufferRelease(pb);

    if (sb_err != noErr || !sample) {
        if (sample) CFRelease(sample);
        return false;
    }

    OSStatus eq_err = CMSimpleQueueEnqueue(vc->queue, sample);
    if (eq_err != noErr) {
        CFRelease(sample);
        return false;
    }
    return true;
}

// ============================================================================
// Part 3: Native AppKit + CAMetalLayer Live Preview Window (Zero-Blit Blit)
// ============================================================================

@interface SFPreviewView : NSView
@property (nonatomic, assign) std::queue<int32_t>* keyQueue;
@end

@implementation SFPreviewView
- (BOOL)acceptsFirstResponder { return YES; }
- (void)keyDown:(NSEvent*)event {
    NSString* chars = [event.charactersIgnoringModifiers lowercaseString];
    if (!chars || chars.length == 0 || !self.keyQueue) return;
    unichar c = [chars characterAtIndex:0];
    int32_t code = SF_KEY_NONE;
    if (c == 'q' || c == 27) code = SF_KEY_QUIT;
    else if (c == 'b') code = SF_KEY_TOGGLE_LAPLACIAN;
    else if (c == 'c') code = SF_KEY_TOGGLE_COLOR;
    else if (c == 's') code = SF_KEY_TOGGLE_SPLIT;
    else if (c == 'm') code = SF_KEY_TOGGLE_SEMANTIC;
    else if (c == 'o') code = SF_KEY_TOGGLE_STABILIZE;
    else if (c == ' ') code = SF_KEY_TOGGLE_PAUSE;
    else if (c == 'h') code = SF_KEY_TOGGLE_SHARPEN;
    if (code != SF_KEY_NONE) self.keyQueue->push(code);
}
@end

@interface SFWinDelegate : NSObject <NSWindowDelegate>
@property (nonatomic, assign) bool* openFlag;
@end

@implementation SFWinDelegate
- (void)windowWillClose:(NSNotification*)notification {
    (void)notification;
    if (self.openFlag) *self.openFlag = false;
}
@end

struct MacWindow {
    NSWindow* window = nil;
    SFPreviewView* view = nil;
    SFWinDelegate* delegate = nil;
    CAMetalLayer* layer = nil;
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    std::vector<uint8_t> bgra_scratch;
    std::queue<int32_t> key_queue;
    bool open = true;
};

static void pump_appkit_events() {
    @autoreleasepool {
        NSEvent* ev;
        while ((ev = [NSApp nextEventMatchingMask:NSEventMaskAny
                                        untilDate:[NSDate distantPast]
                                           inMode:NSDefaultRunLoopMode
                                          dequeue:YES]) != nil) {
            [NSApp sendEvent:ev];
        }
        [NSApp updateWindows];
    }
}

MacWindow* sf_win_create(const char* title, uint32_t width, uint32_t height) {
    @autoreleasepool {
        if (![NSThread isMainThread]) {
            fprintf(stderr, "[AppKit] sf_win_create must be called on the main thread.\n");
            return nullptr;
        }
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
        [NSApp finishLaunching];

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = dev ? [dev newCommandQueue] : nil;
        if (!dev || !q) return nullptr;

        auto* win = new MacWindow();
        win->device = dev;
        win->queue = q;

        NSRect frame = NSMakeRect(100, 100, width, height);
        NSWindowStyleMask style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                  NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable;
        win->window = [[NSWindow alloc] initWithContentRect:frame
                                                  styleMask:style
                                                    backing:NSBackingStoreBuffered
                                                      defer:NO];
        // Critical under ARC: prevent AppKit from double-releasing NSWindow on close!
        win->window.releasedWhenClosed = NO;
        win->window.title = [NSString stringWithUTF8String:(title ? title : "Silicon-Face")];
        win->delegate = [[SFWinDelegate alloc] init];
        win->delegate.openFlag = &win->open;
        win->window.delegate = win->delegate;

        win->view = [[SFPreviewView alloc] initWithFrame:frame];
        win->view.keyQueue = &win->key_queue;
        win->view.wantsLayer = YES;

        win->layer = [CAMetalLayer layer];
        win->layer.device = win->device;
        win->layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
        win->layer.framebufferOnly = NO;
        win->layer.displaySyncEnabled = YES;
        win->layer.drawableSize = CGSizeMake(width, height);
        win->view.layer = win->layer;

        win->window.contentView = win->view;
        [win->window makeFirstResponder:win->view];
        [win->window makeKeyAndOrderFront:nil];
        [NSApp activateIgnoringOtherApps:YES];
        pump_appkit_events();
        return win;
    }
}

void sf_win_destroy(MacWindow* win) {
    if (!win) return;
    @autoreleasepool {
        if (win->delegate) win->delegate.openFlag = nullptr;
        if (win->view) win->view.keyQueue = nullptr;
        if (win->window) {
            win->window.delegate = nil;
            win->window.contentView = nil;
            [win->window close];
        }
        pump_appkit_events();
    }
    delete win;
}

void sf_win_set_title(MacWindow* win, const char* title) {
    if (!win || !win->window || !title) return;
    @autoreleasepool {
        win->window.title = [NSString stringWithUTF8String:title];
    }
}

bool sf_win_present_rgb(MacWindow* win, const uint8_t* rgb, uint32_t w, uint32_t h) {
    if (!win || !win->open || !rgb || w == 0 || h == 0) return false;
    @autoreleasepool {
        pump_appkit_events();
        if (!win->open) return false;

        CGSize cur = win->layer.drawableSize;
        if ((uint32_t)cur.width != w || (uint32_t)cur.height != h) {
            win->layer.drawableSize = CGSizeMake(w, h);
        }

        id<CAMetalDrawable> drawable = [win->layer nextDrawable];
        if (!drawable) return false;

        win->bgra_scratch.resize((size_t)w * h * 4);
        uint8_t* dst = win->bgra_scratch.data();
        size_t n = (size_t)w * h;
        for (size_t i = 0; i < n; ++i) {
            dst[i * 4 + 0] = rgb[i * 3 + 2];
            dst[i * 4 + 1] = rgb[i * 3 + 1];
            dst[i * 4 + 2] = rgb[i * 3 + 0];
            dst[i * 4 + 3] = 255;
        }

        id<MTLTexture> tex = drawable.texture;
        if (!tex || tex.width < w || tex.height < h) return false;
        MTLRegion region = MTLRegionMake2D(0, 0, w, h);
        [tex replaceRegion:region mipmapLevel:0 withBytes:dst bytesPerRow:(size_t)w * 4];

        id<MTLCommandBuffer> cb = [win->queue commandBuffer];
        [cb presentDrawable:drawable];
        [cb commit];
        return true;
    }
}

bool sf_win_is_open(MacWindow* win) {
    if (!win) return false;
    pump_appkit_events();
    return win->open;
}

int32_t sf_win_poll_key(MacWindow* win) {
    if (!win) return SF_KEY_NONE;
    pump_appkit_events();
    if (win->key_queue.empty()) return SF_KEY_NONE;
    int32_t k = win->key_queue.front();
    win->key_queue.pop();
    return k;
}

// ============================================================================
// Part 4: Native macOS Desktop App Window (AppKit + WKWebView, Zero Electron)
// ============================================================================

@interface SFAppDelegate : NSObject <NSApplicationDelegate, NSWindowDelegate, WKNavigationDelegate>
@property (nonatomic, strong) NSWindow* window;
@property (nonatomic, strong) WKWebView* webview;
@end

@implementation SFAppDelegate
- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication*)sender {
    (void)sender;
    return YES;
}
- (void)webViewWebContentProcessDidTerminate:(WKWebView*)webView {
    fprintf(stderr, "[WKWebView] WebContent process terminated — reloading Studio UI cleanly.\n");
    [webView reload];
}
- (void)windowWillClose:(NSNotification*)notification {
    (void)notification;
    [NSApp stop:nil];
    // Post a dummy event so -[NSApp run] exits immediately
    NSEvent* ev = [NSEvent otherEventWithType:NSEventTypeApplicationDefined
                                     location:NSMakePoint(0, 0)
                                modifierFlags:0
                                    timestamp:0
                                 windowNumber:0
                                      context:nil
                                      subtype:0
                                        data1:0
                                        data2:0];
    [NSApp postEvent:ev atStart:YES];
}
@end

static void setup_standard_menus(NSString* appName) {
    NSMenu* menubar = [[NSMenu alloc] init];
    NSMenuItem* appMenuItem = [[NSMenuItem alloc] init];
    [menubar addItem:appMenuItem];
    [NSApp setMainMenu:menubar];

    NSMenu* appMenu = [[NSMenu alloc] init];
    NSMenuItem* quitItem = [[NSMenuItem alloc]
        initWithTitle:[NSString stringWithFormat:@"Quit %@", appName]
               action:@selector(terminate:)
        keyEquivalent:@"q"];
    [appMenu addItem:quitItem];
    [appMenuItem setSubmenu:appMenu];

    NSMenuItem* editItem = [[NSMenuItem alloc] initWithTitle:@"Edit" action:nil keyEquivalent:@""];
    [menubar addItem:editItem];
    NSMenu* editMenu = [[NSMenu alloc] initWithTitle:@"Edit"];
    [editMenu addItemWithTitle:@"Undo" action:@selector(undo:) keyEquivalent:@"z"];
    [editMenu addItemWithTitle:@"Redo" action:@selector(redo:) keyEquivalent:@"Z"];
    [editMenu addItem:[NSMenuItem separatorItem]];
    [editMenu addItemWithTitle:@"Cut" action:@selector(cut:) keyEquivalent:@"x"];
    [editMenu addItemWithTitle:@"Copy" action:@selector(copy:) keyEquivalent:@"c"];
    [editMenu addItemWithTitle:@"Paste" action:@selector(paste:) keyEquivalent:@"v"];
    [editMenu addItemWithTitle:@"Select All" action:@selector(selectAll:) keyEquivalent:@"a"];
    [editItem setSubmenu:editMenu];
}

bool sf_webview_run(const char* url, const char* title, uint32_t width, uint32_t height) {
    if (!url || !title) return false;
    @autoreleasepool {
        if (![NSThread isMainThread]) {
            fprintf(stderr, "[AppKit] sf_webview_run must be called on the main thread.\n");
            return false;
        }
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
        NSString* nsTitle = [NSString stringWithUTF8String:title];
        setup_standard_menus(nsTitle);

        SFAppDelegate* appDel = [[SFAppDelegate alloc] init];
        [NSApp setDelegate:appDel];

        NSRect frame = NSMakeRect(0, 0, width, height);
        NSWindowStyleMask style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                  NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable;
        NSWindow* window = [[NSWindow alloc] initWithContentRect:frame
                                                       styleMask:style
                                                         backing:NSBackingStoreBuffered
                                                           defer:NO];
        window.releasedWhenClosed = NO;
        window.title = nsTitle;
        window.minSize = NSMakeSize(1024, 660);
        window.delegate = appDel;
        // Native dark macOS studio chrome + dark backing surface eliminates the mismatched
        // white titlebar and prevents a blinding white WKWebView flash during initial boot.
        window.appearance = [NSAppearance appearanceNamed:NSAppearanceNameDarkAqua];
        window.backgroundColor = [NSColor colorWithSRGBRed:0.067 green:0.067 blue:0.075 alpha:1.0];
        [window center];
        appDel.window = window;

        WKWebViewConfiguration* cfg = [[WKWebViewConfiguration alloc] init];
        cfg.mediaTypesRequiringUserActionForPlayback = WKAudiovisualMediaTypeNone;
        [cfg.preferences setValue:@YES forKey:@"developerExtrasEnabled"];

        WKWebView* webview = [[WKWebView alloc] initWithFrame:frame configuration:cfg];
        webview.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
        webview.navigationDelegate = appDel;
        [webview setValue:@NO forKey:@"drawsBackground"];
        appDel.webview = webview;
        NSURL* nsUrl = [NSURL URLWithString:[NSString stringWithUTF8String:url]];
        [webview loadRequest:[NSURLRequest requestWithURL:nsUrl]];

        window.contentView = webview;
        [window makeKeyAndOrderFront:nil];
        [NSApp activateIgnoringOtherApps:YES];

        [NSApp run];

        window.delegate = nil;
        window.contentView = nil;
        [window close];
        return true;
    }
}
