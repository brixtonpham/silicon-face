#include <metal_stdlib>
using namespace metal;

// ============================================================================
// 1. GPU Bilinear Affine Warp + Crop + NCHW Float32 Normalize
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

inline float3 sample_rgb_bilinear(
    device const uchar* img,
    uint32_t w,
    uint32_t h,
    float sx,
    float sy
) {
    float x = clamp(sx, 0.0f, float(w - 1));
    float y = clamp(sy, 0.0f, float(h - 1));
    int x0 = int(floor(x));
    int y0 = int(floor(y));
    int x1 = min(x0 + 1, int(w - 1));
    int y1 = min(y0 + 1, int(h - 1));
    float fx = x - float(x0);
    float fy = y - float(y0);

    uint i00 = (uint(y0) * w + uint(x0)) * 3u;
    uint i10 = (uint(y0) * w + uint(x1)) * 3u;
    uint i01 = (uint(y1) * w + uint(x0)) * 3u;
    uint i11 = (uint(y1) * w + uint(x1)) * 3u;

    float3 c00 = float3(img[i00], img[i00+1], img[i00+2]);
    float3 c10 = float3(img[i10], img[i10+1], img[i10+2]);
    float3 c01 = float3(img[i01], img[i01+1], img[i01+2]);
    float3 c11 = float3(img[i11], img[i11+1], img[i11+2]);

    float3 top = mix(c00, c10, fx);
    float3 bot = mix(c01, c11, fx);
    return mix(top, bot, fy) * (1.0f / 255.0f);
}

kernel void warp_align_nchw(
    device const uchar* frame_rgb   [[buffer(0)]],
    device float*       out_nchw    [[buffer(1)]],
    device float*       out_hwc     [[buffer(2)]],
    constant WarpAlignArgs& a       [[buffer(3)]],
    uint2 gid                       [[thread_position_in_grid]]
) {
    if (gid.x >= a.dst_size || gid.y >= a.dst_size) return;

    float dx = float(gid.x);
    float dy = float(gid.y);
    float sx = a.inv_m0 * dx + a.inv_m1 * dy + a.inv_m2;
    float sy = a.inv_m3 * dx + a.inv_m4 * dy + a.inv_m5;

    float3 rgb = sample_rgb_bilinear(frame_rgb, a.frame_w, a.frame_h, sx, sy);

    uint plane = a.dst_size * a.dst_size;
    uint idx = gid.y * a.dst_size + gid.x;
    out_nchw[0u * plane + idx] = (rgb.x - a.mean_r) / a.std_r;
    out_nchw[1u * plane + idx] = (rgb.y - a.mean_g) / a.std_g;
    out_nchw[2u * plane + idx] = (rgb.z - a.mean_b) / a.std_b;

    if (a.write_hwc != 0u) {
        uint hidx = idx * 3u;
        out_hwc[hidx + 0u] = rgb.x;
        out_hwc[hidx + 1u] = rgb.y;
        out_hwc[hidx + 2u] = rgb.z;
    }
}

// ============================================================================
// 1b. GPU SCRFD Letterbox Resize + NCHW Normalize (Eliminates CPU 4.9MB Alloc)
// ============================================================================
struct ScrfdLetterboxArgs {
    uint32_t frame_w;
    uint32_t frame_h;
    uint32_t det_size;
    uint32_t new_w;
    uint32_t new_h;
    float    sx_ratio;
    float    sy_ratio;
};

kernel void scrfd_letterbox_nchw(
    device const uchar* frame_rgb     [[buffer(0)]],
    device float*       out_nchw      [[buffer(1)]],
    constant ScrfdLetterboxArgs& a    [[buffer(2)]],
    uint2 gid                         [[thread_position_in_grid]]
) {
    if (gid.x >= a.det_size || gid.y >= a.det_size) return;
    uint plane = a.det_size * a.det_size;
    uint idx = gid.y * a.det_size + gid.x;

    if (gid.x >= a.new_w || gid.y >= a.new_h) {
        constexpr float pad = -127.5f / 128.0f;
        out_nchw[0u * plane + idx] = pad;
        out_nchw[1u * plane + idx] = pad;
        out_nchw[2u * plane + idx] = pad;
        return;
    }

    float sx = (float(gid.x) + 0.5f) * a.sx_ratio - 0.5f;
    float sy = (float(gid.y) + 0.5f) * a.sy_ratio - 0.5f;
    float3 rgb01 = sample_rgb_bilinear(frame_rgb, a.frame_w, a.frame_h, sx, sy);
    float3 norm = (rgb01 * 255.0f - 127.5f) * (1.0f / 128.0f);
    out_nchw[0u * plane + idx] = norm.x;
    out_nchw[1u * plane + idx] = norm.y;
    out_nchw[2u * plane + idx] = norm.z;
}

// ============================================================================
// 2. CIE Lab Skin-Only Color Transfer + Eye-Color Protection
// ============================================================================
struct LabTransferArgs {
    uint32_t size;
    float strength;
    float chroma_ratio;
    float src_mean_l; float src_mean_a; float src_mean_b;
    float src_std_l;  float src_std_a;  float src_std_b;
    float tgt_mean_l; float tgt_mean_a; float tgt_mean_b;
    float tgt_std_l;  float tgt_std_a;  float tgt_std_b;
};

inline float srgb_to_linear(float c) {
    return (c <= 0.04045f) ? (c / 12.92f) : pow((c + 0.055f) / 1.055f, 2.4f);
}
inline float linear_to_srgb(float c) {
    c = max(c, 0.0f);
    return (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * pow(c, 1.0f / 2.4f) - 0.055f);
}
inline float lab_f(float t) {
    return (t > 0.0088564516f) ? pow(t, 1.0f / 3.0f) : (7.787037f * t + 16.0f / 116.0f);
}
inline float lab_finv(float t) {
    float t3 = t * t * t;
    return (t3 > 0.0088564516f) ? t3 : ((t - 16.0f / 116.0f) / 7.787037f);
}

inline float3 rgb_to_lab(float3 rgb) {
    float r = srgb_to_linear(clamp(rgb.x, 0.0f, 1.0f));
    float g = srgb_to_linear(clamp(rgb.y, 0.0f, 1.0f));
    float b = srgb_to_linear(clamp(rgb.z, 0.0f, 1.0f));
    // sRGB D65 -> XYZ
    float x = (0.4124564f * r + 0.3575761f * g + 0.1804375f * b) / 0.95047f;
    float y = (0.2126729f * r + 0.7151522f * g + 0.0721750f * b) / 1.00000f;
    float z = (0.0193339f * r + 0.1191920f * g + 0.9503041f * b) / 1.08883f;
    float fx = lab_f(x);
    float fy = lab_f(y);
    float fz = lab_f(z);
    return float3(116.0f * fy - 16.0f, 500.0f * (fx - fy), 200.0f * (fy - fz));
}

inline float3 lab_to_rgb(float3 lab) {
    float fy = (lab.x + 16.0f) / 116.0f;
    float fx = fy + lab.y / 500.0f;
    float fz = fy - lab.z / 200.0f;
    float x = 0.95047f * lab_finv(fx);
    float y = 1.00000f * lab_finv(fy);
    float z = 1.08883f * lab_finv(fz);
    float r =  3.2404542f * x - 1.5371385f * y - 0.4985314f * z;
    float g = -0.9692660f * x + 1.8760108f * y + 0.0415560f * z;
    float b =  0.0556434f * x - 0.2040259f * y + 1.0572252f * z;
    return clamp(float3(linear_to_srgb(r), linear_to_srgb(g), linear_to_srgb(b)), 0.0f, 1.0f);
}

inline float3 load_rgb_clamped(device const float* img, uint32_t size, int x, int y) {
    int cx = clamp(x, 0, int(size) - 1);
    int cy = clamp(y, 0, int(size) - 1);
    uint h = (uint(cy) * size + uint(cx)) * 3u;
    return float3(img[h], img[h+1], img[h+2]);
}

inline float3 coarse_lab_9tap(device const float* img, uint32_t size, int x, int y, int r) {
    int d = max(1, (r * 7) / 10);
    float3 acc = 4.0f * rgb_to_lab(load_rgb_clamped(img, size, x, y));
    acc += 2.0f * (
        rgb_to_lab(load_rgb_clamped(img, size, x - r, y)) +
        rgb_to_lab(load_rgb_clamped(img, size, x + r, y)) +
        rgb_to_lab(load_rgb_clamped(img, size, x, y - r)) +
        rgb_to_lab(load_rgb_clamped(img, size, x, y + r))
    );
    acc += (
        rgb_to_lab(load_rgb_clamped(img, size, x - d, y - d)) +
        rgb_to_lab(load_rgb_clamped(img, size, x + d, y - d)) +
        rgb_to_lab(load_rgb_clamped(img, size, x - d, y + d)) +
        rgb_to_lab(load_rgb_clamped(img, size, x + d, y + d))
    );
    return acc * (1.0f / 16.0f);
}

kernel void lab_skin_color_transfer(
    device const float* fake_rgb     [[buffer(0)]],
    device const float* eye_protect  [[buffer(1)]],
    device float*       out_rgb      [[buffer(2)]],
    constant LabTransferArgs& a      [[buffer(3)]],
    device const float* tgt_rgb      [[buffer(4)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    if (gid.x >= a.size || gid.y >= a.size) return;
    int x = int(gid.x);
    int y = int(gid.y);
    uint idx = gid.y * a.size + gid.x;
    uint h = idx * 3u;
    float3 rgb = float3(fake_rgb[h], fake_rgb[h+1], fake_rgb[h+2]);

    if (a.strength <= 0.001f) {
        out_rgb[h] = rgb.x; out_rgb[h+1] = rgb.y; out_rgb[h+2] = rgb.z;
        return;
    }

    float3 lab = rgb_to_lab(rgb);
    // Clamp std ratios to prevent unnatural contrast blowup under harsh shadows/bright light
    float rl = clamp(a.tgt_std_l / max(a.src_std_l, 1.0f), 0.70f, 1.32f);
    float ra = clamp(a.tgt_std_a / max(a.src_std_a, 1.0f), 0.75f, 1.24f);
    float rb = clamp(a.tgt_std_b / max(a.src_std_b, 1.0f), 0.75f, 1.24f);

    float3 matched;
    matched.x = (lab.x - a.src_mean_l) * rl + a.tgt_mean_l;
    matched.y = (lab.y - a.src_mean_a) * ra + a.tgt_mean_a;
    matched.z = (lab.z - a.src_mean_b) * rb + a.tgt_mean_b;

    float protect = clamp(eye_protect[idx], 0.0f, 1.0f);

    // Decoupled linear 3D macro Lab transfer (mode-switch-free, continuous across all lighting):
    //   - L* keeps ultra-gentle 0.25x (clamp ±8) so driving nose/brow geometry NEVER leaks into
    //     ArcFace/AdaFace identity embeddings.
    //   - Zero-mean spatial (a*, b*) at 0.70x restores the 3D Lambertian nose-vs-cheek color-flash
    //     reflectance gradient flattened by HyperSwap's AdaIN without shifting global mean skin b*.
    int r_coarse = max(14, int((a.size * 18u) / 256u));
    float3 coarse_fake = coarse_lab_9tap(fake_rgb, a.size, x, y, r_coarse);
    float3 coarse_tgt  = coarse_lab_9tap(tgt_rgb,  a.size, x, y, r_coarse);

    float local_delta_l = (coarse_tgt.x - a.tgt_mean_l) - (coarse_fake.x - a.src_mean_l) * rl;
    matched.x += clamp(local_delta_l, -8.0f, 8.0f) * 0.25f * (1.0f - protect);

    float w_chroma = a.strength * clamp(a.chroma_ratio, 0.0f, 1.0f) * (1.0f - protect);
    float w_luma   = a.strength * (1.0f - 0.5f * protect);

    float2 local_delta_ab =
        (coarse_tgt.yz - float2(a.tgt_mean_a, a.tgt_mean_b))
        - (coarse_fake.yz - float2(a.src_mean_a, a.src_mean_b)) * float2(ra, rb);
    float eye_free = 1.0f - protect;
    float ab_spatial_gain = 0.88f * a.strength * eye_free * eye_free;

    float out_l = mix(lab.x, matched.x, w_luma);
    // Soft knee ONLY at the very top (>95) to avoid hard RGB 1.0 clip without ever muddying bright skin
    if (out_l > 95.0f) {
        out_l = 95.0f + 4.5f * tanh((out_l - 95.0f) / 6.0f);
    }

    float2 out_ab = mix(lab.yz, matched.yz, w_chroma)
        + clamp(local_delta_ab, -20.0f, 20.0f) * ab_spatial_gain;

    float3 blended_lab = float3(
        clamp(out_l, 0.0f, 99.5f),
        clamp(out_ab.x, -90.0f, 90.0f),
        clamp(out_ab.y, -90.0f, 90.0f)
    );
    float3 res = lab_to_rgb(blended_lab);
    out_rgb[h] = res.x; out_rgb[h+1] = res.y; out_rgb[h+2] = res.z;
}

// ============================================================================
// 3. Edge-Aware Unsharp Clarity + Highlight-Aware Chroma-Speckle Pore Transfer
// ============================================================================
struct DetailArgs {
    uint32_t size;
    float sharpen_strength;
    float pore_transfer;
};

kernel void detail_and_pore_enhance(
    device const float* src_rgb  [[buffer(0)]],
    device const float* tgt_rgb  [[buffer(1)]],
    device const float* eye_prot [[buffer(2)]],
    device float*       out_rgb  [[buffer(3)]],
    constant DetailArgs& a       [[buffer(4)]],
    uint2 gid                    [[thread_position_in_grid]]
) {
    if (gid.x >= a.size || gid.y >= a.size) return;
    int x = int(gid.x);
    int y = int(gid.y);
    uint idx = gid.y * a.size + gid.x;
    uint h = idx * 3u;

    float3 c_src = load_rgb_clamped(src_rgb, a.size, x, y);
    if (a.sharpen_strength <= 0.001f && a.pore_transfer <= 0.001f) {
        out_rgb[h] = c_src.x; out_rgb[h+1] = c_src.y; out_rgb[h+2] = c_src.z;
        return;
    }

    // Dual-band edge-aware clarity:
    // 1) 3x3 Gaussian fine detail (eyelashes, iris catchlights, lip edges)
    float3 blur3 = (
        load_rgb_clamped(src_rgb, a.size, x-1, y-1) + 2.0f * load_rgb_clamped(src_rgb, a.size, x, y-1) + load_rgb_clamped(src_rgb, a.size, x+1, y-1) +
        2.0f * load_rgb_clamped(src_rgb, a.size, x-1, y) + 4.0f * c_src + 2.0f * load_rgb_clamped(src_rgb, a.size, x+1, y) +
        load_rgb_clamped(src_rgb, a.size, x-1, y+1) + 2.0f * load_rgb_clamped(src_rgb, a.size, x, y+1) + load_rgb_clamped(src_rgb, a.size, x+1, y+1)
    ) * (1.0f / 16.0f);

    // 2) Radius-2 sparse Gaussian medium structure (eyebrow hairs, eyelid & nose contours)
    float3 blur5 = (
        4.0f * blur3 +
        load_rgb_clamped(src_rgb, a.size, x-2, y) + load_rgb_clamped(src_rgb, a.size, x+2, y) +
        load_rgb_clamped(src_rgb, a.size, x, y-2) + load_rgb_clamped(src_rgb, a.size, x, y+2) +
        0.5f * (
            load_rgb_clamped(src_rgb, a.size, x-2, y-2) + load_rgb_clamped(src_rgb, a.size, x+2, y-2) +
            load_rgb_clamped(src_rgb, a.size, x-2, y+2) + load_rgb_clamped(src_rgb, a.size, x+2, y+2)
        )
    ) * (1.0f / 10.0f);

    float eye_w = clamp(eye_prot[idx], 0.0f, 1.0f);
    float luma_src = dot(c_src, float3(0.299f, 0.587f, 0.114f));
    float3 hf_fine = c_src - blur3;
    float hf_med_luma = dot(c_src - blur5, float3(0.299f, 0.587f, 0.114f));
    // Noise-floor coring keeps smooth skin ringing-free while crisping real edges; gently damp USM on bright skin
    float coring = smoothstep(0.008f, 0.032f, abs(hf_med_luma));
    float bright_usm_damp = 1.0f - 0.35f * smoothstep(0.68f, 0.90f, luma_src) * (1.0f - eye_w);
    float eye_boost = 1.0f + 0.30f * eye_w;
    float3 usm_fine = clamp(hf_fine * (a.sharpen_strength * eye_boost * bright_usm_damp), -0.10f, 0.10f);
    float usm_med = clamp(hf_med_luma * (a.sharpen_strength * 0.45f * coring * eye_boost * bright_usm_damp), -0.06f, 0.06f);
    float3 usm = usm_fine + float3(usm_med);

    float3 pore_delta = float3(0.0f);
    if (a.pore_transfer > 0.001f) {
        float3 c_tgt = load_rgb_clamped(tgt_rgb, a.size, x, y);
        float3 blur_tgt = (
            load_rgb_clamped(tgt_rgb, a.size, x-1, y-1) + 2.0f * load_rgb_clamped(tgt_rgb, a.size, x, y-1) + load_rgb_clamped(tgt_rgb, a.size, x+1, y-1) +
            2.0f * load_rgb_clamped(tgt_rgb, a.size, x-1, y) + 4.0f * c_tgt + 2.0f * load_rgb_clamped(tgt_rgb, a.size, x+1, y) +
            load_rgb_clamped(tgt_rgb, a.size, x-1, y+1) + 2.0f * load_rgb_clamped(tgt_rgb, a.size, x, y+1) + load_rgb_clamped(tgt_rgb, a.size, x+1, y+1)
        ) * (1.0f / 16.0f);
        // Transfer luminance + subtle natural CMOS chroma speckle (28%), boosted gently on bright skin, skip eyes!
        float3 hf_tgt = c_tgt - blur_tgt;
        float hf_luma = dot(hf_tgt, float3(0.299f, 0.587f, 0.114f));
        float3 hf_chroma = hf_tgt - float3(hf_luma);
        float skin_gate = 1.0f - eye_w;
        float bright_boost = 1.0f + 0.40f * smoothstep(0.58f, 0.86f, luma_src);
        float p_luma = clamp(hf_luma * a.pore_transfer * bright_boost * skin_gate, -0.052f, 0.052f);
        float3 p_chroma = clamp(hf_chroma * (a.pore_transfer * 0.28f * bright_boost * skin_gate), -0.018f, 0.018f);
        pore_delta = float3(p_luma) + p_chroma;
    }

    float3 res = clamp(c_src + usm + pore_delta, 0.0f, 1.0f);
    out_rgb[h] = res.x; out_rgb[h+1] = res.y; out_rgb[h+2] = res.z;
}

// ============================================================================
// 4. 4-Level Multi-Band Laplacian Pyramid Blending on Metal GPU
// ============================================================================
struct PyrArgs {
    uint32_t src_size;
    uint32_t dst_size;
    uint32_t channels;     // 1 for mask, 3 for rgb
    uint32_t clamp_output; // 1 on final reconstruction level (lvl == 0), 0 on intermediate levels
    float    mask_boost;   // 1.0 on lvl 0, 1.5 on coarse levels (1..3)
};

// 5-tap Burt-Adelson kernel [1, 4, 6, 4, 1] / 16
constant float K5[5] = { 0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f };

kernel void pyr_downsample(
    device const float* src [[buffer(0)]],
    device float*       dst [[buffer(1)]],
    constant PyrArgs&   a   [[buffer(2)]],
    uint2 gid               [[thread_position_in_grid]]
) {
    if (gid.x >= a.dst_size || gid.y >= a.dst_size) return;
    int cx = int(gid.x) * 2;
    int cy = int(gid.y) * 2;
    int s = int(a.src_size);

    for (uint c = 0u; c < a.channels; ++c) {
        float acc = 0.0f;
        for (int dy = -2; dy <= 2; ++dy) {
            int sy = clamp(cy + dy, 0, s - 1);
            float wy = K5[dy + 2];
            for (int dx = -2; dx <= 2; ++dx) {
                int sx = clamp(cx + dx, 0, s - 1);
                float w = wy * K5[dx + 2];
                acc += w * src[(uint(sy) * a.src_size + uint(sx)) * a.channels + c];
            }
        }
        dst[(gid.y * a.dst_size + gid.x) * a.channels + c] = acc;
    }
}

// Upsample coarse [src_size] to fine [dst_size] via bilinear interpolation
inline float sample_f_bilinear(
    device const float* img,
    uint32_t size,
    uint32_t channels,
    uint32_t c,
    float sx,
    float sy
) {
    float x = clamp(sx, 0.0f, float(size - 1));
    float y = clamp(sy, 0.0f, float(size - 1));
    int x0 = int(floor(x));
    int y0 = int(floor(y));
    int x1 = min(x0 + 1, int(size - 1));
    int y1 = min(y0 + 1, int(size - 1));
    float fx = x - float(x0);
    float fy = y - float(y0);
    float v00 = img[(uint(y0) * size + uint(x0)) * channels + c];
    float v10 = img[(uint(y0) * size + uint(x1)) * channels + c];
    float v01 = img[(uint(y1) * size + uint(x0)) * channels + c];
    float v11 = img[(uint(y1) * size + uint(x1)) * channels + c];
    return mix(mix(v00, v10, fx), mix(v01, v11, fx), fy);
}

// Compute Laplacian band L = fine - up(coarse) AND blend: L_out = m*L_src + (1-m)*L_tgt
kernel void pyr_laplacian_blend_level(
    device const float* fine_src   [[buffer(0)]],
    device const float* coarse_src [[buffer(1)]],
    device const float* fine_tgt   [[buffer(2)]],
    device const float* coarse_tgt [[buffer(3)]],
    device const float* mask_lvl   [[buffer(4)]],
    device float*       lap_out    [[buffer(5)]],
    constant PyrArgs&   a          [[buffer(6)]],
    uint2 gid                      [[thread_position_in_grid]]
) {
    if (gid.x >= a.dst_size || gid.y >= a.dst_size) return;
    // Exact inverse of pyr_downsample (coarse g <-> fine 2*g) -> zero diagonal shift!
    float sx = float(gid.x) * 0.5f;
    float sy = float(gid.y) * 0.5f;
    uint idx = gid.y * a.dst_size + gid.x;
    float m = clamp(mask_lvl[idx] * a.mask_boost, 0.0f, 1.0f);

    for (uint c = 0u; c < 3u; ++c) {
        float up_s = sample_f_bilinear(coarse_src, a.src_size, 3u, c, sx, sy);
        float up_t = sample_f_bilinear(coarse_tgt, a.src_size, 3u, c, sx, sy);
        float ls = fine_src[idx * 3u + c] - up_s;
        float lt = fine_tgt[idx * 3u + c] - up_t;
        lap_out[idx * 3u + c] = mix(lt, ls, m);
    }
}

// Coarsest base level blend: base = mix(tgt, src, mask)
kernel void pyr_blend_base(
    device const float* src      [[buffer(0)]],
    device const float* tgt      [[buffer(1)]],
    device const float* mask_lvl [[buffer(2)]],
    device float*       out_base [[buffer(3)]],
    constant PyrArgs&   a        [[buffer(4)]],
    uint2 gid                    [[thread_position_in_grid]]
) {
    if (gid.x >= a.dst_size || gid.y >= a.dst_size) return;
    uint idx = gid.y * a.dst_size + gid.x;
    float m = clamp(mask_lvl[idx] * a.mask_boost, 0.0f, 1.0f);
    for (uint c = 0u; c < 3u; ++c) {
        out_base[idx * 3u + c] = mix(tgt[idx * 3u + c], src[idx * 3u + c], m);
    }
}

// Reconstruct: fine_out = up(coarse_in) + lap_band (clamped only on final lvl==0)
kernel void pyr_reconstruct(
    device const float* coarse_in [[buffer(0)]],
    device const float* lap_band  [[buffer(1)]],
    device float*       fine_out  [[buffer(2)]],
    constant PyrArgs&   a         [[buffer(3)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    if (gid.x >= a.dst_size || gid.y >= a.dst_size) return;
    float sx = float(gid.x) * 0.5f;
    float sy = float(gid.y) * 0.5f;
    uint idx = gid.y * a.dst_size + gid.x;
    for (uint c = 0u; c < 3u; ++c) {
        float up = sample_f_bilinear(coarse_in, a.src_size, 3u, c, sx, sy);
        float v = up + lap_band[idx * 3u + c];
        fine_out[idx * 3u + c] = (a.clamp_output != 0u) ? clamp(v, 0.0f, 1.0f) : v;
    }
}

// ============================================================================
// 5. GPU Inverse-Affine Composite onto Full-Frame RGB24 (ROI-bounded)
// ============================================================================
struct CompositeArgs {
    uint32_t frame_w;
    uint32_t frame_h;
    uint32_t crop_size;
    uint32_t roi_x;
    uint32_t roi_y;
    uint32_t roi_w;
    uint32_t roi_h;
    uint32_t use_preblended; // 1 = blended crop already matches target at boundary; use smooth outer feather
    uint32_t split_screen;
    float pore_transfer;
    float m0; float m1; float m2; // forward M: frame(x,y) -> crop(u,v)
    float m3; float m4; float m5;
};

// Catmull-Rom bicubic interpolation for crisp upscaling from 256 -> high-res frame
inline float cubic_weight(float t) {
    float a = -0.5f;
    float at = abs(t);
    if (at <= 1.0f) {
        return (a + 2.0f) * at * at * at - (a + 3.0f) * at * at + 1.0f;
    } else if (at < 2.0f) {
        return a * at * at * at - 5.0f * a * at * at + 8.0f * a * at - 4.0f * a;
    }
    return 0.0f;
}

inline float3 sample_rgb_bicubic(device const float* img, uint32_t size, float u, float v) {
    float x = clamp(u, 0.0f, float(size - 1));
    float y = clamp(v, 0.0f, float(size - 1));
    int ix = int(floor(x));
    int iy = int(floor(y));
    float fx = x - float(ix);
    float fy = y - float(iy);

    float3 acc = float3(0.0f);
    for (int j = -1; j <= 2; ++j) {
        float wy = cubic_weight(float(j) - fy);
        int sy = clamp(iy + j, 0, int(size - 1));
        for (int i = -1; i <= 2; ++i) {
            float w = wy * cubic_weight(float(i) - fx);
            int sx = clamp(ix + i, 0, int(size - 1));
            uint h = (uint(sy) * size + uint(sx)) * 3u;
            acc += w * float3(img[h], img[h+1], img[h+2]);
        }
    }
    return clamp(acc, 0.0f, 1.0f);
}

inline float3 load_u8_clamped(device const uchar* frame, uint32_t w, uint32_t h, int x, int y) {
    int cx = clamp(x, 0, int(w) - 1);
    int cy = clamp(y, 0, int(h) - 1);
    uint idx = (uint(cy) * w + uint(cx)) * 3u;
    return float3(frame[idx], frame[idx + 1u], frame[idx + 2u]) * (1.0f / 255.0f);
}

kernel void composite_inverse_warp(
    device const float* blended_crop [[buffer(0)]],
    device const float* mask_crop    [[buffer(1)]],
    device uchar*       frame_rgb    [[buffer(2)]],
    constant CompositeArgs& a        [[buffer(3)]],
    device const uchar* orig_frame   [[buffer(4)]],
    device const float* eye_protect  [[buffer(5)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    if (gid.x >= a.roi_w || gid.y >= a.roi_h) return;
    uint fx = a.roi_x + gid.x;
    uint fy = a.roi_y + gid.y;
    if (fx >= a.frame_w || fy >= a.frame_h) return;

    if (a.split_screen != 0u && fx < a.frame_w / 2u) return;

    float u = a.m0 * float(fx) + a.m1 * float(fy) + a.m2;
    float v = a.m3 * float(fx) + a.m4 * float(fy) + a.m5;

    float max_uv = float(a.crop_size - 1);
    if (u < 0.0f || u > max_uv || v < 0.0f || v > max_uv) return;

    float m = sample_f_bilinear(mask_crop, a.crop_size, 1u, 0u, u, v);
    if (a.use_preblended != 0u) {
        // For Laplacian pre-blended crop, fade strictly over the outer 12px crop edge
        // AND gate tightly on mask support so hair/ears/background stay bit-exact untouched!
        float edge = min(min(u, max_uv - u), min(v, max_uv - v));
        float border_a = smoothstep(2.0f, 14.0f, edge);
        float support_a = smoothstep(0.02f, 0.25f, m);
        m = border_a * support_a;
    }
    if (m <= 0.002f) return;

    float3 fake = sample_rgb_bicubic(blended_crop, a.crop_size, u, v);
    uint fidx = (fy * a.frame_w + fx) * 3u;
    float3 orig = float3(orig_frame[fidx], orig_frame[fidx+1], orig_frame[fidx+2]) * (1.0f / 255.0f);

    // Full-resolution native camera sensor-grain & chroma-speckle parity (breaks 256px paste-back tell!)
    if (a.pore_transfer > 0.001f) {
        int ix = int(fx);
        int iy = int(fy);
        float3 orig_blur = (
            load_u8_clamped(orig_frame, a.frame_w, a.frame_h, ix-1, iy-1) +
            2.0f * load_u8_clamped(orig_frame, a.frame_w, a.frame_h, ix, iy-1) +
            load_u8_clamped(orig_frame, a.frame_w, a.frame_h, ix+1, iy-1) +
            2.0f * load_u8_clamped(orig_frame, a.frame_w, a.frame_h, ix-1, iy) +
            4.0f * orig +
            2.0f * load_u8_clamped(orig_frame, a.frame_w, a.frame_h, ix+1, iy) +
            load_u8_clamped(orig_frame, a.frame_w, a.frame_h, ix-1, iy+1) +
            2.0f * load_u8_clamped(orig_frame, a.frame_w, a.frame_h, ix, iy+1) +
            load_u8_clamped(orig_frame, a.frame_w, a.frame_h, ix+1, iy+1)
        ) * (1.0f / 16.0f);
        float3 hf = orig - orig_blur;
        float hf_l = dot(hf, float3(0.299f, 0.587f, 0.114f));
        float3 hf_c = hf - float3(hf_l);
        float eye_w = clamp(sample_f_bilinear(eye_protect, a.crop_size, 1u, 0u, u, v), 0.0f, 1.0f);
        float fake_luma = dot(fake, float3(0.299f, 0.587f, 0.114f));
        float bright_fac = 1.0f + 0.35f * smoothstep(0.58f, 0.86f, fake_luma);
        float g_gain = clamp(a.pore_transfer * 1.15f, 0.0f, 0.24f) * bright_fac * (1.0f - eye_w);
        float3 grain = float3(clamp(hf_l * g_gain, -0.024f, 0.024f)) + clamp(hf_c * (g_gain * 0.28f), -0.012f, 0.012f);
        fake = clamp(fake + grain, 0.0f, 1.0f);
    }

    float3 out = clamp(mix(orig, fake, m), 0.0f, 1.0f) * 255.0f + 0.5f;

    frame_rgb[fidx + 0u] = uchar(out.x);
    frame_rgb[fidx + 1u] = uchar(out.y);
    frame_rgb[fidx + 2u] = uchar(out.z);
}

// ============================================================================
// 6. Stage-1 Craniofacial Face-Shape Warp (FlowFace-style Jaw/Cheek Reshaping)
// ============================================================================
struct CranioWarpArgs {
    uint32_t frame_w;
    uint32_t frame_h;
    uint32_t roi_x;
    uint32_t roi_y;
    uint32_t roi_w;
    uint32_t roi_h;
    uint32_t split_screen;
    float expand_x;   // outer cheek/temple/jaw horizontal expansion (e.g. +0.09 for Slavic jaw)
    float compact_y;  // gentle vertical face compactness (e.g. +0.035 for stockier proportions)
    float m0; float m1; float m2;       // forward M: frame -> 256px aligned space
    float m3; float m4; float m5;
    float im0; float im1; float im2;    // inverse M: 256px aligned space -> frame
    float im3; float im4; float im5;
};

kernel void cranio_shape_warp_roi(
    device const uchar* src_frame [[buffer(0)]],
    device uchar*       dst_frame [[buffer(1)]],
    constant CranioWarpArgs& a    [[buffer(2)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    if (gid.x >= a.roi_w || gid.y >= a.roi_h) return;
    uint fx = a.roi_x + gid.x;
    uint fy = a.roi_y + gid.y;
    if (fx >= a.frame_w || fy >= a.frame_h) return;

    uint fidx = (fy * a.frame_w + fx) * 3u;
    if (a.split_screen != 0u && fx < a.frame_w / 2u) {
        dst_frame[fidx + 0u] = src_frame[fidx + 0u];
        dst_frame[fidx + 1u] = src_frame[fidx + 1u];
        dst_frame[fidx + 2u] = src_frame[fidx + 2u];
        return;
    }

    float u = (a.m0 * float(fx) + a.m1 * float(fy) + a.m2) * (1.0f / 256.0f);
    float v = (a.m3 * float(fx) + a.m4 * float(fy) + a.m5) * (1.0f / 256.0f);

    float dx_c = u - 0.50f;
    float adx = abs(dx_c);

    // Smooth C2 envelope: active across temples, cheeks, lower jaw & upper neck;
    // decays to exact 0.0 before background walls/chair!
    float r_env = 1.0f - smoothstep(0.38f, 0.80f, adx);
    float v_broad = exp(-pow((v - 0.68f) / 0.32f, 2.0f)) * (1.0f - smoothstep(1.02f, 1.32f, v));
    // Keep inner eye/nose/mouth spacing calm while expanding outer cheek & jaw silhouette evenly
    float outer_ring = smoothstep(0.14f, 0.34f, adx);
    float sx = 1.0f + a.expand_x * v_broad * r_env * (0.20f + 0.80f * outer_ring);
    float u_src = 0.50f + dx_c / max(sx, 0.75f);

    // Gentle vertical proportion compactness (keeps eye-nose-mouth intact)
    float dy_c = v - 0.54f;
    float ady = abs(dy_c);
    float v_env = (1.0f - smoothstep(0.32f, 0.75f, adx)) * (1.0f - smoothstep(0.45f, 0.82f, ady));
    float sy = 1.0f - a.compact_y * v_env * smoothstep(0.16f, 0.38f, ady);
    float v_src = 0.54f + dy_c / max(sy, 0.80f);

    float su256 = u_src * 256.0f;
    float sv256 = v_src * 256.0f;
    float sx_f = a.im0 * su256 + a.im1 * sv256 + a.im2;
    float sy_f = a.im3 * su256 + a.im4 * sv256 + a.im5;

    float3 rgb = sample_rgb_bilinear(src_frame, a.frame_w, a.frame_h, sx_f, sy_f) * 255.0f + 0.5f;
    dst_frame[fidx + 0u] = uchar(clamp(rgb.x, 0.0f, 255.0f));
    dst_frame[fidx + 1u] = uchar(clamp(rgb.y, 0.0f, 255.0f));
    dst_frame[fidx + 2u] = uchar(clamp(rgb.z, 0.0f, 255.0f));
}

// ============================================================================
// 7. Upper-Neck & Ear Complexion Harmonization (Zero Face-to-Neck Color Seam)
// ============================================================================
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

kernel void neck_ear_tone_harmonize(
    device const float* neck_ear_mask [[buffer(0)]],
    device uchar*       frame_rgb     [[buffer(1)]],
    constant NeckToneArgs& a          [[buffer(2)]],
    uint2 gid                         [[thread_position_in_grid]]
) {
    if (gid.x >= a.roi_w || gid.y >= a.roi_h) return;
    uint fx = a.roi_x + gid.x;
    uint fy = a.roi_y + gid.y;
    if (fx >= a.frame_w || fy >= a.frame_h) return;
    if (a.split_screen != 0u && fx < a.frame_w / 2u) return;

    float u = a.m0 * float(fx) + a.m1 * float(fy) + a.m2;
    float v = a.m3 * float(fx) + a.m4 * float(fy) + a.m5;
    float max_uv = float(a.crop_size - 1);
    if (u < 0.0f || u > max_uv || v < 0.0f || v > max_uv) return;

    float edge = min(min(u, max_uv - u), min(v, max_uv - v));
    float border_a = smoothstep(2.0f, 18.0f, edge);
    float w = sample_f_bilinear(neck_ear_mask, a.crop_size, 1u, 0u, u, v) * border_a;
    if (w <= 0.01f) return;

    uint fidx = (fy * a.frame_w + fx) * 3u;
    float3 rgb = float3(frame_rgb[fidx], frame_rgb[fidx+1], frame_rgb[fidx+2]) * (1.0f / 255.0f);
    float3 lab = rgb_to_lab(rgb);
    // Harmonize ONLY chroma (a*, b*) — room luminance/shadows L* stay 100% untouched!
    lab.y += a.delta_a * w;
    lab.z += a.delta_b * w;
    float3 out = clamp(lab_to_rgb(lab), 0.0f, 1.0f) * 255.0f + 0.5f;
    frame_rgb[fidx + 0u] = uchar(out.x);
    frame_rgb[fidx + 1u] = uchar(out.y);
    frame_rgb[fidx + 2u] = uchar(out.z);
}

// ============================================================================
// 8. Full-Head LivePortrait Metal Kernels:
//    - 8a. GPU Similarity Crop (RGB24 -> 256x256 RGB24 for CoreML LPAppearance/LPMotion)
//    - 8b. GPU Micro-Clarity Sharpen + Seamless Feathered Inverse-Affine Paste-Back
//    - 8c. Native 5D Volumetric Trilinear grid_sample_3d (align_corners=false, zero-pad)
// ============================================================================
struct LpCropArgs {
    uint32_t frame_w;
    uint32_t frame_h;
    uint32_t dst_size;
    float inv_m0; float inv_m1; float inv_m2;
    float inv_m3; float inv_m4; float inv_m5;
};

kernel void lp_crop_affine_rgb(
    device const uchar* src_frame [[buffer(0)]],
    device uchar*       dst_rgb   [[buffer(1)]],
    constant LpCropArgs& a        [[buffer(2)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    if (gid.x >= a.dst_size || gid.y >= a.dst_size) return;
    float fx = float(gid.x);
    float fy = float(gid.y);
    float sx = a.inv_m0 * fx + a.inv_m1 * fy + a.inv_m2;
    float sy = a.inv_m3 * fx + a.inv_m4 * fy + a.inv_m5;
    float3 rgb = sample_rgb_bilinear(src_frame, a.frame_w, a.frame_h, sx, sy) * 255.0f + 0.5f;
    uint idx = (gid.y * a.dst_size + gid.x) * 3u;
    dst_rgb[idx + 0u] = uchar(clamp(rgb.x, 0.0f, 255.0f));
    dst_rgb[idx + 1u] = uchar(clamp(rgb.y, 0.0f, 255.0f));
    dst_rgb[idx + 2u] = uchar(clamp(rgb.z, 0.0f, 255.0f));
}

struct LpSharpenArgs {
    uint32_t size;
    float amount;
};

kernel void lp_unsharp_512(
    device const uchar* src_rgb [[buffer(0)]],
    device uchar*       dst_rgb [[buffer(1)]],
    constant LpSharpenArgs& a   [[buffer(2)]],
    uint2 gid                   [[thread_position_in_grid]]
) {
    if (gid.x >= a.size || gid.y >= a.size) return;
    uint idx = (gid.y * a.size + gid.x) * 3u;
    float3 c = float3(src_rgb[idx], src_rgb[idx+1u], src_rgb[idx+2u]) * (1.0f / 255.0f);
    if (a.amount <= 0.001f) {
        dst_rgb[idx + 0u] = src_rgb[idx + 0u];
        dst_rgb[idx + 1u] = src_rgb[idx + 1u];
        dst_rgb[idx + 2u] = src_rgb[idx + 2u];
        return;
    }
    int x = int(gid.x), y = int(gid.y), s = int(a.size);
    int xm = max(0, x - 1), xp = min(s - 1, x + 1);
    int ym = max(0, y - 1), yp = min(s - 1, y + 1);
    auto fetch = [&](int px, int py) {
        uint k = (uint(py) * a.size + uint(px)) * 3u;
        return float3(src_rgb[k], src_rgb[k+1u], src_rgb[k+2u]) * (1.0f / 255.0f);
    };
    float3 blur = (
        fetch(xm, ym) + 2.0f * fetch(x, ym) + fetch(xp, ym) +
        2.0f * fetch(xm, y) + 4.0f * c + 2.0f * fetch(xp, y) +
        fetch(xm, yp) + 2.0f * fetch(x, yp) + fetch(xp, yp)
    ) * (1.0f / 16.0f);
    float3 hf = c - blur;
    // Edge-gated soft clamp avoids halo overshoot around high-contrast hairlines
    float mag = length(hf);
    float gain = a.amount * (1.0f / (1.0f + mag * 4.0f));
    float3 out = clamp(c + hf * gain, 0.0f, 1.0f) * 255.0f + 0.5f;
    dst_rgb[idx + 0u] = uchar(out.x);
    dst_rgb[idx + 1u] = uchar(out.y);
    dst_rgb[idx + 2u] = uchar(out.z);
}

struct LpPasteBackArgs {
    uint32_t frame_w;
    uint32_t frame_h;
    uint32_t crop_size;
    float m0; float m1; float m2; // forward M_o2c: maps original frame(x,y) -> 512 crop(u,v)
    float m3; float m4; float m5;
};

kernel void lp_pasteback_composite(
    device const uchar* crop_rgb   [[buffer(0)]],
    device const uchar* base_frame [[buffer(1)]],
    device uchar*       out_frame  [[buffer(2)]],
    constant LpPasteBackArgs& a    [[buffer(3)]],
    uint2 gid                      [[thread_position_in_grid]]
) {
    if (gid.x >= a.frame_w || gid.y >= a.frame_h) return;
    uint fidx = (gid.y * a.frame_w + gid.x) * 3u;
    float3 base = float3(base_frame[fidx], base_frame[fidx+1u], base_frame[fidx+2u]) * (1.0f / 255.0f);

    float u = a.m0 * float(gid.x) + a.m1 * float(gid.y) + a.m2;
    float v = a.m3 * float(gid.x) + a.m4 * float(gid.y) + a.m5;
    float max_uv = float(a.crop_size - 1);
    if (u <= 0.0f || u >= max_uv || v <= 0.0f || v >= max_uv) {
        out_frame[fidx + 0u] = base_frame[fidx + 0u];
        out_frame[fidx + 1u] = base_frame[fidx + 1u];
        out_frame[fidx + 2u] = base_frame[fidx + 2u];
        return;
    }

    // Smooth feathered rectangular+elliptical mask matching LivePortrait mask_template.png
    float un = u / max_uv;
    float vn = v / max_uv;
    float edge_x = min(un, 1.0f - un);
    float edge_y = min(vn, 1.0f - vn);
    float feather = smoothstep(0.02f, 0.14f, edge_x) * smoothstep(0.02f, 0.14f, edge_y);
    float rx = (un - 0.5f) / 0.48f;
    float ry = (vn - 0.5f) / 0.48f;
    float r = sqrt(rx * rx + ry * ry);
    float radial = 1.0f - smoothstep(0.78f, 1.05f, r);
    float alpha = clamp(feather * radial, 0.0f, 1.0f);

    float3 reen = sample_rgb_bilinear(crop_rgb, a.crop_size, a.crop_size, u, v);
    float3 mix_c = clamp(base * (1.0f - alpha) + reen * alpha, 0.0f, 1.0f) * 255.0f + 0.5f;
    out_frame[fidx + 0u] = uchar(mix_c.x);
    out_frame[fidx + 1u] = uchar(mix_c.y);
    out_frame[fidx + 2u] = uchar(mix_c.z);
}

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

// Native Apple Metal 5D trilinear grid_sample (NCDHW input, NDoHoWo3 grid, align_corners=false, zero-pad).
kernel void lp_grid_sample_3d_trilinear(
    device const float* inp  [[buffer(0)]],
    device const float* grid [[buffer(1)]],
    device float*       out  [[buffer(2)]],
    constant GridSample3DArgs& a [[buffer(3)]],
    uint tid                 [[thread_position_in_grid]]
) {
    uint total = a.N * a.C * a.Do * a.Ho * a.Wo;
    if (tid >= total) return;

    uint wo = tid % a.Wo;
    uint rem = tid / a.Wo;
    uint ho = rem % a.Ho;
    rem /= a.Ho;
    uint do_ = rem % a.Do;
    rem /= a.Do;
    uint c = rem % a.C;
    uint n = rem / a.C;

    uint g_base = (((n * a.Do + do_) * a.Ho + ho) * a.Wo + wo) * 3u;
    float gx = grid[g_base + 0u];
    float gy = grid[g_base + 1u];
    float gz = grid[g_base + 2u];

    float x = ((gx + 1.0f) * float(a.W) - 1.0f) * 0.5f;
    float y = ((gy + 1.0f) * float(a.H) - 1.0f) * 0.5f;
    float z = ((gz + 1.0f) * float(a.D) - 1.0f) * 0.5f;

    int x0 = int(floor(x)), y0 = int(floor(y)), z0 = int(floor(z));
    int x1 = x0 + 1,        y1 = y0 + 1,        z1 = z0 + 1;
    float wx = x - float(x0);
    float wy = y - float(y0);
    float wz = z - float(z0);

    uint nc_off = (n * a.C + c) * a.D * a.H * a.W;
    uint hw = a.H * a.W;
    int iD = int(a.D), iH = int(a.H), iW = int(a.W);

    auto fetch = [&](int zi, int yi, int xi) -> float {
        if (zi < 0 || zi >= iD || yi < 0 || yi >= iH || xi < 0 || xi >= iW) return 0.0f;
        return inp[nc_off + uint(zi) * hw + uint(yi) * a.W + uint(xi)];
    };

    float c00 = fetch(z0, y0, x0) * (1.0f - wx) + fetch(z0, y0, x1) * wx;
    float c01 = fetch(z0, y1, x0) * (1.0f - wx) + fetch(z0, y1, x1) * wx;
    float c10 = fetch(z1, y0, x0) * (1.0f - wx) + fetch(z1, y0, x1) * wx;
    float c11 = fetch(z1, y1, x0) * (1.0f - wx) + fetch(z1, y1, x1) * wx;
    float c0  = c00 * (1.0f - wy) + c01 * wy;
    float c1  = c10 * (1.0f - wy) + c11 * wy;
    out[tid]  = c0 * (1.0f - wz) + c1 * wz;
}

struct LpHeadSwapArgs {
    uint32_t frame_w;
    uint32_t frame_h;
    uint32_t bg_w;
    uint32_t bg_h;
    uint32_t head_size;
    uint32_t mask_size;
    float m0; float m1; float m2; // M_t2s: maps live frame(x,y) -> 512 head(u,v)
    float m3; float m4; float m5;
    float chin_y_512;
    float noise_sigma;
};

static inline float catmull_rom_w(float x) {
    float ax = fabs(x);
    if (ax <= 1.0f) {
        return 1.5f * ax * ax * ax - 2.5f * ax * ax + 1.0f;
    } else if (ax < 2.0f) {
        return -0.5f * ax * ax * ax + 2.5f * ax * ax - 4.0f * ax + 2.0f;
    }
    return 0.0f;
}

static inline float3 sample_rgb_bicubic(
    device const uchar* img,
    uint32_t w,
    uint32_t h,
    float x,
    float y
) {
    int ix = int(floor(x));
    int iy = int(floor(y));
    float fx = x - float(ix);
    float fy = y - float(iy);
    float wx[4] = {
        catmull_rom_w(fx + 1.0f),
        catmull_rom_w(fx),
        catmull_rom_w(fx - 1.0f),
        catmull_rom_w(fx - 2.0f)
    };
    float wy[4] = {
        catmull_rom_w(fy + 1.0f),
        catmull_rom_w(fy),
        catmull_rom_w(fy - 1.0f),
        catmull_rom_w(fy - 2.0f)
    };
    int max_x = int(w) - 1;
    int max_y = int(h) - 1;
    float3 sum = float3(0.0f);
    for (int j = 0; j < 4; ++j) {
        int yy = clamp(iy + j - 1, 0, max_y);
        float wj = wy[j];
        int row = yy * int(w);
        float3 row_sum = float3(0.0f);
        for (int i = 0; i < 4; ++i) {
            int xx = clamp(ix + i - 1, 0, max_x);
            uint idx = uint((row + xx) * 3);
            float3 px = float3(img[idx], img[idx + 1u], img[idx + 2u]);
            row_sum += px * wx[i];
        }
        sum += row_sum * wj;
    }
    return clamp(sum * (1.0f / 255.0f), 0.0f, 1.0f);
}

static inline float hs_hash_noise(uint x, uint y, uint salt) {
    uint h = (x * 374761393u) ^ (y * 668265263u) ^ (salt * 2147483647u);
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    // Approximate zero-mean triangular/Gaussian-like noise in [-1, 1]
    float u1 = float(h & 0xFFFFu) * (1.0f / 65535.0f);
    float u2 = float((h >> 16u) & 0xFFFFu) * (1.0f / 65535.0f);
    return (u1 + u2 - 1.0f);
}

// Full-Resolution Live-Background Full-Head Swap Compositor:
//   1. Surgically erases target's peeking original hair/ears using either pixel-exact Clean Room Plate
//      (bg_w == frame_w) or wall-only 256x256 inpainted room background (never touching shirt/neck!).
//   2. Samples relit & RVM-despilled 512x512 swapped head via 4x4 Catmull-Rom Bicubic (zero bilinear blur!)
//      + opaque-interior-only micro-clarity restore + live-webcam sensor grain parity.
//   3. Protects the user's real shirt collar cleanly below chin line + subtle 3% under-chin AO.
kernel void lp_headswap_composite(
    device const uchar* live_rgb     [[buffer(0)]],
    device const uchar* bg_clean_rgb [[buffer(1)]],
    device const uchar* head_rgb     [[buffer(2)]],
    device const float* head_alpha   [[buffer(3)]],
    device const float* live_erase   [[buffer(4)]],
    device const float* live_collar  [[buffer(5)]],
    device uchar*       out_rgb      [[buffer(6)]],
    constant LpHeadSwapArgs& a       [[buffer(7)]],
    uint2 gid                        [[thread_position_in_grid]]
) {
    if (gid.x >= a.frame_w || gid.y >= a.frame_h) return;
    uint fidx = (gid.y * a.frame_w + gid.x) * 3u;
    float3 live_c = float3(live_rgb[fidx], live_rgb[fidx + 1u], live_rgb[fidx + 2u]) * (1.0f / 255.0f);

    float fx_n = (float(gid.x) + 0.5f) / float(a.frame_w);
    float fy_n = (float(gid.y) + 0.5f) / float(a.frame_h);
    float mx = fx_n * float(a.mask_size) - 0.5f;
    float my = fy_n * float(a.mask_size) - 0.5f;
    float collar_w = clamp(sample_f_bilinear(live_collar, a.mask_size, 1u, 0u, mx, my), 0.0f, 1.0f);
    // Never erase user's real shirt/straps!
    float erase_w  = clamp(sample_f_bilinear(live_erase,  a.mask_size, 1u, 0u, mx, my), 0.0f, 1.0f) * (1.0f - collar_w);

    // 1. Background erasure where user's original hair/ears extend beyond swapped head
    float3 bg_c = live_c;
    if (erase_w > 0.002f) {
        float3 clean_c;
        if (a.bg_w == a.frame_w && a.bg_h == a.frame_h) {
            clean_c = float3(bg_clean_rgb[fidx], bg_clean_rgb[fidx + 1u], bg_clean_rgb[fidx + 2u]) * (1.0f / 255.0f);
        } else {
            float bx = fx_n * float(a.bg_w) - 0.5f;
            float by = fy_n * float(a.bg_h) - 0.5f;
            clean_c = sample_rgb_bilinear(bg_clean_rgb, a.bg_w, a.bg_h, bx, by);
        }
        bg_c = mix(live_c, clean_c, erase_w);
    }

    // 2. Inverse-affine Catmull-Rom Bicubic sample of relit & RVM-matted 512x512 swapped head
    float u = a.m0 * float(gid.x) + a.m1 * float(gid.y) + a.m2;
    float v = a.m3 * float(gid.x) + a.m4 * float(gid.y) + a.m5;
    float max_uv = float(a.head_size - 1);
    float alpha = 0.0f;
    float3 head_c = bg_c;
    if (u > 1.0f && u < (max_uv - 1.0f) && v > 1.0f && v < (max_uv - 1.0f)) {
        float bx = smoothstep(1.0f, 6.0f, min(u, max_uv - u));
        float by = smoothstep(1.0f, 6.0f, min(v, max_uv - v));
        alpha = clamp(sample_f_bilinear(head_alpha, a.head_size, 1u, 0u, u, v), 0.0f, 1.0f) * bx * by;
        // 3. Protect user's real shirt collar below chin line (keeps tight collars crisp, never clips face!)
        float below_chin = smoothstep(a.chin_y_512 - 18.0f, a.chin_y_512 - 2.0f, v);
        float guarded_collar = collar_w * below_chin;
        alpha *= (1.0f - guarded_collar);
        if (alpha > 0.002f) {
            // Zero-ringing bilinear on semi-transparent hair wisps (`alpha < 0.85`), transitioning smoothly
            // into full 4x4 Catmull-Rom Bicubic inside opaque skin/eyes (`alpha >= 0.85`)!
            float3 head_bil = sample_rgb_bilinear(head_rgb, a.head_size, a.head_size, u, v);
            float bic_w = smoothstep(0.65f, 0.92f, alpha);
            if (bic_w > 0.01f) {
                float3 head_bic = sample_rgb_bicubic(head_rgb, a.head_size, a.head_size, u, v);
                head_c = mix(head_bil, head_bic, bic_w);
            } else {
                head_c = head_bil;
            }
            // Opaque-interior-only micro-clarity restore: strictly requires ALL 4 surrounding pixels
            // (`u±2, v±2`) to also be fully opaque (`alpha >= 0.92`) -> ZERO silhouette ringing on hair!
            float interior_w = smoothstep(0.95f, 0.995f, alpha);
            if (interior_w > 0.01f) {
                float a_nb = min(
                    min(sample_f_bilinear(head_alpha, a.head_size, 1u, 0u, u - 2.0f, v),
                        sample_f_bilinear(head_alpha, a.head_size, 1u, 0u, u + 2.0f, v)),
                    min(sample_f_bilinear(head_alpha, a.head_size, 1u, 0u, u, v - 2.0f),
                        sample_f_bilinear(head_alpha, a.head_size, 1u, 0u, u, v + 2.0f))
                );
                float safe_in = interior_w * smoothstep(0.90f, 0.98f, a_nb);
                if (safe_in > 0.01f) {
                    float3 blur_n = 0.25f * (
                        sample_rgb_bilinear(head_rgb, a.head_size, a.head_size, u - 1.15f, v) +
                        sample_rgb_bilinear(head_rgb, a.head_size, a.head_size, u + 1.15f, v) +
                        sample_rgb_bilinear(head_rgb, a.head_size, a.head_size, u, v - 1.15f) +
                        sample_rgb_bilinear(head_rgb, a.head_size, a.head_size, u, v + 1.15f)
                    );
                    float3 detail = clamp(head_c - blur_n, -0.04f, 0.04f);
                    // Gentle 0.06 resample-loss compensation (v5 decoder already renders native 2K pores — never double-sharpen!)
                    head_c = clamp(head_c + (0.06f * safe_in) * detail, 0.0f, 1.0f);
                }
            }
            // Match real live webcam camera sensor grain inside composited face/hair (eliminates waxy sticker look!)
            if (a.noise_sigma > 0.0005f) {
                float lum_n = hs_hash_noise(gid.x, gid.y, 17u) * a.noise_sigma;
                float chr_r = hs_hash_noise(gid.x, gid.y, 53u) * (a.noise_sigma * 0.28f);
                float chr_b = hs_hash_noise(gid.x, gid.y, 97u) * (a.noise_sigma * 0.28f);
                float grain_w = smoothstep(0.25f, 0.90f, alpha);
                head_c = clamp(head_c + grain_w * float3(lum_n + chr_r, lum_n, lum_n + chr_b), 0.0f, 1.0f);
            }
        }
        // Subtle natural under-chin ambient contact occlusion right onto the neck below the chin
        float under_chin_y = smoothstep(a.chin_y_512 + 2.0f, a.chin_y_512 + 18.0f, v)
                           * (1.0f - smoothstep(a.chin_y_512 + 22.0f, a.chin_y_512 + 52.0f, v));
        float under_chin_x = 1.0f - smoothstep(46.0f, 112.0f, abs(u - 256.0f));
        float ao = 1.0f - 0.030f * under_chin_y * under_chin_x * (1.0f - guarded_collar) * (1.0f - erase_w);
        bg_c *= ao;
    }

    float3 out_c = clamp(mix(bg_c, head_c, alpha), 0.0f, 1.0f) * 255.0f + 0.5f;
    out_rgb[fidx + 0u] = uchar(out_c.x);
    out_rgb[fidx + 1u] = uchar(out_c.y);
    out_rgb[fidx + 2u] = uchar(out_c.z);
}
