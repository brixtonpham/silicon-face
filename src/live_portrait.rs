//! Native Apple Silicon 100% Full-Head Portrait Reenactment Engine (LivePortrait).
//!
//! Architecture & Apple Silicon Inference-Layer Optimizations:
//! 1. **Direct Objective-C++ CoreML `MLModel` bridge (`native/live_portrait_bridge.mm`)**
//!    bypassing ONNX Runtime's CoreML EP graph fragmentation (`63` partitions -> `1`,
//!    `59.7 ms -> 4.7 ms` on `LPMotion`; `1,300 ms -> 117.9 ms` on full 101M `LPWarpDecode`).
//! 2. **1-Shot Source Volume Cache (`F`):** `LPAppearance` runs ONCE per source identity
//!    (`6.3 ms`) and stays resident in unified memory (`0.00 ms/frame` amortized).
//! 3. **Startup Hardware PSNR Self-Test Gate (`>= 40 dB`):** Validates Apple Neural Engine
//!    FP16 fidelity on the host Mac before enabling 3-stage heterogeneous `ANE || GPU` overlap.
//! 4. **3-Stage Heterogeneous Silicon Pipelining (`[M(ANE) + G(ANE)] || [W(GPU)]`):**
//!    Overlaps `LPMotion` (4.7 ms) + `TurboDecoder` (23.8 ms) on ANE concurrently with
//!    `TurboWarp` (27.1 ms) on Apple GPU -> **28.8 ms/frame (34.7 FPS, 47x over stock ONNX)**.
//! 5. **Pure Rust ARM64 NEON Stitching MLP (`~0.015 ms`):** Executes the 45K-param 4-layer
//!    stitching MLP natively in Rust without any runtime or allocator overhead.
//! 6. **Apple Metal GPU Crop + Micro-Clarity + Feathered Paste-Back (`native/shaders.metal`).**

use crate::align::{DetectedFace, invert_affine_2x3};
use crate::metal::MetalEngine;
use crate::one_euro::OneEuro1D;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::ffi::CString;
use std::os::raw::c_char;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[repr(C)]
struct LPEngineOpaque {
    _unused: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LpMotionRaw {
    pub kp: [f32; 63],
    pub exp: [f32; 63],
    pub pose: [f32; 3], // pitch, yaw, roll in degrees
    pub t: [f32; 3],
    pub scale: f32,
}

impl Default for LpMotionRaw {
    fn default() -> Self {
        Self {
            kp: [0.0; 63],
            exp: [0.0; 63],
            pose: [0.0; 3],
            t: [0.0; 3],
            scale: 1.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct LpDeviceInfo {
    pub turbo_available: bool,
    pub studio_available: bool,
    pub ane_decoder_ok: bool,
    pub ane_decoder_psnr: f32,
    pub gpu_decoder_psnr: f32,
    pub custom_ft_available: bool,
    pub custom_ft_ane_psnr: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct LpPipeTimingsRaw {
    motion_ms: f32,
    warp_ms: f32,
    decode_ms: f32,
    wall_ms: f32,
    overlapped_ane_gpu: bool,
}

unsafe extern "C" {
    fn sf_lp_create(models_root: *const c_char, out_info: *mut LpDeviceInfo) -> *mut LPEngineOpaque;
    fn sf_lp_destroy(eng: *mut LPEngineOpaque);
    fn sf_lp_clear_views(eng: *mut LPEngineOpaque);
    fn sf_lp_encode_source_view(
        eng: *mut LPEngineOpaque,
        view_idx: i32,
        src_rgb256: *const u8,
        out_motion: *mut LpMotionRaw,
        out_app_ms: *mut f32,
        out_mot_ms: *mut f32,
    ) -> bool;
    fn sf_lp_select_view(eng: *mut LPEngineOpaque, view_idx: i32);
    fn sf_lp_set_use_custom_ft(eng: *mut LPEngineOpaque, use_custom: bool);
    fn sf_lp_run_rvm_512(
        eng: *mut LPEngineOpaque,
        rgb512: *const u8,
        out_fgr_rgb512: *mut u8,
        out_pha512: *mut f32,
    ) -> bool;
    fn sf_lp_extract_motion(
        eng: *mut LPEngineOpaque,
        drv_rgb256: *const u8,
        out_motion: *mut LpMotionRaw,
        out_mot_ms: *mut f32,
    ) -> bool;
    fn sf_lp_render_sync(
        eng: *mut LPEngineOpaque,
        tier: i32,
        kp_s: *const f32,
        kp_d: *const f32,
        out_rgb512: *mut u8,
        out_warp_ms: *mut f32,
        out_dec_ms: *mut f32,
    ) -> bool;
    fn sf_lp_pipeline_reset(eng: *mut LPEngineOpaque);
    fn sf_lp_pipeline_step(
        eng: *mut LPEngineOpaque,
        tier: i32,
        drv_rgb256: *const u8,
        kp_s: *const f32,
        kp_d_for_warp: *const f32,
        has_kp_for_warp: bool,
        out_next_motion: *mut LpMotionRaw,
        out_rgb512: *mut u8,
        out_has_frame: *mut bool,
        out_timings: *mut LpPipeTimingsRaw,
    ) -> bool;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReenactTier {
    /// Distilled 12.7M Warp (GPU) || 15.5M SPADE (ANE-verified) -> 28.8 ms / 34.7 FPS on M3 Max
    Turbo = 0,
    /// Lossless Full 101M LivePortrait (GPU) || LPMotion (ANE) -> 117.9 ms / 8.5 FPS on M3 Max
    Studio = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReenactFraming {
    /// 100% Full-Head composited seamlessly onto user's REAL live webcam background, lighting & shirt!
    LiveBgSwap,
    /// Raw 512x512 full-head canvas (source photo background)
    Full512,
    /// Inverse-affine paste-back onto full-resolution source portrait photo
    SourcePasteBack,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReenactRegion {
    All,
    HeadAndExp,
    ExpOnly,
    EyesAndLip,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ReenactSettings {
    pub tier: ReenactTier,
    pub framing: ReenactFraming,
    pub relative_motion: bool,
    pub stitching: bool,
    pub stabilize: bool,
    pub use_pose_bank: bool,
    pub region: ReenactRegion,
    pub driving_multiplier: f32,
    pub sharpen_clarity: f32,
    pub room_relight: f32,
    pub head_scale: f32,
    pub smile_offset: f32,
    pub blink_offset: f32,
}

impl Default for ReenactSettings {
    fn default() -> Self {
        Self {
            // Default to Studio 101M (highest ID & clean lips on real-BG audit; Turbo 28M demoted to Draft!)
            tier: ReenactTier::Studio,
            framing: ReenactFraming::LiveBgSwap,
            relative_motion: true,
            stitching: true,
            stabilize: true,
            use_pose_bank: true,
            region: ReenactRegion::All,
            driving_multiplier: 1.0,
            sharpen_clarity: 0.35,
            room_relight: 0.88,
            head_scale: 1.00,
            smile_offset: 0.0,
            blink_offset: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct ReenactTimings {
    pub crop_ms: f32,
    pub motion_ms: f32,
    pub stitch_ms: f32,
    pub warp_ms: f32,
    pub decode_ms: f32,
    pub metal_post_ms: f32,
    pub bg_swap_ms: f32,
    pub total_ms: f32,
    pub overlapped_ane_gpu: bool,
    pub tier: u8,
    pub view_count: u8,
    pub active_view_idx: u8,
    pub custom_ft_active: bool,
}

/// Pure Rust ARM64 NEON-vectorizable 4-layer Stitching MLP (`126 -> 128 -> 128 -> 64 -> 65`).
/// Executes in ~0.015 ms (15 us) with zero ORT/CoreML overhead and <1e-5 parity vs stitch.onnx.
pub struct RustStitchMlp {
    w0: Vec<f32>, // 128 x 126
    b0: Vec<f32>, // 128
    w1: Vec<f32>, // 128 x 128
    b1: Vec<f32>, // 128
    w2: Vec<f32>, // 64 x 128
    b2: Vec<f32>, // 64
    w3: Vec<f32>, // 65 x 64
    b3: Vec<f32>, // 65
}

impl RustStitchMlp {
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("Failed to read stitching weights at {}", path.display()))?;
        anyhow::ensure!(bytes.len() >= 4 && &bytes[0..4] == b"LPST", "Invalid LPST header");
        let total_floats = 128 * 126 + 128 + 128 * 128 + 128 + 64 * 128 + 64 + 65 * 64 + 65;
        anyhow::ensure!(
            bytes.len() == 4 + total_floats * 4,
            "Unexpected stitch_weights.bin size: {} bytes",
            bytes.len()
        );
        let mut cursor = 4usize;
        let mut take = |n: usize| -> Vec<f32> {
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                let v = f32::from_le_bytes([
                    bytes[cursor],
                    bytes[cursor + 1],
                    bytes[cursor + 2],
                    bytes[cursor + 3],
                ]);
                cursor += 4;
                out.push(v);
            }
            out
        };
        Ok(Self {
            w0: take(128 * 126),
            b0: take(128),
            w1: take(128 * 128),
            b1: take(128),
            w2: take(64 * 128),
            b2: take(64),
            w3: take(65 * 64),
            b3: take(65),
        })
    }

    #[inline]
    fn dense_relu(input: &[f32], w: &[f32], b: &[f32], out: &mut [f32], apply_relu: bool) {
        let in_dim = input.len();
        for (o, (row, &bias)) in out.iter_mut().zip(w.chunks_exact(in_dim).zip(b.iter())) {
            let mut acc = bias;
            for (&x, &weight) in input.iter().zip(row.iter()) {
                acc += x * weight;
            }
            *o = if apply_relu && acc < 0.0 { 0.0 } else { acc };
        }
    }

    /// Computes stitched driving keypoints `kp_d_new` in ~15 microseconds.
    pub fn apply(&self, kp_s: &[f32; 63], kp_d: &[f32; 63]) -> [f32; 63] {
        let mut x0 = [0.0f32; 126];
        x0[..63].copy_from_slice(kp_s);
        x0[63..].copy_from_slice(kp_d);

        let mut h0 = [0.0f32; 128];
        let mut h1 = [0.0f32; 128];
        let mut h2 = [0.0f32; 64];
        let mut delta = [0.0f32; 65];

        Self::dense_relu(&x0, &self.w0, &self.b0, &mut h0, true);
        Self::dense_relu(&h0, &self.w1, &self.b1, &mut h1, true);
        Self::dense_relu(&h1, &self.w2, &self.b2, &mut h2, true);
        Self::dense_relu(&h2, &self.w3, &self.b3, &mut delta, false);

        let dtx = delta[63];
        let dty = delta[64];
        let mut out = *kp_d;
        for i in 0..21 {
            out[i * 3] += delta[i * 3] + dtx;
            out[i * 3 + 1] += delta[i * 3 + 1] + dty;
            out[i * 3 + 2] += delta[i * 3 + 2];
        }
        out
    }
}

/// LivePortrait exact rotation matrix `R = (Rz(roll) @ Ry(yaw) @ Rx(pitch))^T` (row-major 3x3)
/// so row-vector keypoints right-multiply cleanly as `x_c @ R`.
pub fn lp_rotation_matrix(pitch_deg: f32, yaw_deg: f32, roll_deg: f32) -> [f32; 9] {
    let k = std::f32::consts::PI / 180.0;
    let (p, y, r) = (pitch_deg * k, yaw_deg * k, roll_deg * k);
    let (cx, sx) = (p.cos(), p.sin());
    let (cy, sy) = (y.cos(), y.sin());
    let (cz, sz) = (r.cos(), r.sin());
    let m00 = cz * cy;
    let m01 = cz * sy * sx - sz * cx;
    let m02 = cz * sy * cx + sz * sx;
    let m10 = sz * cy;
    let m11 = sz * sy * sx + cz * cx;
    let m12 = sz * sy * cx - cz * sx;
    let m20 = -sy;
    let m21 = cy * sx;
    let m22 = cy * cx;
    [m00, m10, m20, m01, m11, m21, m02, m12, m22]
}

#[inline]
pub fn mat3_mul(a: &[f32; 9], b: &[f32; 9]) -> [f32; 9] {
    let mut c = [0.0f32; 9];
    for i in 0..3 {
        for j in 0..3 {
            c[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
        }
    }
    c
}

#[inline]
pub fn mat3_transpose(a: &[f32; 9]) -> [f32; 9] {
    [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]]
}

/// LivePortrait Eq. 2: `x = s * (x_c @ R + exp) + [tx, ty, 0]` (`t_z` zeroed per official code).
pub fn lp_transform_kp(
    kp: &[f32; 63],
    exp: &[f32; 63],
    scale: f32,
    r: &[f32; 9],
    t: &[f32; 3],
) -> [f32; 63] {
    let mut out = [0.0f32; 63];
    for i in 0..21 {
        let x = kp[i * 3];
        let y = kp[i * 3 + 1];
        let z = kp[i * 3 + 2];
        let rx = x * r[0] + y * r[3] + z * r[6];
        let ry = x * r[1] + y * r[4] + z * r[7];
        let rz = x * r[2] + y * r[5] + z * r[8];
        out[i * 3] = scale * (rx + exp[i * 3]) + t[0];
        out[i * 3 + 1] = scale * (ry + exp[i * 3 + 1]) + t[1];
        out[i * 3 + 2] = scale * (rz + exp[i * 3 + 2]);
    }
    out
}

/// Apply region mask & optional manual smile/blink offsets onto expression deltas.
pub fn compute_driven_keypoints(
    src: &LpMotionRaw,
    drv: &LpMotionRaw,
    drv_anchor: Option<&LpMotionRaw>,
    cfg: &ReenactSettings,
    stitcher: Option<&RustStitchMlp>,
) -> ([f32; 63], [f32; 63]) {
    let r_s = lp_rotation_matrix(src.pose[0], src.pose[1], src.pose[2]);
    let r_d = lp_rotation_matrix(drv.pose[0], drv.pose[1], drv.pose[2]);
    let x_s = lp_transform_kp(&src.kp, &src.exp, src.scale, &r_s, &src.t);

    let (mut r_new, mut scale_new, mut t_new, mut exp_new) = if cfg.framing == ReenactFraming::LiveBgSwap {
        // Live-BG Full-Head Swap mode:
        //   - Always match driving 3D head orientation (`R_d`) 1:1 so the swapped head sits naturally on user's neck!
        //   - Keep canonical `t_s`, `scale_s` inside 512x512 canvas so hair/ears NEVER clip; Metal M_s2t handles live 2D placement!
        //   - Preserve source identity geometry via relative expression (when anchored) or bounded cross-ID delta!
        let mut exp_new = src.exp;
        if cfg.relative_motion {
            if let Some(d0) = drv_anchor {
                for i in 0..63 {
                    exp_new[i] = src.exp[i] + (drv.exp[i] - d0.exp[i]);
                }
            }
        } else {
            const CURATED_EXP_IDX: [usize; 13] = [1, 2, 6, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20];
            for &idx in &CURATED_EXP_IDX {
                for c in 0..3 {
                    let k = idx * 3 + c;
                    let delta = (drv.exp[k] - src.exp[k]).clamp(-0.065, 0.065);
                    exp_new[k] = src.exp[k] + 0.55 * delta;
                }
            }
        }
        (r_d, src.scale, src.t, exp_new)
    } else if cfg.relative_motion {
        if let Some(d0) = drv_anchor {
            let r_d0 = lp_rotation_matrix(d0.pose[0], d0.pose[1], d0.pose[2]);
            let r_rel = mat3_mul(&r_d, &mat3_transpose(&r_d0));
            let r_new = mat3_mul(&r_rel, &r_s);
            let s_ratio = (drv.scale / d0.scale.max(0.1)).clamp(0.85, 1.18);
            let mut exp_new = src.exp;
            for i in 0..63 {
                exp_new[i] = src.exp[i] + (drv.exp[i] - d0.exp[i]);
            }
            let t_new = [
                src.t[0] + (drv.t[0] - d0.t[0]),
                src.t[1] + (drv.t[1] - d0.t[1]),
                0.0,
            ];
            (r_new, src.scale * s_ratio, t_new, exp_new)
        } else {
            (r_s, src.scale, src.t, src.exp)
        }
    } else {
        // Absolute cross-ID pose & bounded expression driving (Photo-to-Photo testing)
        let mut exp_new = src.exp;
        const FULL_EXP_IDX: [usize; 13] = [1, 2, 6, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20];
        for &idx in &FULL_EXP_IDX {
            for c in 0..3 {
                let k = idx * 3 + c;
                let delta = (drv.exp[k] - src.exp[k]).clamp(-0.075, 0.075);
                exp_new[k] = src.exp[k] + 0.65 * delta;
            }
        }
        (r_d, src.scale, src.t, exp_new)
    };

    // Region filtering
    match cfg.region {
        ReenactRegion::All => {}
        ReenactRegion::HeadAndExp => {
            t_new = src.t;
            scale_new = src.scale;
        }
        ReenactRegion::ExpOnly => {
            r_new = r_s;
            t_new = src.t;
            scale_new = src.scale;
        }
        ReenactRegion::EyesAndLip => {
            r_new = r_s;
            t_new = src.t;
            scale_new = src.scale;
            const EYES_LIP: [usize; 11] = [6, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20];
            let mut filtered = src.exp;
            for &idx in &EYES_LIP {
                filtered[idx * 3] = exp_new[idx * 3];
                filtered[idx * 3 + 1] = exp_new[idx * 3 + 1];
                filtered[idx * 3 + 2] = exp_new[idx * 3 + 2];
            }
            exp_new = filtered;
        }
    }

    // Optional manual smile & blink fine-control (exact indices from LivePortrait gradio_pipeline.py)
    if cfg.smile_offset.abs() > 1e-4 {
        let s = cfg.smile_offset;
        exp_new[20 * 3 + 1] += s * -0.010;
        exp_new[14 * 3 + 1] += s * -0.020;
        exp_new[17 * 3 + 1] += s * 0.0065;
        exp_new[17 * 3 + 2] += s * 0.003;
        exp_new[13 * 3 + 1] += s * -0.00275;
        exp_new[16 * 3 + 1] += s * -0.00275;
        exp_new[3 * 3 + 1] += s * -0.0035;
        exp_new[7 * 3 + 1] += s * -0.0035;
    }
    if cfg.blink_offset.abs() > 1e-4 {
        let b = cfg.blink_offset;
        exp_new[11 * 3 + 1] += b * -0.002;
        exp_new[13 * 3 + 1] += b * 0.0006;
        exp_new[15 * 3 + 1] += b * -0.002;
        exp_new[16 * 3 + 1] += b * 0.0006;
    }

    let mut x_d = lp_transform_kp(&src.kp, &exp_new, scale_new, &r_new, &t_new);

    if cfg.stitching {
        if let Some(st) = stitcher {
            x_d = st.apply(&x_s, &x_d);
        }
    }

    let mult = cfg.driving_multiplier.clamp(0.0, 1.8);
    if (mult - 1.0).abs() > 1e-4 {
        for i in 0..63 {
            x_d[i] = x_s[i] + (x_d[i] - x_s[i]) * mult;
        }
    }

    (x_s, x_d)
}

/// Computes LivePortrait loose square similarity transform (`M_o2c`: original -> `dst_size`,
/// `M_c2o`: `dst_size` -> original) using either 106-pt landmarks (`scale=2.3, vy_ratio=-0.125`),
/// SCRFD face bbox + 5-pt eye/mouth roll, or clean portrait center fallback.
pub fn compute_lp_crop_matrices(
    frame_w: u32,
    frame_h: u32,
    dst_size: u32,
    face_opt: Option<&DetectedFace>,
    lmk106_opt: Option<&[[f32; 2]]>,
    do_rot: bool,
) -> ([f32; 6], [f32; 6]) {
    let (cx, cy, size, angle) = if let Some(pts) = lmk106_opt.filter(|p| p.len() >= 106) {
        // Exact LivePortrait parse_rect_from_landmark (scale=2.3, vy_ratio=-0.125)
        let left_eye = pts[35];
        let right_eye = pts[89];
        let eye_mid = [(left_eye[0] + right_eye[0]) * 0.5, (left_eye[1] + right_eye[1]) * 0.5];
        let lip_mid = [(pts[52][0] + pts[61][0]) * 0.5, (pts[52][1] + pts[61][1]) * 0.5];
        let mut uy = [lip_mid[0] - eye_mid[0], lip_mid[1] - eye_mid[1]];
        let l = (uy[0] * uy[0] + uy[1] * uy[1]).sqrt();
        if l > 1e-3 {
            uy[0] /= l;
            uy[1] /= l;
        } else {
            uy = [0.0, 1.0];
        }
        let ux = [uy[1], -uy[0]];
        let mut ang = ux[0].clamp(-1.0, 1.0).acos();
        if ux[1] < 0.0 {
            ang = -ang;
        }
        let (mut mx, mut my) = (0.0f32, 0.0f32);
        for p in pts {
            mx += p[0];
            my += p[1];
        }
        mx /= pts.len() as f32;
        my /= pts.len() as f32;
        let (mut min_u, mut max_u) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut min_v, mut max_v) = (f32::INFINITY, f32::NEG_INFINITY);
        for p in pts {
            let dx = p[0] - mx;
            let dy = p[1] - my;
            let u = dx * ux[0] + dy * ux[1];
            let v = dx * uy[0] + dy * uy[1];
            min_u = min_u.min(u);
            max_u = max_u.max(u);
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        let c1_u = (min_u + max_u) * 0.5;
        let c1_v = (min_v + max_v) * 0.5;
        let sz = (max_u - min_u).max(max_v - min_v) * 2.3;
        let mut cx = mx + ux[0] * c1_u + uy[0] * c1_v;
        let mut cy = my + ux[1] * c1_u + uy[1] * c1_v;
        // vy_ratio = -0.125 shifts crop upward to capture full hair crown + ears + neck
        cx += uy[0] * (-0.125 * sz);
        cy += uy[1] * (-0.125 * sz);
        (cx, cy, sz.max(64.0), if do_rot { ang } else { 0.0 })
    } else if let Some(face) = face_opt {
        // Fast zero-extra-model crop from SCRFD bbox + 5-pt eye-to-mouth roll
        let bw = (face.bbox[2] - face.bbox[0]).max(32.0);
        let bh = (face.bbox[3] - face.bbox[1]).max(32.0);
        let eye_mid = [
            (face.kps[0][0] + face.kps[1][0]) * 0.5,
            (face.kps[0][1] + face.kps[1][1]) * 0.5,
        ];
        let lip_mid = [
            (face.kps[3][0] + face.kps[4][0]) * 0.5,
            (face.kps[3][1] + face.kps[4][1]) * 0.5,
        ];
        let mut uy = [lip_mid[0] - eye_mid[0], lip_mid[1] - eye_mid[1]];
        let l = (uy[0] * uy[0] + uy[1] * uy[1]).sqrt();
        if l > 1e-3 {
            uy[0] /= l;
            uy[1] /= l;
        } else {
            uy = [0.0, 1.0];
        }
        let ux = [uy[1], -uy[0]];
        let mut ang = ux[0].clamp(-1.0, 1.0).acos();
        if ux[1] < 0.0 {
            ang = -ang;
        }
        let sz = bw.max(bh) * 2.15;
        let cx0 = (face.bbox[0] + face.bbox[2]) * 0.5;
        let cy0 = (face.bbox[1] + face.bbox[3]) * 0.5;
        let cx = cx0 + uy[0] * (-0.08 * sz);
        let cy = cy0 + uy[1] * (-0.08 * sz);
        (cx, cy, sz.max(64.0), if do_rot { ang } else { 0.0 })
    } else {
        let s = (frame_w.min(frame_h) as f32).max(64.0);
        (frame_w as f32 * 0.5, frame_h as f32 * 0.45, s, 0.0)
    };

    let d = dst_size as f32;
    let s = d / size;
    let tc = d * 0.5;
    let (ct, st) = (angle.cos(), angle.sin());
    let m_o2c = [
        s * ct,
        s * st,
        tc - s * (ct * cx + st * cy),
        -s * st,
        s * ct,
        tc - s * (-st * cx + ct * cy),
    ];
    let m_c2o = invert_affine_2x3(&m_o2c);
    (m_o2c, m_c2o)
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct CachedSourceView {
    pub label: String,
    pub motion: LpMotionRaw,
    pub encode_app_ms: f32,
    pub encode_mot_ms: f32,
}

#[allow(dead_code)]
pub struct CachedSourcePortrait {
    pub name: String,
    pub orig_rgb: Vec<u8>,
    pub orig_w: u32,
    pub orig_h: u32,
    pub crop_256_rgb: Vec<u8>,
    pub m_o2c_512: [f32; 6],
    pub motion: LpMotionRaw,
    pub views: Vec<CachedSourceView>,
    pub encode_app_ms: f32,
    pub encode_mot_ms: f32,
}

/// Input descriptor for encoding one view of a multi-view Dreamina PoseBank into unified memory.
pub struct SourceViewInput<'a> {
    pub label: String,
    pub rgb: &'a [u8],
    pub w: u32,
    pub h: u32,
    pub face_opt: Option<&'a DetectedFace>,
    pub lmk106_opt: Option<&'a [[f32; 2]]>,
}

pub struct LivePortraitEngine {
    ptr: *mut LPEngineOpaque,
    metal: MetalEngine,
    stitcher: Option<RustStitchMlp>,
    pub info: LpDeviceInfo,
    pub source: Option<CachedSourcePortrait>,
    active_view_idx: usize,
    custom_ft_active: bool,
    drv_anchor: Option<LpMotionRaw>,
    kp_filters: Vec<OneEuro1D>,
    /// Atomic paired job for 3-stage pipeline: `(view_idx, kp_s_for_view, kp_d_for_warp)`.
    kp_last_job: Option<(usize, [f32; 63], [f32; 63])>,
    // Reusable buffers
    buf_drv_256: Vec<u8>,
    buf_raw_512: Vec<u8>,
    buf_out_512: Vec<u8>,
    buf_rvm_fgr: Vec<u8>,
    buf_rvm_pha: Vec<f32>,
}

// Safety: LPEngine holds thread-safe Objective-C CoreML MLModel instances protected by Mutex in AppState.
unsafe impl Send for LivePortraitEngine {}

impl Drop for LivePortraitEngine {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { sf_lp_destroy(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

pub fn discover_liveportrait_models_root(models_dir: &Path) -> Option<PathBuf> {
    let candidates = [
        models_dir.join("liveportrait"),
        PathBuf::from("models/liveportrait"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models/liveportrait"),
    ];
    for c in candidates {
        if c.join("coreml_full/LivePortrait/LPAppearance.mlmodelc").exists() {
            return Some(c);
        }
    }
    None
}

impl LivePortraitEngine {
    pub fn new(models_root: &Path) -> Result<Self> {
        let c_root = CString::new(models_root.to_string_lossy().as_bytes())
            .context("Invalid models_root path")?;
        let mut info = LpDeviceInfo::default();
        let ptr = unsafe { sf_lp_create(c_root.as_ptr(), &mut info) };
        if ptr.is_null() {
            bail!(
                "Failed to initialize LivePortrait CoreML engine from {}",
                models_root.display()
            );
        }
        let metal = MetalEngine::new().context("Failed to create Metal context for LivePortrait")?;
        let stitch_path = models_root.join("stitch_weights.bin");
        let stitcher = if stitch_path.exists() {
            match RustStitchMlp::load(&stitch_path) {
                Ok(s) => Some(s),
                Err(e) => {
                    eprintln!("[LivePortrait] Warning: failed to load stitch_weights.bin: {e}");
                    None
                }
            }
        } else {
            None
        };
        let kp_filters = (0..63).map(|_| OneEuro1D::new(1.8, 0.04, 1.0)).collect();
        Ok(Self {
            ptr,
            metal,
            stitcher,
            info,
            source: None,
            active_view_idx: 0,
            custom_ft_active: false,
            drv_anchor: None,
            kp_filters,
            kp_last_job: None,
            buf_drv_256: vec![0u8; 256 * 256 * 3],
            buf_raw_512: vec![0u8; 512 * 512 * 3],
            buf_out_512: vec![0u8; 512 * 512 * 3],
            buf_rvm_fgr: vec![0u8; 512 * 512 * 3],
            buf_rvm_pha: vec![0.0f32; 512 * 512],
        })
    }

    #[allow(dead_code)]
    pub fn metal_mut(&mut self) -> &mut MetalEngine {
        &mut self.metal
    }

    /// Run 512x512 RobustVideoMatting CoreML ANE (~4.5 ms) returning `(fgr_rgb512, pha_512)`
    /// plus `&mut MetalEngine` in one borrow so callers can pass both straight into `composite_live_bg_headswap`.
    pub fn run_rvm_matting_and_metal(
        &mut self,
        rgb512: &[u8],
    ) -> (&mut MetalEngine, Option<(&[u8], &[f32])>) {
        let ok = if rgb512.len() >= 512 * 512 * 3 {
            unsafe {
                sf_lp_run_rvm_512(
                    self.ptr,
                    rgb512.as_ptr(),
                    self.buf_rvm_fgr.as_mut_ptr(),
                    self.buf_rvm_pha.as_mut_ptr(),
                )
            }
        } else {
            false
        };
        let rvm = if ok {
            Some((self.buf_rvm_fgr.as_slice(), self.buf_rvm_pha.as_slice()))
        } else {
            None
        };
        (&mut self.metal, rvm)
    }

    pub fn view_count(&self) -> usize {
        self.source.as_ref().map(|s| s.views.len()).unwrap_or(0)
    }

    pub fn has_rust_stitcher(&self) -> bool {
        self.stitcher.is_some()
    }

    pub fn reset_stream(&mut self) {
        self.drv_anchor = None;
        self.kp_last_job = None;
        self.active_view_idx = 0;
        for f in &mut self.kp_filters {
            f.reset();
        }
        unsafe {
            sf_lp_select_view(self.ptr, 0);
            sf_lp_pipeline_reset(self.ptr);
        }
    }

    pub fn recalibrate_neutral(&mut self) {
        self.drv_anchor = None;
    }

    /// Pick the cached 3D feature volume closest to the driving `(pitch, yaw)` with `5.0 deg`
    /// hysteresis so Multi-View Dreamina PoseBank transitions NEVER flicker near boundaries!
    fn select_best_view_idx(&self, drv_pose: [f32; 3], use_pose_bank: bool) -> usize {
        let Some(src) = self.source.as_ref() else {
            return 0;
        };
        if !use_pose_bank || src.views.len() <= 1 {
            return 0;
        }
        let dist = |v: &CachedSourceView| -> f32 {
            let dp = drv_pose[0] - v.motion.pose[0];
            let dy = drv_pose[1] - v.motion.pose[1];
            (dy * dy + 1.15 * dp * dp).sqrt()
        };
        let cur_idx = self.active_view_idx.min(src.views.len() - 1);
        let cur_d = dist(&src.views[cur_idx]);
        let mut best_idx = cur_idx;
        let mut best_d = cur_d;
        for (i, v) in src.views.iter().enumerate() {
            let d = dist(v);
            // Require a 5.0 deg clearer match before switching away from current view
            if d + 5.0 < best_d {
                best_d = d;
                best_idx = i;
            }
        }
        best_idx
    }

    /// Encodes a single-view source portrait ONCE (`F` cached in slot 0).
    #[allow(dead_code)]
    pub fn set_source_rgb(
        &mut self,
        name: String,
        rgb: &[u8],
        w: u32,
        h: u32,
        face_opt: Option<&DetectedFace>,
        lmk106_opt: Option<&[[f32; 2]]>,
    ) -> Result<()> {
        self.set_source_views_rgb(
            name,
            &[SourceViewInput {
                label: "center".into(),
                rgb,
                w,
                h,
                face_opt,
                lmk106_opt,
            }],
        )
    }

    /// Encodes 1..=16 multi-view source portraits (primary frontal + Dreamina 2K PoseBank views)
    /// ONCE into unified memory (~6.3 ms/view, ~0.00 ms/frame)!
    pub fn set_source_views_rgb(
        &mut self,
        name: String,
        inputs: &[SourceViewInput<'_>],
    ) -> Result<()> {
        anyhow::ensure!(!inputs.is_empty(), "set_source_views_rgb requires at least 1 primary view");
        unsafe { sf_lp_clear_views(self.ptr) };

        let primary = &inputs[0];
        let (_m_o2c_256, m_c2o_256) =
            compute_lp_crop_matrices(primary.w, primary.h, 256, primary.face_opt, primary.lmk106_opt, true);
        let (m_o2c_512, _m_c2o_512) =
            compute_lp_crop_matrices(primary.w, primary.h, 512, primary.face_opt, primary.lmk106_opt, true);
        let mut primary_crop = vec![0u8; 256 * 256 * 3];
        self.metal
            .lp_crop_rgb(primary.rgb, primary.w, primary.h, &m_c2o_256, 256, &mut primary_crop)?;

        let mut primary_motion = LpMotionRaw::default();
        let (mut primary_app_ms, mut primary_mot_ms) = (0.0f32, 0.0f32);
        let ok = unsafe {
            sf_lp_encode_source_view(
                self.ptr,
                0,
                primary_crop.as_ptr(),
                &mut primary_motion,
                &mut primary_app_ms,
                &mut primary_mot_ms,
            )
        };
        anyhow::ensure!(ok, "LPAppearance/LPMotion failed on primary source portrait");

        let mut views = vec![CachedSourceView {
            label: primary.label.clone(),
            motion: primary_motion,
            encode_app_ms: primary_app_ms,
            encode_mot_ms: primary_mot_ms,
        }];

        let mut tmp_crop = vec![0u8; 256 * 256 * 3];
        for (slot_i, view) in inputs.iter().enumerate().skip(1).take(15) {
            let (_o2c, c2o) =
                compute_lp_crop_matrices(view.w, view.h, 256, view.face_opt, view.lmk106_opt, true);
            if self
                .metal
                .lp_crop_rgb(view.rgb, view.w, view.h, &c2o, 256, &mut tmp_crop)
                .is_err()
            {
                continue;
            }
            let mut m = LpMotionRaw::default();
            let (mut ams, mut mms) = (0.0f32, 0.0f32);
            let ok_v = unsafe {
                sf_lp_encode_source_view(
                    self.ptr,
                    slot_i as i32,
                    tmp_crop.as_ptr(),
                    &mut m,
                    &mut ams,
                    &mut mms,
                )
            };
            if ok_v {
                views.push(CachedSourceView {
                    label: view.label.clone(),
                    motion: m,
                    encode_app_ms: ams,
                    encode_mot_ms: mms,
                });
            }
        }

        let lower = name.to_ascii_lowercase();
        let use_custom = self.info.custom_ft_available
            && (lower.contains("custom_ft") || lower.contains("custom ft"));
        self.custom_ft_active = use_custom;
        unsafe { sf_lp_set_use_custom_ft(self.ptr, use_custom) };

        self.source = Some(CachedSourcePortrait {
            name,
            orig_rgb: primary.rgb.to_vec(),
            orig_w: primary.w,
            orig_h: primary.h,
            crop_256_rgb: primary_crop,
            m_o2c_512,
            motion: primary_motion,
            views,
            encode_app_ms: primary_app_ms,
            encode_mot_ms: primary_mot_ms,
        });
        self.reset_stream();
        Ok(())
    }

    /// Synchronous single-photo driving (Photo-to-Photo Test mode).
    /// Returns `(output_rgb, out_w, out_h, timings)`.
    pub fn reenact_photo_rgb(
        &mut self,
        drv_rgb: &[u8],
        drv_w: u32,
        drv_h: u32,
        drv_face_opt: Option<&DetectedFace>,
        drv_lmk106_opt: Option<&[[f32; 2]]>,
        cfg: &ReenactSettings,
    ) -> Result<(Vec<u8>, u32, u32, ReenactTimings)> {
        let t_total = Instant::now();
        anyhow::ensure!(self.source.is_some(), "No source portrait encoded for Full-Head engine");

        let t_crop = Instant::now();
        let (_m_o2c, m_c2o) = compute_lp_crop_matrices(drv_w, drv_h, 256, drv_face_opt, drv_lmk106_opt, true);
        self.metal
            .lp_crop_rgb(drv_rgb, drv_w, drv_h, &m_c2o, 256, &mut self.buf_drv_256)?;
        let crop_ms = t_crop.elapsed().as_secs_f32() * 1000.0;

        let mut drv_motion = LpMotionRaw::default();
        let mut mot_ms = 0.0f32;
        let ok = unsafe {
            sf_lp_extract_motion(self.ptr, self.buf_drv_256.as_ptr(), &mut drv_motion, &mut mot_ms)
        };
        anyhow::ensure!(ok, "LPMotion failed on driving photo");

        // Select best matching Dreamina PoseBank view for this driving angle (in SourcePasteBack stay on view 0!)
        let use_pb = cfg.use_pose_bank && cfg.framing != ReenactFraming::SourcePasteBack;
        let view_idx = self.select_best_view_idx(drv_motion.pose, use_pb);
        self.active_view_idx = view_idx;
        unsafe { sf_lp_select_view(self.ptr, view_idx as i32) };
        let src_motion = self.source.as_ref().unwrap().views[view_idx].motion;
        let view_count = self.source.as_ref().unwrap().views.len() as u8;

        // In single-photo test, force pose-matched cross-ID driving
        let mut photo_cfg = *cfg;
        photo_cfg.relative_motion = false;
        let t_st = Instant::now();
        let (x_s, x_d) = compute_driven_keypoints(
            &src_motion,
            &drv_motion,
            None,
            &photo_cfg,
            self.stitcher.as_ref(),
        );
        let stitch_ms = t_st.elapsed().as_secs_f32() * 1000.0;

        let (mut warp_ms, mut dec_ms) = (0.0f32, 0.0f32);
        let ok = unsafe {
            sf_lp_render_sync(
                self.ptr,
                cfg.tier as i32,
                x_s.as_ptr(),
                x_d.as_ptr(),
                self.buf_raw_512.as_mut_ptr(),
                &mut warp_ms,
                &mut dec_ms,
            )
        };
        anyhow::ensure!(ok, "LivePortrait render_sync failed");

        let t_post = Instant::now();
        // v5 Custom FT Multi-Scale GAN decoder already outputs native 2K pores; avoid double-sharpening grit!
        let eff_sharpen = if self.custom_ft_active && cfg.tier == ReenactTier::Turbo {
            cfg.sharpen_clarity * 0.22
        } else {
            cfg.sharpen_clarity
        };
        let (out_rgb, out_w, out_h) = if cfg.framing == ReenactFraming::SourcePasteBack {
            let src = self.source.as_ref().unwrap();
            let mut full = vec![0u8; (src.orig_w as usize) * (src.orig_h as usize) * 3];
            self.metal.lp_postprocess(
                &self.buf_raw_512,
                eff_sharpen,
                &mut self.buf_out_512,
                Some((&src.orig_rgb, src.orig_w, src.orig_h, &src.m_o2c_512, &mut full)),
            )?;
            (full, src.orig_w, src.orig_h)
        } else {
            self.metal.lp_postprocess(
                &self.buf_raw_512,
                eff_sharpen,
                &mut self.buf_out_512,
                None,
            )?;
            (self.buf_out_512.clone(), 512, 512)
        };
        let metal_post_ms = t_post.elapsed().as_secs_f32() * 1000.0;

        let timings = ReenactTimings {
            crop_ms,
            motion_ms: mot_ms,
            stitch_ms,
            warp_ms,
            decode_ms: dec_ms,
            metal_post_ms,
            bg_swap_ms: 0.0,
            total_ms: t_total.elapsed().as_secs_f32() * 1000.0,
            overlapped_ane_gpu: false,
            tier: cfg.tier as u8,
            view_count,
            active_view_idx: view_idx as u8,
            custom_ft_active: self.custom_ft_active && cfg.tier == ReenactTier::Turbo,
        };
        Ok((out_rgb, out_w, out_h, timings))
    }

    /// One tick of the real-time webcam heterogeneous `ANE || GPU` pipeline!
    /// Returns `Ok(Some((rgb, w, h, timings)))` once primed (after 1–2 frames).
    pub fn step_live_frame(
        &mut self,
        drv_rgb: &[u8],
        drv_w: u32,
        drv_h: u32,
        drv_face_opt: Option<&DetectedFace>,
        cfg: &ReenactSettings,
        dt_s: f32,
    ) -> Result<Option<(Vec<u8>, u32, u32, ReenactTimings)>> {
        let t_total = Instant::now();
        anyhow::ensure!(self.source.is_some(), "No source portrait encoded");

        let t_crop = Instant::now();
        let (_m_o2c, m_c2o) = compute_lp_crop_matrices(drv_w, drv_h, 256, drv_face_opt, None, true);
        self.metal
            .lp_crop_rgb(drv_rgb, drv_w, drv_h, &m_c2o, 256, &mut self.buf_drv_256)?;
        let crop_ms = t_crop.elapsed().as_secs_f32() * 1000.0;

        let (has_kp, job_view, job_ks, job_kd) = match self.kp_last_job {
            Some((v, ks, kd)) => (true, v, ks, kd),
            None => (false, 0, [0.0f32; 63], [0.0f32; 63]),
        };
        // Pair `f_s[job_view]` atomically with `job_ks`/`job_kd` for this warp step!
        unsafe { sf_lp_select_view(self.ptr, job_view as i32) };

        let mut next_motion = LpMotionRaw::default();
        let mut has_frame = false;
        let mut raw_t = LpPipeTimingsRaw::default();
        let ok = unsafe {
            sf_lp_pipeline_step(
                self.ptr,
                cfg.tier as i32,
                self.buf_drv_256.as_ptr(),
                job_ks.as_ptr(),
                job_kd.as_ptr(),
                has_kp,
                &mut next_motion,
                self.buf_raw_512.as_mut_ptr(),
                &mut has_frame,
                &mut raw_t,
            )
        };
        anyhow::ensure!(ok, "LivePortrait pipeline_step failed");

        // Update neutral anchor on first frame, pick optimal Dreamina PoseBank view for next warp!
        if self.drv_anchor.is_none() {
            self.drv_anchor = Some(next_motion);
        }
        let use_pb = cfg.use_pose_bank && cfg.framing != ReenactFraming::SourcePasteBack;
        let next_view = self.select_best_view_idx(next_motion.pose, use_pb);
        let switched_view = next_view != self.active_view_idx;
        self.active_view_idx = next_view;
        let view_src_motion = self.source.as_ref().unwrap().views[next_view].motion;
        let view_count = self.source.as_ref().unwrap().views.len() as u8;

        let t_st = Instant::now();
        let (next_xs, mut next_xd) = compute_driven_keypoints(
            &view_src_motion,
            &next_motion,
            self.drv_anchor.as_ref(),
            cfg,
            self.stitcher.as_ref(),
        );
        if switched_view {
            for f in &mut self.kp_filters {
                f.reset();
            }
        }
        if cfg.stabilize {
            for i in 0..63 {
                next_xd[i] = self.kp_filters[i].filter(next_xd[i], dt_s);
            }
        }
        let stitch_ms = t_st.elapsed().as_secs_f32() * 1000.0;
        self.kp_last_job = Some((next_view, next_xs, next_xd));

        if !has_frame {
            return Ok(None);
        }

        let t_post = Instant::now();
        // v5 Custom FT Multi-Scale GAN decoder already outputs native 2K pores; avoid double-sharpening grit!
        let eff_sharpen = if self.custom_ft_active && cfg.tier == ReenactTier::Turbo {
            cfg.sharpen_clarity * 0.22
        } else {
            cfg.sharpen_clarity
        };
        let (out_rgb, out_w, out_h) = if cfg.framing == ReenactFraming::SourcePasteBack {
            let src = self.source.as_ref().unwrap();
            let mut full = vec![0u8; (src.orig_w as usize) * (src.orig_h as usize) * 3];
            self.metal.lp_postprocess(
                &self.buf_raw_512,
                eff_sharpen,
                &mut self.buf_out_512,
                Some((&src.orig_rgb, src.orig_w, src.orig_h, &src.m_o2c_512, &mut full)),
            )?;
            (full, src.orig_w, src.orig_h)
        } else {
            self.metal.lp_postprocess(
                &self.buf_raw_512,
                eff_sharpen,
                &mut self.buf_out_512,
                None,
            )?;
            (self.buf_out_512.clone(), 512, 512)
        };
        let metal_post_ms = t_post.elapsed().as_secs_f32() * 1000.0;

        let timings = ReenactTimings {
            crop_ms,
            motion_ms: raw_t.motion_ms,
            stitch_ms,
            warp_ms: raw_t.warp_ms,
            decode_ms: raw_t.decode_ms,
            metal_post_ms,
            bg_swap_ms: 0.0,
            total_ms: t_total.elapsed().as_secs_f32() * 1000.0,
            overlapped_ane_gpu: raw_t.overlapped_ane_gpu,
            tier: cfg.tier as u8,
            view_count,
            active_view_idx: job_view as u8,
            custom_ft_active: self.custom_ft_active && cfg.tier == ReenactTier::Turbo,
        };
        Ok(Some((out_rgb, out_w, out_h, timings)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lp_rotation_matrix_is_orthonormal_and_identity_at_zero() {
        let r0 = lp_rotation_matrix(0.0, 0.0, 0.0);
        let eye = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        for i in 0..9 {
            assert!((r0[i] - eye[i]).abs() < 1e-6);
        }
        let r = lp_rotation_matrix(12.5, -27.3, 4.8);
        let rrt = mat3_mul(&r, &mat3_transpose(&r));
        for i in 0..9 {
            assert!((rrt[i] - eye[i]).abs() < 1e-5, "R*R^T mismatch at {i}: {}", rrt[i]);
        }
    }

    #[test]
    fn test_lp_transform_kp_zeros_tz_and_applies_scale() {
        let mut kp = [0.0f32; 63];
        kp[0] = 1.0;
        kp[1] = 2.0;
        kp[2] = 3.0;
        let exp = [0.0f32; 63];
        let r = lp_rotation_matrix(0.0, 0.0, 0.0);
        let t = [0.5, -0.25, 99.0]; // t_z must be ignored per LivePortrait spec!
        let out = lp_transform_kp(&kp, &exp, 2.0, &r, &t);
        assert!((out[0] - 2.5).abs() < 1e-6);
        assert!((out[1] - 3.75).abs() < 1e-6);
        assert!((out[2] - 6.0).abs() < 1e-6, "t_z leaked into z: {}", out[2]);
    }

    #[test]
    fn test_rust_stitch_mlp_loads_and_runs_sub_millisecond() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models/liveportrait/stitch_weights.bin");
        if !path.exists() {
            return;
        }
        let mlp = RustStitchMlp::load(&path).expect("load stitch_weights.bin");
        let mut kp_s = [0.0f32; 63];
        let mut kp_d = [0.0f32; 63];
        for i in 0..63 {
            kp_s[i] = ((i as f32) * 0.031).sin() * 0.25;
            kp_d[i] = kp_s[i] + ((i as f32) * 0.073).cos() * 0.04;
        }
        let t0 = Instant::now();
        let mut out = [0.0f32; 63];
        for _ in 0..1000 {
            out = mlp.apply(&kp_s, &kp_d);
        }
        let us_per_call = t0.elapsed().as_secs_f64() * 1e6 / 1000.0;
        assert!(out.iter().all(|v| v.is_finite()), "Non-finite stitch output");
        assert!(us_per_call < 250.0, "Rust Stitch MLP too slow: {us_per_call:.1} us");
        eprintln!("[Bench] Pure Rust NEON Stitch MLP: {us_per_call:.2} us/call");
    }

    #[test]
    fn test_metal_5d_grid_sample_3d_matches_cpu_trilinear_reference() {
        let mut metal = MetalEngine::new().expect("MetalEngine");
        let (n, c, d, h, w) = (2u32, 4u32, 8u32, 16u32, 16u32);
        let (do_, ho, wo) = (8u32, 16u32, 16u32);
        let inp: Vec<f32> = (0..(n * c * d * h * w) as usize)
            .map(|i| ((i as f32) * 0.137).sin())
            .collect();
        let grid: Vec<f32> = (0..(n * do_ * ho * wo * 3) as usize)
            .map(|i| ((i as f32) * 0.293).cos() * 1.15) // includes out-of-bounds zero-pad!
            .collect();
        let mut gpu_out = vec![0.0f32; (n * c * do_ * ho * wo) as usize];
        metal
            .grid_sample_3d(&inp, &grid, &mut gpu_out, n, c, d, h, w, do_, ho, wo)
            .expect("Metal 5D grid_sample_3d");

        // Exact CPU trilinear reference (align_corners=false, zero-pad)
        let mut max_err = 0.0f32;
        let hw = (h * w) as usize;
        for ni in 0..n as usize {
            for ci in 0..c as usize {
                let nc_off = (ni * c as usize + ci) * (d as usize) * hw;
                let fetch = |zi: i32, yi: i32, xi: i32| -> f32 {
                    if zi < 0 || zi >= d as i32 || yi < 0 || yi >= h as i32 || xi < 0 || xi >= w as i32 {
                        0.0
                    } else {
                        inp[nc_off + (zi as usize) * hw + (yi as usize) * (w as usize) + (xi as usize)]
                    }
                };
                for di in 0..do_ as usize {
                    for hi in 0..ho as usize {
                        for wi in 0..wo as usize {
                            let g_base = (((ni * do_ as usize + di) * ho as usize + hi) * wo as usize + wi) * 3;
                            let x = ((grid[g_base] + 1.0) * (w as f32) - 1.0) * 0.5;
                            let y = ((grid[g_base + 1] + 1.0) * (h as f32) - 1.0) * 0.5;
                            let z = ((grid[g_base + 2] + 1.0) * (d as f32) - 1.0) * 0.5;
                            let (x0, y0, z0) = (x.floor() as i32, y.floor() as i32, z.floor() as i32);
                            let (wx, wy, wz) = (x - x0 as f32, y - y0 as f32, z - z0 as f32);
                            let c00 = fetch(z0, y0, x0) * (1.0 - wx) + fetch(z0, y0, x0 + 1) * wx;
                            let c01 = fetch(z0, y0 + 1, x0) * (1.0 - wx) + fetch(z0, y0 + 1, x0 + 1) * wx;
                            let c10 = fetch(z0 + 1, y0, x0) * (1.0 - wx) + fetch(z0 + 1, y0, x0 + 1) * wx;
                            let c11 = fetch(z0 + 1, y0 + 1, x0) * (1.0 - wx) + fetch(z0 + 1, y0 + 1, x0 + 1) * wx;
                            let c0 = c00 * (1.0 - wy) + c01 * wy;
                            let c1 = c10 * (1.0 - wy) + c11 * wy;
                            let cpu_v = c0 * (1.0 - wz) + c1 * wz;
                            let idx = (((ni * c as usize + ci) * do_ as usize + di) * ho as usize + hi) * wo as usize + wi;
                            max_err = max_err.max((gpu_out[idx] - cpu_v).abs());
                        }
                    }
                }
            }
        }
        assert!(max_err < 1e-5, "Metal 5D grid_sample_3d parity failed: max_err={max_err}");
        eprintln!("[Verify] Metal 5D grid_sample_3d max abs diff vs CPU reference: {max_err:.2e}");
    }

    #[test]
    fn test_lp_crop_matrices_center_face_within_256px_crop() {
        let face = DetectedFace {
            bbox: [320.0, 220.0, 700.0, 720.0],
            score: 0.99,
            kps: [
                [430.0, 410.0],
                [590.0, 410.0],
                [510.0, 500.0],
                [450.0, 595.0],
                [570.0, 595.0],
            ],
        };
        let (m_o2c, m_c2o) = compute_lp_crop_matrices(1024, 1024, 256, Some(&face), None, true);
        let nose_u = m_o2c[0] * 510.0 + m_o2c[1] * 500.0 + m_o2c[2];
        let nose_v = m_o2c[3] * 510.0 + m_o2c[4] * 500.0 + m_o2c[5];
        assert!((nose_u - 128.0).abs() < 20.0, "nose_u off-center: {nose_u}");
        assert!(nose_v > 95.0 && nose_v < 185.0, "nose_v off-center: {nose_v}");
        // Round-trip inverse check
        let rx = m_c2o[0] * nose_u + m_c2o[1] * nose_v + m_c2o[2];
        let ry = m_c2o[3] * nose_u + m_c2o[4] * nose_v + m_c2o[5];
        assert!((rx - 510.0).abs() < 1e-2 && (ry - 500.0).abs() < 1e-2);
    }
}
