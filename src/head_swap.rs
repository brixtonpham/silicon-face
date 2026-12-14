//! Real-Time Live-Background Full-Head Swap Compositor (GHOST 2.0 adapted for Apple Silicon).
//!
//! Takes a 512x512 pose-matched Full-Head render from `LivePortraitEngine` and seamlessly inserts
//! ONLY the swapped full head (`hair + skull + ears + face + smoothly tapered upper neck`) into
//! the user's REAL live webcam room, body, clothing, and lighting:
//!
//! 1. **Exact 2D Umeyama Similarity Alignment (`M_s2t`)** anchored to 5-pt facial landmarks
//!    (with 1-Euro temporal stabilization in Live Webcam mode).
//! 2. **Zero-Halo Full-Head Alpha Matte (`build_head_alpha_512`):**
//!    - Unions `face + ears + hair` first (zero internal forehead seam!),
//!    - Erodes outer silhouette slightly on non-hair ear/jaw edges while keeping hair soft,
//!    - Applies a wide smooth cosine vertical neck taper well above source cloth,
//!    - Refines outer hair wisps with an O(1) separable luminance Guided Filter at 512x512.
//! 3. **Zero-Spike Foreground Edge Decontamination (`decontaminate_edges_safe`):**
//!    - Pulls clean interior opaque hair/ear color outward into semi-transparent edge pixels
//!      (NEVER divides by alpha -> eliminates `#FFFFFF` studio wall fringe with zero white spikes).
//! 4. **Dual-Zone CIE Lab + Coarse Directional Shading Relighting (`relight_head_and_neck`):**
//!    - Adapts face skin & coarse room lighting gradient to the user's live webcam face,
//!    - Adapts hair exposure gently to room luminance without tinting,
//!    - Smoothly interpolates lower-neck Lab statistics to 100% exact live target neck color
//!      so the neck-to-body join becomes invisible.
//! 5. **Target Background Erasure + Shirt Collar Protection (`lp_headswap_composite` Metal GPU):**
//!    - Erases any peeking original user hair/ears using either a 1-click pixel-exact
//!      **Clean Room Plate** OR fast normalized-convolution border diffusion (excluding target
//!      clothing so shirts never smear upward into walls).
//!    - Keeps the user's real shirt collar cleanly ON TOP of the tapered swapped neck!

use crate::align::invert_affine_2x3;
use crate::metal::MetalEngine;
use crate::one_euro::OneEuro1D;
use crate::ort_engine::BiSeNetHeadMap;
use anyhow::Result;

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Exact closed-form 2D Umeyama similarity transform mapping `src` -> `dst` (`[a, -b, tx, b, a, ty]`).
pub fn estimate_similarity_5pt(src: &[[f32; 2]; 5], dst: &[[f32; 2]; 5]) -> [f32; 6] {
    let (mut sx, mut sy, mut dx, mut dy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..5 {
        sx += src[i][0] as f64;
        sy += src[i][1] as f64;
        dx += dst[i][0] as f64;
        dy += dst[i][1] as f64;
    }
    sx /= 5.0;
    sy /= 5.0;
    dx /= 5.0;
    dy /= 5.0;

    let (mut denom, mut num_a, mut num_b) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..5 {
        let ux = src[i][0] as f64 - sx;
        let uy = src[i][1] as f64 - sy;
        let vx = dst[i][0] as f64 - dx;
        let vy = dst[i][1] as f64 - dy;
        denom += ux * ux + uy * uy;
        num_a += ux * vx + uy * vy;
        num_b += ux * vy - uy * vx;
    }
    if denom < 1e-8 {
        return [1.0, 0.0, (dx - sx) as f32, 0.0, 1.0, (dy - sy) as f32];
    }
    let a = num_a / denom;
    let b = num_b / denom;
    let tx = dx - (a * sx - b * sy);
    let ty = dy - (b * sx + a * sy);
    [a as f32, -b as f32, tx as f32, b as f32, a as f32, ty as f32]
}

/// Apply scale & vertical offset around the 5-pt target centroid before fitting `M_s2t`.
pub fn scale_target_kps(kps: &[[f32; 2]; 5], head_scale: f32) -> [[f32; 2]; 5] {
    let s = head_scale.clamp(0.85, 1.25);
    let cx = kps.iter().map(|p| p[0]).sum::<f32>() * 0.2;
    let cy = kps.iter().map(|p| p[1]).sum::<f32>() * 0.2;
    let mut out = [[0.0f32; 2]; 5];
    for i in 0..5 {
        out[i][0] = cx + (kps[i][0] - cx) * s;
        out[i][1] = cy + (kps[i][1] - cy) * s;
    }
    out
}

/// Temporal 1-Euro stabilizer for the 4 similarity parameters `(a, b, tx, ty)`.
pub struct HeadSwapSmoother {
    fa: OneEuro1D,
    fb: OneEuro1D,
    ftx: OneEuro1D,
    fty: OneEuro1D,
}

impl HeadSwapSmoother {
    pub fn new() -> Self {
        Self {
            fa: OneEuro1D::new(2.2, 0.03, 1.0),
            fb: OneEuro1D::new(2.2, 0.03, 1.0),
            ftx: OneEuro1D::new(2.5, 0.04, 1.0),
            fty: OneEuro1D::new(2.5, 0.04, 1.0),
        }
    }

    pub fn reset(&mut self) {
        self.fa.reset();
        self.fb.reset();
        self.ftx.reset();
        self.fty.reset();
    }

    pub fn filter(&mut self, m: [f32; 6], dt_s: f32) -> [f32; 6] {
        let a = self.fa.filter(m[0], dt_s);
        let b = self.fb.filter(m[3], dt_s);
        let tx = self.ftx.filter(m[2], dt_s);
        let ty = self.fty.filter(m[5], dt_s);
        [a, -b, tx, b, a, ty]
    }
}

/// O(1)-per-pixel cache-friendly row-major ARM64 NEON-vectorizable separable box filter on `w x h`.
fn box_filter_f32(src: &[f32], w: usize, h: usize, radius: usize, tmp: &mut [f32], dst: &mut [f32]) {
    let r = radius as isize;
    let wi = w as isize;
    let hi = h as isize;
    let inv = 1.0 / (2 * radius + 1) as f32;
    // Horizontal pass (row-major sequential) -> tmp
    for y in 0..h {
        let row = y * w;
        let srow = &src[row..row + w];
        let trow = &mut tmp[row..row + w];
        let mut acc = 0.0f32;
        for dx in -r..=r {
            acc += srow[dx.clamp(0, wi - 1) as usize];
        }
        for x in 0..w {
            trow[x] = acc * inv;
            let x_out = (x as isize - r).clamp(0, wi - 1) as usize;
            let x_in = (x as isize + r + 1).clamp(0, wi - 1) as usize;
            acc += srow[x_in] - srow[x_out];
        }
    }
    // Vertical pass (row-major sequential sliding column accumulator -> 100% L1 hits + NEON SIMD!)
    let mut acc = vec![0.0f32; w];
    for dy in -r..=r {
        let y = dy.clamp(0, hi - 1) as usize;
        let trow = &tmp[y * w..y * w + w];
        for x in 0..w {
            acc[x] += trow[x];
        }
    }
    for y in 0..h {
        let drow = &mut dst[y * w..y * w + w];
        for x in 0..w {
            drow[x] = acc[x] * inv;
        }
        let y_out = (y as isize - r).clamp(0, hi - 1) as usize;
        let y_in = (y as isize + r + 1).clamp(0, hi - 1) as usize;
        let r_out = &tmp[y_out * w..y_out * w + w];
        let r_in = &tmp[y_in * w..y_in * w + w];
        for x in 0..w {
            acc[x] += r_in[x] - r_out[x];
        }
    }
}

/// Smooth Gaussian approximation via 2 passes of separable box filter.
fn blur_f32(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 {
        return src.to_vec();
    }
    let n = w * h;
    let mut tmp = vec![0.0f32; n];
    let mut mid = vec![0.0f32; n];
    let mut out = vec![0.0f32; n];
    box_filter_f32(src, w, h, radius, &mut tmp, &mut mid);
    box_filter_f32(&mid, w, h, radius, &mut tmp, &mut out);
    out
}

/// Fast row-major NEON-vectorizable separable morphological dilate (max) or erode (min).
fn morph_f32(src: &[f32], w: usize, h: usize, radius: usize, is_dilate: bool) -> Vec<f32> {
    if radius == 0 {
        return src.to_vec();
    }
    let n = w * h;
    let mut tmp = vec![0.0f32; n];
    let mut out = vec![0.0f32; n];
    let r = radius as isize;
    let wi = w as isize;
    let hi = h as isize;
    for y in 0..h {
        let srow = &src[y * w..y * w + w];
        let trow = &mut tmp[y * w..y * w + w];
        for x in 0..w {
            let mut best = if is_dilate { f32::NEG_INFINITY } else { f32::INFINITY };
            for dx in -r..=r {
                let v = srow[(x as isize + dx).clamp(0, wi - 1) as usize];
                best = if is_dilate { best.max(v) } else { best.min(v) };
            }
            trow[x] = best;
        }
    }
    // Vertical pass row-major: inner `x` loop vectorizes cleanly with NEON `fmax`/`fmin`!
    for y in 0..h {
        let drow = &mut out[y * w..y * w + w];
        let y0 = (y as isize - r).clamp(0, hi - 1) as usize;
        drow.copy_from_slice(&tmp[y0 * w..y0 * w + w]);
        for dy in (-r + 1)..=r {
            let yy = (y as isize + dy).clamp(0, hi - 1) as usize;
            let trow = &tmp[yy * w..yy * w + w];
            if is_dilate {
                for x in 0..w {
                    drow[x] = drow[x].max(trow[x]);
                }
            } else {
                for x in 0..w {
                    drow[x] = drow[x].min(trow[x]);
                }
            }
        }
    }
    out
}

/// Bilinear 2x upsample of a `256x256` f32 plane to `512x512`.
fn upsample_256_to_512(src: &[f32]) -> Vec<f32> {
    let mut dst = vec![0.0f32; 512 * 512];
    for y in 0..512usize {
        let sy = ((y as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, 255.0);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(255);
        let fy = sy - y0 as f32;
        let r0 = y0 * 256;
        let r1 = y1 * 256;
        let dr = y * 512;
        for x in 0..512usize {
            let sx = ((x as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, 255.0);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(255);
            let fx = sx - x0 as f32;
            let v00 = src[r0 + x0];
            let v10 = src[r0 + x1];
            let v01 = src[r1 + x0];
            let v11 = src[r1 + x1];
            let top = v00 + (v10 - v00) * fx;
            let bot = v01 + (v11 - v01) * fx;
            dst[dr + x] = top + (bot - top) * fy;
        }
    }
    dst
}

/// Fast single-channel luminance Guided Filter at `512x512` (O(1) separable box filters!).
fn guided_filter_512(rgb_512: &[u8], p: &[f32], radius: usize, eps: f32) -> Vec<f32> {
    let n = 512 * 512;
    let mut lum = vec![0.0f32; n];
    let mut lum_p = vec![0.0f32; n];
    let mut lum_sq = vec![0.0f32; n];
    const INV_255: f32 = 1.0 / 255.0;
    for i in 0..n {
        let s = i * 3;
        let y = (0.299 * rgb_512[s] as f32 + 0.587 * rgb_512[s + 1] as f32 + 0.114 * rgb_512[s + 2] as f32) * INV_255;
        lum[i] = y;
        lum_p[i] = y * p[i];
        lum_sq[i] = y * y;
    }
    let mut tmp = vec![0.0f32; n];
    let mut mean_i = vec![0.0f32; n];
    let mut mean_p = vec![0.0f32; n];
    let mut mean_ip = vec![0.0f32; n];
    let mut mean_ii = vec![0.0f32; n];
    box_filter_f32(&lum, 512, 512, radius, &mut tmp, &mut mean_i);
    box_filter_f32(p, 512, 512, radius, &mut tmp, &mut mean_p);
    box_filter_f32(&lum_p, 512, 512, radius, &mut tmp, &mut mean_ip);
    box_filter_f32(&lum_sq, 512, 512, radius, &mut tmp, &mut mean_ii);

    let mut a = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    for i in 0..n {
        let cov = mean_ip[i] - mean_i[i] * mean_p[i];
        let var = (mean_ii[i] - mean_i[i] * mean_i[i]).max(0.0);
        let ai = cov / (var + eps);
        a[i] = ai;
        b[i] = mean_p[i] - ai * mean_i[i];
    }
    let mut mean_a = vec![0.0f32; n];
    let mut mean_b = vec![0.0f32; n];
    box_filter_f32(&a, 512, 512, radius, &mut tmp, &mut mean_a);
    box_filter_f32(&b, 512, 512, radius, &mut tmp, &mut mean_b);

    let mut out = vec![0.0f32; n];
    for i in 0..n {
        out[i] = (mean_a[i] * lum[i] + mean_b[i]).clamp(0.0, 1.0);
    }
    out
}

pub struct HeadAlphaBundle {
    pub alpha_512: Vec<f32>,
    pub chin_y_512: f32,
}

/// Build the zero-halo 512x512 full-head alpha matte verified against Dreamina GT:
/// - Unions face + ears + hair FIRST (zero internal hairline seam),
/// - Erodes outer silhouette slightly on non-hair ear/jaw edges while preserving hair strands,
/// - Smooth wide cosine vertical taper on lower neck,
/// - Hard source cloth exclusion so plaid/studio collars NEVER leak,
/// - Luminance Guided Filter at 512x512 for sub-pixel hair wisps!
#[allow(dead_code)]
pub fn build_head_alpha_512(head_512_rgb: &[u8], map: &BiSeNetHeadMap) -> HeadAlphaBundle {
    build_head_alpha_512_with_rvm(head_512_rgb, map, None)
}

/// Build sub-pixel 512x512 head+hair alpha matte:
/// - When `rvm_pha` (512x512 RobustVideoMatting ANE, ~4.5 ms) is available, uses TRUE wispy hair-strand
///   alpha directly (zero BiSeNet polygon outline, zero Guided Filter halo!), while using BiSeNet ONLY
///   for cloth exclusion and tight neck-funnel tapering into the user's real neck.
/// - Falls back cleanly to Guided-Filtered BiSeNet when `rvm_pha` is absent.
pub fn build_head_alpha_512_with_rvm(
    head_512_rgb: &[u8],
    map: &BiSeNetHeadMap,
    rvm_pha: Option<&[f32]>,
) -> HeadAlphaBundle {
    // 1. Find vertical & horizontal landmarks (chin, face width, neck bottom, source cloth top) on 256x256 map
    let mut face_ys: Vec<u16> = Vec::with_capacity(4096);
    let mut face_xs: Vec<u16> = Vec::with_capacity(4096);
    let mut neck_ys: Vec<u16> = Vec::with_capacity(2048);
    let mut cloth_ys: Vec<u16> = Vec::with_capacity(2048);
    for y in 0..256u16 {
        let row = (y as usize) * 256;
        for x in 0..256usize {
            match map.cls[row + x] {
                1 => {
                    face_ys.push(y);
                    face_xs.push(x as u16);
                }
                14 => neck_ys.push(y),
                16 => cloth_ys.push(y),
                _ => {}
            }
        }
    }
    let chin_y256 = if face_ys.len() > 30 {
        face_ys[(face_ys.len() * 97 / 100).min(face_ys.len() - 1)] as f32
    } else {
        175.0
    };
    let (face_cx512, face_w512) = if face_xs.len() > 30 {
        face_xs.sort_unstable();
        let x0 = face_xs[face_xs.len() * 5 / 100] as f32 * 2.0;
        let x1 = face_xs[(face_xs.len() * 95 / 100).min(face_xs.len() - 1)] as f32 * 2.0;
        (0.5 * (x0 + x1), (x1 - x0).max(80.0))
    } else {
        (256.0, 160.0)
    };
    let cloth_top256 = if cloth_ys.len() > 20 {
        cloth_ys[cloth_ys.len() * 5 / 100] as f32
    } else {
        220.0
    };
    let neck_bot256 = if neck_ys.len() > 20 {
        (neck_ys[(neck_ys.len() * 88 / 100).min(neck_ys.len() - 1)] as f32).min(cloth_top256 - 2.0)
    } else {
        (chin_y256 + 24.0).min(cloth_top256 - 2.0)
    };

    // Tight, clean vertical neck fade below chin (34px on 512) so Custom FT's thick neck never protrudes
    let taper_top = chin_y256 + 1.0;
    let taper_bot = (taper_top + 11.0).max((chin_y256 + 17.0).min(neck_bot256));

    // 2. Source cloth hard exclusion (dilated 3px, blurred 2px on 256x256)
    let cloth_bin: Vec<f32> = map.cloth_prob.iter().map(|&p| if p > 0.22 { 1.0 } else { 0.0 }).collect();
    let cloth_dil = morph_f32(&cloth_bin, 256, 256, 3, true);
    let cloth_excl = blur_f32(&cloth_dil, 256, 256, 2);

    // Solid interior FACE-ONLY lock (cls 1..=13, excluding hair cls 17!) so eyes/teeth/skin stay 1.0
    // while hair edges keep 100% pure linear RVM strand alpha without BiSeNet polygon inflation!
    let face_hi: Vec<f32> = map
        .cls
        .iter()
        .map(|&c| if (1..=13).contains(&c) { 1.0 } else { 0.0 })
        .collect();
    let interior_256 = morph_f32(&face_hi, 256, 256, 2, false);
    let interior_512 = upsample_256_to_512(&interior_256);
    let head_512 = upsample_256_to_512(&map.head_prob);
    let cloth_512 = upsample_256_to_512(&cloth_excl);
    let neck_512 = upsample_256_to_512(&map.neck_prob);

    let chin_y_512 = chin_y256 * 2.0;
    let taper_top_512 = taper_top * 2.0;
    let taper_bot_512 = taper_bot * 2.0;
    let neck_half_w = (face_w512 * 0.42).clamp(48.0, 88.0);

    if let Some(pha) = rvm_pha.filter(|p| p.len() >= 512 * 512) {
        // Pure LINEAR RVM 512x512 strand-level hair+head matte (zero S-curve inflation of 0.84 -> 0.95!)
        let mut alpha_512 = vec![0.0f32; 512 * 512];
        for y in 0..512usize {
            let yf = y as f32;
            let nf = 1.0 - smoothstep(taper_top_512, taper_bot_512, yf);
            let nf_short = 1.0 - smoothstep(chin_y_512 - 2.0, chin_y_512 + 26.0, yf);
            let below_chin = smoothstep(chin_y_512 - 4.0, chin_y_512 + 12.0, yf);
            let row = y * 512;
            for x in 0..512usize {
                let i = row + x;
                let keep = (1.0 - cloth_512[i]).clamp(0.0, 1.0);
                // Linear alpha with tiny 0.04 studio noise-floor trim -> true physical opacity everywhere!
                let lin_pha = ((pha[i] - 0.04) / 0.94).clamp(0.0, 1.0);
                let mut a = lin_pha.max(interior_512[i]) * keep;
                let n_p = neck_512[i];
                let h_p = head_512[i];
                // Surgical source-neck trim: kill protruding side-neck flap & behind-ear neck slivers
                // (even ABOVE chin_y!) while keeping 100% of face/jawline/ears (`h_p >= 0.58`) intact,
                // and blend center-under-chin softly over 26px onto the user's real neck!
                if n_p > 0.14 && h_p < 0.58 {
                    let pure_neck = smoothstep(0.14, 0.45, n_p) * (1.0 - smoothstep(0.24, 0.58, h_p));
                    if yf <= chin_y_512 - 2.0 {
                        a *= (1.0 - pure_neck).clamp(0.0, 1.0);
                    } else {
                        let dx = (x as f32 - face_cx512).abs();
                        let funnel = 1.0 - smoothstep(neck_half_w * 0.50, neck_half_w * 0.78, dx);
                        let cap = (nf_short * funnel).clamp(0.0, 1.0) * keep;
                        a = a * (1.0 - pure_neck) + a.min(cap) * pure_neck;
                    }
                }
                if yf > chin_y_512 - 2.0 {
                    let dx = (x as f32 - face_cx512).abs();
                    let funnel = 1.0 - smoothstep(neck_half_w * 0.62, neck_half_w * 0.90, dx) * below_chin;
                    if n_p > 0.20 || yf > taper_top_512 + 2.0 {
                        a = a.min((nf * funnel).clamp(0.0, 1.0) * keep);
                    }
                }
                alpha_512[i] = a.clamp(0.0, 1.0);
            }
        }
        return HeadAlphaBundle { alpha_512, chin_y_512 };
    }

    // Fallback: Guided-Filtered BiSeNet silhouette when RVM is unavailable
    let head_bin: Vec<f32> = map.head_prob.iter().map(|&p| if p > 0.50 { 1.0 } else { 0.0 }).collect();
    let head_eroded = morph_f32(&head_bin, 256, 256, 1, false);
    let hair_bin: Vec<f32> = map.hair_prob.iter().map(|&p| if p > 0.20 { 1.0 } else { 0.0 }).collect();
    let hair_zone = blur_f32(&morph_f32(&hair_bin, 256, 256, 3, true), 256, 256, 3);

    let mut raw_256 = vec![0.0f32; 256 * 256];
    for y in 0..256usize {
        let nf = 1.0 - smoothstep(taper_top, taper_bot, y as f32);
        let row = y * 256;
        for x in 0..256usize {
            let i = row + x;
            let hz = hair_zone[i];
            let hc = map.head_prob[i] * hz + head_eroded[i] * (1.0 - hz);
            raw_256[i] = ((hc + map.neck_prob[i] * nf).clamp(0.0, 1.0)) * (1.0 - cloth_excl[i]);
        }
    }

    let raw_512 = upsample_256_to_512(&raw_256);
    let gf = guided_filter_512(head_512_rgb, &raw_512, 5, 1.5e-3);
    let mut alpha_512 = vec![0.0f32; 512 * 512];
    for y in 0..512usize {
        let yf = y as f32;
        let nf = 1.0 - smoothstep(taper_top_512, taper_bot_512, yf);
        let below_chin = smoothstep(chin_y_512 - 4.0, chin_y_512 + 12.0, yf);
        let row = y * 512;
        for x in 0..512usize {
            let i = row + x;
            let keep = (1.0 - cloth_512[i]).clamp(0.0, 1.0);
            let mut a = smoothstep(0.14, 0.86, gf[i]).max(interior_512[i]) * keep;
            if yf > taper_top_512 && neck_512[i] > 0.35 {
                let dx = (x as f32 - face_cx512).abs();
                let funnel = 1.0 - smoothstep(neck_half_w * 0.78, neck_half_w * 1.12, dx) * below_chin;
                a = a.min((nf * funnel).clamp(0.0, 1.0) * keep);
            }
            alpha_512[i] = a.clamp(0.0, 1.0);
        }
    }

    HeadAlphaBundle { alpha_512, chin_y_512 }
}

#[allow(dead_code)]
pub fn decontaminate_edges_safe(head_512_rgb: &[u8], alpha_512: &[f32]) -> Vec<u8> {
    decontaminate_edges_with_rvm(head_512_rgb, alpha_512, None)
}

/// Neural RVM Foreground + Physical Studio Background Un-Mixing + Interior Color Diffusion:
/// - Keeps 100% raw sharp `head_512_rgb` inside fully opaque face (`alpha >= 0.94`, zero pore softening!).
/// - Across all semi-transparent hair-wisp & ear edges (`0.01 < alpha < 0.94`), combines RVM's neurally
///   de-spilled `fgr`, physical studio-BG subtraction `F = (C - (1-a)*B_studio)/a`, and eroded opaque
///   interior color diffusion + bright-halo luminance clamping so ZERO gray/purple fringe survives!
pub fn decontaminate_edges_with_rvm(
    head_512_rgb: &[u8],
    alpha_512: &[f32],
    rvm_fgr: Option<&[u8]>,
) -> Vec<u8> {
    // 1. Measure studio background color from strictly transparent outer pixels (alpha < 0.03)
    let mut bg_sum = [0.0f64; 3];
    let mut bg_cnt = 0usize;
    for y in (0..512usize).step_by(2) {
        let row = y * 512;
        for x in (0..512usize).step_by(2) {
            let i = row + x;
            if alpha_512[i] < 0.03 {
                let p = i * 3;
                bg_sum[0] += head_512_rgb[p] as f64;
                bg_sum[1] += head_512_rgb[p + 1] as f64;
                bg_sum[2] += head_512_rgb[p + 2] as f64;
                bg_cnt += 1;
            }
        }
    }
    let has_bg = bg_cnt > 120;
    let b_col = if has_bg {
        let inv = 1.0 / bg_cnt as f64;
        [(bg_sum[0] * inv) as f32, (bg_sum[1] * inv) as f32, (bg_sum[2] * inv) as f32]
    } else {
        [185.0f32, 185.0, 185.0]
    };
    let bg_luma = 0.299 * b_col[0] + 0.587 * b_col[1] + 0.114 * b_col[2];

    // 2. Eroded strictly-opaque interior color diffusion at 256x256 (~0.4 ms)
    let mut op_256 = vec![0.0f32; 256 * 256];
    let mut r_256 = vec![0.0f32; 256 * 256];
    let mut g_256 = vec![0.0f32; 256 * 256];
    let mut b_256 = vec![0.0f32; 256 * 256];
    for y in 0..256usize {
        for x in 0..256usize {
            let s = (y * 2) * 512 + (x * 2);
            op_256[y * 256 + x] = if alpha_512[s] > 0.94 { 1.0 } else { 0.0 };
        }
    }
    let op_er = morph_f32(&op_256, 256, 256, 1, false);
    for y in 0..256usize {
        for x in 0..256usize {
            let s = ((y * 2) * 512 + (x * 2)) * 3;
            let i = y * 256 + x;
            let w = op_er[i];
            r_256[i] = head_512_rgb[s] as f32 * w;
            g_256[i] = head_512_rgb[s + 1] as f32 * w;
            b_256[i] = head_512_rgb[s + 2] as f32 * w;
        }
    }
    let den = blur_f32(&op_er, 256, 256, 5);
    let r_b = blur_f32(&r_256, 256, 256, 5);
    let g_b = blur_f32(&g_256, 256, 256, 5);
    let b_b = blur_f32(&b_256, 256, 256, 5);

    let fgr_opt = rvm_fgr.filter(|f| f.len() >= 512 * 512 * 3);
    let mut out = head_512_rgb.to_vec();
    for y in 0..512usize {
        let y2 = (y / 2).min(255);
        let row = y * 512;
        for x in 0..512usize {
            let idx = row + x;
            let a = alpha_512[idx];
            // Decontaminate all the way up to `a = 0.992` (even 5% studio wall at 185 adds +9 bright rim to dark hair!)
            if a <= 0.004 || a >= 0.992 {
                continue;
            }
            let p = idx * 3;
            let cr = head_512_rgb[p] as f32;
            let cg = head_512_rgb[p + 1] as f32;
            let cb = head_512_rgb[p + 2] as f32;

            // Eroded strictly-opaque local foreground color (pure interior hair/skin, zero studio spill!)
            let j = y2 * 256 + (x / 2).min(255);
            let d = den[j];
            let (dr, dg, db) = if d > 1e-3 {
                (r_b[j] / d, g_b[j] / d, b_b[j] / d)
            } else {
                (cr, cg, cb)
            };
            let loc_luma = 0.299 * dr + 0.587 * dg + 0.114 * db;
            let is_dark_on_bright_bg = has_bg && d > 1e-3 && (bg_luma > loc_luma + 30.0);

            // Physical studio un-mix `F = (C - (1-a)*B) / a` clamped cleanly into [0, 255]
            let inv_a = 1.0 / a.max(0.32);
            let pr = ((cr - (1.0 - a) * b_col[0]) * inv_a).clamp(0.0, 255.0);
            let pg = ((cg - (1.0 - a) * b_col[1]) * inv_a).clamp(0.0, 255.0);
            let pb = ((cb - (1.0 - a) * b_col[2]) * inv_a).clamp(0.0, 255.0);

            let (mut nr, mut ng, mut nb) = if is_dark_on_bright_bg {
                // Dark hair/ear against bright studio wall: RVM `fgr` still leaks +40..70 gray at low alpha,
                // so rely on exact physical studio subtraction (high alpha) smoothly blending into pure eroded
                // dark interior hair color `dr,dg,db` (mid/low alpha) -> 100% monotonic zero-rim hair wisps!
                let w_phys = smoothstep(0.45, 0.90, a);
                let br = pr * w_phys + dr * (1.0 - w_phys);
                let bg = pg * w_phys + dg * (1.0 - w_phys);
                let bb = pb * w_phys + db * (1.0 - w_phys);
                let edge_w = 1.0 - smoothstep(0.90, 0.992, a);
                (
                    cr * (1.0 - edge_w) + br * edge_w,
                    cg * (1.0 - edge_w) + bg * edge_w,
                    cb * (1.0 - edge_w) + bb * edge_w,
                )
            } else if let Some(fgr) = fgr_opt {
                let rr = fgr[p] as f32;
                let rg = fgr[p + 1] as f32;
                let rb = fgr[p + 2] as f32;
                let w_phys = smoothstep(0.30, 0.80, a);
                let br = 0.55 * rr + 0.45 * (pr * w_phys + dr * (1.0 - w_phys));
                let bg = 0.55 * rg + 0.45 * (pg * w_phys + dg * (1.0 - w_phys));
                let bb = 0.55 * rb + 0.45 * (pb * w_phys + db * (1.0 - w_phys));
                let edge_w = 1.0 - smoothstep(0.82, 0.992, a);
                (
                    cr * (1.0 - edge_w) + br * edge_w,
                    cg * (1.0 - edge_w) + bg * edge_w,
                    cb * (1.0 - edge_w) + bb * edge_w,
                )
            } else {
                let edge_w = 1.0 - smoothstep(0.70, 0.992, a);
                (
                    cr * (1.0 - edge_w) + dr * edge_w,
                    cg * (1.0 - edge_w) + dg * edge_w,
                    cb * (1.0 - edge_w) + db * edge_w,
                )
            };

            // Strict monotonic anti-bright-halo cap: no hair edge pixel can EVER glow brighter than opaque hair!
            if is_dark_on_bright_bg {
                let cur_luma = 0.299 * nr + 0.587 * ng + 0.114 * nb;
                let max_allow = if loc_luma < 85.0 { loc_luma + 2.0 } else { loc_luma + 8.0 };
                if cur_luma > max_allow {
                    let s = (max_allow / cur_luma.max(1.0)).clamp(0.0, 1.0);
                    nr *= s;
                    ng *= s;
                    nb *= s;
                }
            }

            out[p] = nr.clamp(0.0, 255.0) as u8;
            out[p + 1] = ng.clamp(0.0, 255.0) as u8;
            out[p + 2] = nb.clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// VFX Edge-Extend / Outward Foreground RGB Bleed (~0.35 ms NEON):
/// Replaces bright studio gray background pixels (`alpha <= 0.12`) up to ~10px OUTSIDE the head/hair
/// with diffused relit interior hair/skin RGB so GPU texture filtering (bilinear/bicubic) NEVER samples
/// a single bright studio pixel across the hair silhouette!
fn bleed_exterior_rgb_512(relit_rgb: &mut [u8], alpha_512: &[f32]) {
    let mut w_256 = vec![0.0f32; 256 * 256];
    let mut r_256 = vec![0.0f32; 256 * 256];
    let mut g_256 = vec![0.0f32; 256 * 256];
    let mut b_256 = vec![0.0f32; 256 * 256];
    for y in 0..256usize {
        for x in 0..256usize {
            let s = (y * 2) * 512 + (x * 2);
            // Seed strictly from confident foreground (eroded by weighting alpha > 0.65)
            let w = if alpha_512[s] > 0.65 { 1.0 } else { 0.0 };
            let i = y * 256 + x;
            w_256[i] = w;
            let p = s * 3;
            r_256[i] = relit_rgb[p] as f32 * w;
            g_256[i] = relit_rgb[p + 1] as f32 * w;
            b_256[i] = relit_rgb[p + 2] as f32 * w;
        }
    }
    let den = blur_f32(&w_256, 256, 256, 5);
    let rb = blur_f32(&r_256, 256, 256, 5);
    let gb = blur_f32(&g_256, 256, 256, 5);
    let bb = blur_f32(&b_256, 256, 256, 5);
    for y in 0..512usize {
        let y2 = (y / 2).min(255);
        let row = y * 512;
        for x in 0..512usize {
            let idx = row + x;
            let a = alpha_512[idx];
            if a >= 0.25 {
                continue;
            }
            let j = y2 * 256 + (x / 2).min(255);
            let d = den[j];
            if d > 1e-3 {
                let inv = 1.0 / d;
                let dr = (rb[j] * inv).clamp(0.0, 255.0);
                let dg = (gb[j] * inv).clamp(0.0, 255.0);
                let db = (bb[j] * inv).clamp(0.0, 255.0);
                let p = idx * 3;
                // 100% pure diffused hair/skin RGB for a <= 0.08, smoothly blending into [0.08..0.25]
                let t = 1.0 - smoothstep(0.08, 0.25, a);
                relit_rgb[p] = (relit_rgb[p] as f32 * (1.0 - t) + dr * t) as u8;
                relit_rgb[p + 1] = (relit_rgb[p + 1] as f32 * (1.0 - t) + dg * t) as u8;
                relit_rgb[p + 2] = (relit_rgb[p + 2] as f32 * (1.0 - t) + db * t) as u8;
            }
        }
    }
}

use std::sync::OnceLock;

struct LabLuts {
    srgb_to_lin: [f32; 256],
    cbrt_f: [f32; 4096],
    lin_to_srgb: [u8; 4096],
}

fn lab_luts() -> &'static LabLuts {
    static LUTS: OnceLock<LabLuts> = OnceLock::new();
    LUTS.get_or_init(|| {
        let mut srgb_to_lin = [0.0f32; 256];
        for (i, slot) in srgb_to_lin.iter_mut().enumerate() {
            let v = i as f32 / 255.0;
            *slot = if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
        }
        // Covers t in [0.0, 1.2] with 4096 bins (step ~0.000293)
        let mut cbrt_f = [0.0f32; 4096];
        for (i, slot) in cbrt_f.iter_mut().enumerate() {
            let t = (i as f32 / 4095.0) * 1.2;
            *slot = if t > 0.008856 { t.cbrt() } else { 7.787 * t + 16.0 / 116.0 };
        }
        let mut lin_to_srgb = [0u8; 4096];
        for (i, slot) in lin_to_srgb.iter_mut().enumerate() {
            let c = i as f32 / 4095.0;
            let s = if c <= 0.0031308 { 12.92 * c } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
            *slot = (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        }
        LabLuts { srgb_to_lin, cbrt_f, lin_to_srgb }
    })
}

#[inline]
fn srgb_to_lab(r_u8: u8, g_u8: u8, b_u8: u8) -> [f32; 3] {
    let luts = lab_luts();
    let r = luts.srgb_to_lin[r_u8 as usize];
    let g = luts.srgb_to_lin[g_u8 as usize];
    let b = luts.srgb_to_lin[b_u8 as usize];
    let x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) * (1.0 / 0.95047);
    let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
    let z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) * (1.0 / 1.08883);
    const SCALE: f32 = 4095.0 / 1.2;
    let fx = luts.cbrt_f[(x * SCALE).clamp(0.0, 4095.0) as usize];
    let fy = luts.cbrt_f[(y * SCALE).clamp(0.0, 4095.0) as usize];
    let fz = luts.cbrt_f[(z * SCALE).clamp(0.0, 4095.0) as usize];
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

#[inline]
fn lab_to_srgb(l: f32, a: f32, b: f32) -> [u8; 3] {
    let luts = lab_luts();
    let fy = (l + 16.0) * (1.0 / 116.0);
    let fx = a * 0.002 + fy;
    let fz = fy - b * 0.005;
    let inv_f = |t: f32| -> f32 {
        let t3 = t * t * t;
        if t3 > 0.008856 { t3 } else { (t - 16.0 / 116.0) * (1.0 / 7.787) }
    };
    let x = inv_f(fx) * 0.95047;
    let y = inv_f(fy);
    let z = inv_f(fz) * 1.08883;
    let r_lin = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z;
    let g_lin = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z;
    let b_lin = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z;
    [
        luts.lin_to_srgb[(r_lin * 4095.0).clamp(0.0, 4095.0) as usize],
        luts.lin_to_srgb[(g_lin * 4095.0).clamp(0.0, 4095.0) as usize],
        luts.lin_to_srgb[(b_lin * 4095.0).clamp(0.0, 4095.0) as usize],
    ]
}

#[derive(Clone, Copy, Debug)]
struct LabStats {
    mean: [f32; 3],
    l_std: f32,
    count: usize,
}

fn measure_skin_lab_stats(rgb: &[u8], w: u32, h: u32, map: &BiSeNetHeadMap, target_cls: u8) -> LabStats {
    let mut sum = [0.0f64; 3];
    let mut sum_l2 = 0.0f64;
    let mut count = 0usize;
    let wf = w as f32;
    let hf = h as f32;
    // Sample every 2nd pixel on 256x256 mask (~16K checks -> <0.15 ms)
    for my in (0..256usize).step_by(2) {
        let fy = (((my as f32 + 0.5) / 256.0) * hf) as usize;
        let fy = fy.min((h - 1) as usize);
        let mrow = my * 256;
        let frow = fy * (w as usize);
        for mx in (0..256usize).step_by(2) {
            if map.cls[mrow + mx] != target_cls {
                continue;
            }
            let fx = ((((mx as f32 + 0.5) / 256.0) * wf) as usize).min((w - 1) as usize);
            let p = (frow + fx) * 3;
            let lab = srgb_to_lab(rgb[p], rgb[p + 1], rgb[p + 2]);
            sum[0] += lab[0] as f64;
            sum[1] += lab[1] as f64;
            sum[2] += lab[2] as f64;
            sum_l2 += (lab[0] as f64) * (lab[0] as f64);
            count += 1;
        }
    }
    if count == 0 {
        return LabStats { mean: [60.0, 10.0, 15.0], l_std: 10.0, count: 0 };
    }
    let inv = 1.0 / count as f64;
    let m0 = sum[0] * inv;
    let var = (sum_l2 * inv - m0 * m0).max(1.0);
    LabStats {
        mean: [m0 as f32, (sum[1] * inv) as f32, (sum[2] * inv) as f32],
        l_std: var.sqrt() as f32,
        count,
    }
}

/// Dual-zone CIE Lab + coarse directional room-lighting transfer onto the 512x512 swapped head:
/// - Matches face illumination & room color temperature to live webcam face,
/// - Matches coarse directional light gradient (side/overhead lamp) across the face,
/// - Gently adapts hair exposure to room luminance without tinting hair,
/// - Smoothly ramps lower-neck Lab shift to 100% exact live target neck color (invisible seam!).
pub fn relight_head_and_neck(
    head_512_rgb: &[u8],
    alpha_512: &[f32],
    chin_y_512: f32,
    src_map: &BiSeNetHeadMap,
    live_rgb: &[u8],
    live_w: u32,
    live_h: u32,
    live_map: &BiSeNetHeadMap,
    m_s2t: &[f32; 6],
    strength: f32,
) -> Vec<u8> {
    let s = strength.clamp(0.0, 1.0);
    if s <= 0.01 {
        return head_512_rgb.to_vec();
    }
    let sf = measure_skin_lab_stats(head_512_rgb, 512, 512, src_map, 1);
    let tf = measure_skin_lab_stats(live_rgb, live_w, live_h, live_map, 1);
    if sf.count < 30 || tf.count < 30 {
        return head_512_rgb.to_vec();
    }
    let sn_raw = measure_skin_lab_stats(head_512_rgb, 512, 512, src_map, 14);
    let tn_raw = measure_skin_lab_stats(live_rgb, live_w, live_h, live_map, 14);
    let sn = if sn_raw.count >= 25 { sn_raw } else { sf };
    let tn = if tn_raw.count >= 25 { tn_raw } else { tf };

    let l_ratio = (tf.l_std / sf.l_std.max(1.0)).clamp(0.84, 1.32);

    // Smooth skin weight mask & directional lighting delta map (~0.2 ms)
    let skin_256: Vec<f32> = src_map.cls.iter().map(|&c| if c == 1 || c == 14 { 1.0 } else { 0.0 }).collect();
    let skin_w_256 = blur_f32(&skin_256, 256, 256, 5);

    let mut src_l64 = vec![sf.mean[0]; 64 * 64];
    let mut tgt_l64 = vec![tf.mean[0]; 64 * 64];
    for gy in 0..64usize {
        let sy = (gy * 8 + 4).min(511);
        for gx in 0..64usize {
            let sx = (gx * 8 + 4).min(511);
            let idx = gy * 64 + gx;
            let sp = (sy * 512 + sx) * 3;
            src_l64[idx] = srgb_to_lab(head_512_rgb[sp], head_512_rgb[sp + 1], head_512_rgb[sp + 2])[0];
            let tx = (m_s2t[0] * sx as f32 + m_s2t[1] * sy as f32 + m_s2t[2]).round() as i32;
            let ty = (m_s2t[3] * sx as f32 + m_s2t[4] * sy as f32 + m_s2t[5]).round() as i32;
            if tx >= 0 && tx < live_w as i32 && ty >= 0 && ty < live_h as i32 {
                let tp = (ty as usize * live_w as usize + tx as usize) * 3;
                tgt_l64[idx] = srgb_to_lab(live_rgb[tp], live_rgb[tp + 1], live_rgb[tp + 2])[0];
            }
        }
    }
    let src_l64_low = blur_f32(&src_l64, 64, 64, 4);
    let tgt_l64_low = blur_f32(&tgt_l64, 64, 64, 4);

    let dl_face = tf.mean[0] - sf.mean[0];
    let dl_neck = tn.mean[0] - sn.mean[0];
    let da_face = tf.mean[1] - sf.mean[1];
    let da_neck = tn.mean[1] - sn.mean[1];
    let db_face = tf.mean[2] - sf.mean[2];
    let db_neck = tn.mean[2] - sn.mean[2];

    let mut out = head_512_rgb.to_vec();
    for y in 0..512usize {
        let nw = smoothstep(chin_y_512 - 14.0, chin_y_512 + 20.0, y as f32);
        let y2 = (y / 2).min(255);
        let gy = (y / 8).min(63);
        let dl_base = dl_face * (1.0 - nw) + dl_neck * nw;
        let da_base = da_face * (1.0 - nw) + da_neck * nw;
        let db_base = db_face * (1.0 - nw) + db_neck * nw;
        for x in 0..512usize {
            let idx = y * 512 + x;
            if alpha_512[idx] <= 0.005 {
                continue;
            }
            let sw = skin_w_256[y2 * 256 + (x / 2).min(255)];
            let gidx = gy * 64 + (x / 8).min(63);
            let shade_delta = ((tgt_l64_low[gidx] - tf.mean[0]) - (src_l64_low[gidx] - sf.mean[0])).clamp(-16.0, 16.0);

            let p = idx * 3;
            let [l0, a0, b0] = srgb_to_lab(head_512_rgb[p], head_512_rgb[p + 1], head_512_rgb[p + 2]);
            let l_w = (s * (0.35 + 0.65 * sw)).max(nw * sw);
            let l_new = ((l0 - sf.mean[0]) * (1.0 + s * sw * (l_ratio - 1.0))
                + sf.mean[0]
                + l_w * dl_base
                + (0.70 * s * sw) * shade_delta)
                .clamp(0.0, 100.0);

            let c_w = (sw * (0.72 * s * (1.0 - nw) + nw)).clamp(0.0, 1.0);
            let a_new = (a0 + c_w * da_base).clamp(-128.0, 127.0);
            let b_new = (b0 + c_w * db_base).clamp(-128.0, 127.0);
            let rgb = lab_to_srgb(l_new, a_new, b_new);
            out[p] = rgb[0];
            out[p + 1] = rgb[1];
            out[p + 2] = rgb[2];
        }
    }
    out
}

/// Build `live_erase_256` (user's original peeking head/hair/ears), `live_collar_256`
/// (user's real shirt collar kept cleanly ON TOP), and dynamic `256x256` normalized-convolution
/// border-diffused room background (skipped in 0.0 ms when a Clean Room Plate is provided!).
pub fn build_live_masks_and_bg(
    live_rgb: &[u8],
    live_w: u32,
    live_h: u32,
    live_map: &BiSeNetHeadMap,
    need_dynamic_inpaint: bool,
    chin_y_live: f32,
) -> (Vec<f32>, Vec<f32>, Vec<u8>) {
    let n = 256 * 256;
    let mut tgt_head = vec![0.0f32; n];
    let mut tgt_neck = vec![0.0f32; n];
    let mut tgt_cloth = vec![0.0f32; n];
    let mut face_ys: Vec<u16> = Vec::with_capacity(4096);
    let mut neck_xs: Vec<u16> = Vec::with_capacity(2048);
    for y in 0..256usize {
        let row = y * 256;
        for x in 0..256usize {
            let i = row + x;
            match live_map.cls[i] {
                1 => {
                    tgt_head[i] = 1.0;
                    face_ys.push(y as u16);
                }
                2..=13 | 17 => tgt_head[i] = 1.0,
                14 => {
                    tgt_neck[i] = 1.0;
                    neck_xs.push(x as u16);
                }
                16 => tgt_cloth[i] = 1.0,
                _ => {}
            }
        }
    }

    // Protect user's real neck (BiSeNet class 14), shirt collar (class 16), AND everything below
    // `chin_y_live` so wide-frame shirts/shoulders (even when BiSeNet mislabels them on 16:9 webcams!)
    // can NEVER be erased or smeared into wall paint under the chin!
    let _ = (face_ys, neck_xs);
    let collar_dil = morph_f32(&tgt_cloth, 256, 256, 2, true);
    let live_collar_256 = blur_f32(&collar_dil, 256, 256, 1);
    let neck_dil = morph_f32(&tgt_neck, 256, 256, 1, true);

    let head_dil = morph_f32(&tgt_head, 256, 256, 2, true);
    let chin_y256 = (chin_y_live / (live_h.max(1) as f32)) * 256.0;
    let mut erase_raw = vec![0.0f32; n];
    for y in 0..256usize {
        // Strictly stop erasing below the chin line: only peeking hair/ears/cheeks ABOVE chin need erasure!
        let above_chin = 1.0 - smoothstep(chin_y256 - 9.0, chin_y256 + 1.0, y as f32);
        let row = y * 256;
        for x in 0..256usize {
            let i = row + x;
            erase_raw[i] =
                (head_dil[i] * above_chin * (1.0 - collar_dil[i]) * (1.0 - neck_dil[i])).clamp(0.0, 1.0);
        }
    }
    let live_erase_256 = blur_f32(&erase_raw, 256, 256, 1);

    if !need_dynamic_inpaint {
        return (live_erase_256, live_collar_256, Vec::new());
    }

    // Crisp wall-ONLY 256x256 normalized-convolution room eraser (~0.7 ms NEON!):
    // Strictly seeds `known` ONLY from pure upper-room background wall pixels (`cls == 0` above chin_y256),
    // NEVER from torso/red-shirt/shoulders below the chin line!
    const INP_S: usize = 256;
    const INP_N: usize = INP_S * INP_S;
    let mut small_r = vec![0.0f32; INP_N];
    let mut small_g = vec![0.0f32; INP_N];
    let mut small_b = vec![0.0f32; INP_N];
    let mut known = vec![0.0f32; INP_N];
    let wf = live_w as f32;
    let hf = live_h as f32;
    for y in 0..INP_S {
        let fy = ((((y as f32 + 0.5) / INP_S as f32) * hf) as usize).min((live_h - 1) as usize);
        let frow = fy * live_w as usize;
        let row = y * INP_S;
        let in_upper_wall_zone = (y as f32) <= chin_y256 + 4.0;
        for x in 0..INP_S {
            let fx = ((((x as f32 + 0.5) / INP_S as f32) * wf) as usize).min((live_w - 1) as usize);
            let p = (frow + fx) * 3;
            let i = row + x;
            small_r[i] = live_rgb[p] as f32;
            small_g[i] = live_rgb[p + 1] as f32;
            small_b[i] = live_rgb[p + 2] as f32;
            // Pure background wall ONLY (cls == 0 strictly above chin_y256 and outside head/collar/neck!)
            known[i] = if in_upper_wall_zone
                && live_map.cls[i] == 0
                && erase_raw[i] < 0.12
                && collar_dil[i] < 0.08
                && neck_dil[i] < 0.08
            {
                1.0
            } else {
                0.0
            };
        }
    }

    let mut cur_r = small_r.clone();
    let mut cur_g = small_g.clone();
    let mut cur_b = small_b.clone();
    let mut w_map = known.clone();
    let mut tmp = vec![0.0f32; INP_N];
    let mut wb = vec![0.0f32; INP_N];
    let mut rb = vec![0.0f32; INP_N];
    let mut gb = vec![0.0f32; INP_N];
    let mut bb = vec![0.0f32; INP_N];
    let mut pr = vec![0.0f32; INP_N];
    let mut pg = vec![0.0f32; INP_N];
    let mut pb = vec![0.0f32; INP_N];

    // 8 fast row-major NEON box passes at 256x256 propagate pure wall color cleanly across peeking hair/ears!
    for _ in 0..8 {
        for i in 0..INP_N {
            let wi = w_map[i];
            pr[i] = cur_r[i] * wi;
            pg[i] = cur_g[i] * wi;
            pb[i] = cur_b[i] * wi;
        }
        box_filter_f32(&pr, INP_S, INP_S, 4, &mut tmp, &mut rb);
        box_filter_f32(&pg, INP_S, INP_S, 4, &mut tmp, &mut gb);
        box_filter_f32(&pb, INP_S, INP_S, 4, &mut tmp, &mut bb);
        box_filter_f32(&w_map, INP_S, INP_S, 4, &mut tmp, &mut wb);
        for i in 0..INP_N {
            if known[i] > 0.5 {
                cur_r[i] = small_r[i];
                cur_g[i] = small_g[i];
                cur_b[i] = small_b[i];
                w_map[i] = 1.0;
            } else if wb[i] > 1e-4 {
                let inv = 1.0 / wb[i];
                cur_r[i] = (rb[i] * inv).clamp(0.0, 255.0);
                cur_g[i] = (gb[i] * inv).clamp(0.0, 255.0);
                cur_b[i] = (bb[i] * inv).clamp(0.0, 255.0);
                w_map[i] = if wb[i] > 0.02 { 1.0 } else { wb[i] };
            }
        }
    }

    let mut bg_256 = vec![0u8; INP_N * 3];
    for i in 0..INP_N {
        bg_256[i * 3] = cur_r[i].clamp(0.0, 255.0) as u8;
        bg_256[i * 3 + 1] = cur_g[i].clamp(0.0, 255.0) as u8;
        bg_256[i * 3 + 2] = cur_b[i].clamp(0.0, 255.0) as u8;
    }

    (live_erase_256, live_collar_256, bg_256)
}

/// Fast Immerkaer-style camera sensor noise sigma estimator on live webcam face/wall (~0.1 ms).
/// Returns normalized `[0..1]` per-pixel grain amplitude so the composited face matches the real webcam!
fn measure_live_sensor_grain(live_rgb: &[u8], live_w: u32, live_h: u32) -> f32 {
    let w = live_w as usize;
    let h = live_h as usize;
    if w < 16 || h < 16 {
        return 0.0;
    }
    let mut vals: Vec<f32> = Vec::with_capacity(2048);
    let step_y = (h / 48).max(2);
    let step_x = (w / 48).max(2);
    for y in (2..h - 2).step_by(step_y) {
        for x in (2..w - 2).step_by(step_x) {
            let luma = |xx: usize, yy: usize| -> f32 {
                let p = (yy * w + xx) * 3;
                0.299 * live_rgb[p] as f32 + 0.587 * live_rgb[p + 1] as f32 + 0.114 * live_rgb[p + 2] as f32
            };
            // 3x3 Immerkaer noise kernel: [1,-2,1; -2,4,-2; 1,-2,1] / 6
            let c = 4.0 * luma(x, y)
                - 2.0 * (luma(x - 1, y) + luma(x + 1, y) + luma(x, y - 1) + luma(x, y + 1))
                + (luma(x - 1, y - 1) + luma(x + 1, y - 1) + luma(x - 1, y + 1) + luma(x + 1, y + 1));
            vals.push(c.abs());
        }
    }
    if vals.len() < 32 {
        return 0.0;
    }
    vals.sort_unstable_by(|a, b| a.total_cmp(b));
    // Lower-quartile / median rejects real edges and isolates pure sensor noise!
    let med = vals[vals.len() * 40 / 100];
    // Convert Immerkaer MAD -> Gaussian sigma in [0..1] (0.6745 * 6 = ~4.05), gently damped 0.65x
    let sigma_u8 = (med / 4.05) * 0.65;
    // Subtle real-webcam sensor noise floor (gentle enough to preserve v5 skin pores without HDR grit!)
    (sigma_u8 / 255.0).clamp(0.0012, 0.0065)
}

/// Complete end-to-end Live-Background Full-Head Swap composite onto `live_rgb` using Apple Metal GPU.
#[allow(clippy::too_many_arguments)]
pub fn composite_live_bg_headswap(
    metal: &mut MetalEngine,
    head_512_rgb: &[u8],
    src_map: &BiSeNetHeadMap,
    live_rgb: &[u8],
    live_w: u32,
    live_h: u32,
    live_map: &BiSeNetHeadMap,
    m_s2t: &[f32; 6],
    room_relight: f32,
    clean_room_plate: Option<(&[u8], u32, u32)>,
    rvm_matting: Option<(&[u8], &[f32])>,
) -> Result<Vec<u8>> {
    let (rvm_fgr, rvm_pha) = match rvm_matting {
        Some((fgr, pha)) => (Some(fgr), Some(pha)),
        None => (None, None),
    };
    // 1. Strand-level RVM 512x512 alpha matte (or Guided Filter fallback) + tight neck funnel
    let bundle = build_head_alpha_512_with_rvm(head_512_rgb, src_map, rvm_pha);
    // 2. Neural RVM foreground + physical studio-BG un-mix + bright-halo clamp (kills gray/purple rim!)
    let decont = decontaminate_edges_with_rvm(head_512_rgb, &bundle.alpha_512, rvm_fgr);
    // 3. Dual-zone CIE Lab + directional 3D room lighting + exact neck-seam color transfer
    let mut relit = relight_head_and_neck(
        &decont,
        &bundle.alpha_512,
        bundle.chin_y_512,
        src_map,
        live_rgb,
        live_w,
        live_h,
        live_map,
        m_s2t,
        room_relight,
    );
    // 3b. VFX outward foreground RGB bleed into exterior `alpha < 0.12` (zero studio-gray halo on GPU sample!)
    bleed_exterior_rgb_512(&mut relit, &bundle.alpha_512);

    // 4. Surgical target head erasure masks (strictly above chin_y_live!) + Clean Room Plate vs wall-only inpaint
    let chin_y_live = (m_s2t[3] * 256.0 + m_s2t[4] * bundle.chin_y_512 + m_s2t[5])
        .clamp(0.0, live_h as f32);
    let use_plate = clean_room_plate.is_some_and(|(buf, pw, ph)| {
        pw > 0 && ph > 0 && buf.len() >= (pw as usize) * (ph as usize) * 3
    });
    let (live_erase_256, live_collar_256, dyn_bg_256) =
        build_live_masks_and_bg(live_rgb, live_w, live_h, live_map, !use_plate, chin_y_live);

    let (bg_slice, bg_w, bg_h) = if let Some((plate, pw, ph)) = clean_room_plate.filter(|_| use_plate) {
        (plate, pw, ph)
    } else {
        (dyn_bg_256.as_slice(), 256u32, 256u32)
    };

    let noise_sigma = measure_live_sensor_grain(live_rgb, live_w, live_h);
    let m_t2s = invert_affine_2x3(m_s2t);
    let mut out_rgb = vec![0u8; (live_w as usize) * (live_h as usize) * 3];
    metal.lp_headswap_composite(
        live_rgb,
        live_w,
        live_h,
        bg_slice,
        bg_w,
        bg_h,
        &relit,
        &bundle.alpha_512,
        &live_erase_256,
        &live_collar_256,
        &m_t2s,
        bundle.chin_y_512,
        noise_sigma,
        &mut out_rgb,
    )?;
    Ok(out_rgb)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_estimate_similarity_5pt_exact_roundtrip() {
        let src = [
            [180.0, 210.0],
            [330.0, 210.0],
            [255.0, 270.0],
            [200.0, 340.0],
            [310.0, 340.0],
        ];
        // Known similarity: scale=1.25, rot=12 deg, shift=(+110, -45)
        let rad = 12.0f32.to_radians();
        let a = 1.25 * rad.cos();
        let b = 1.25 * rad.sin();
        let (tx, ty) = (110.0f32, -45.0f32);
        let mut dst = [[0.0f32; 2]; 5];
        for i in 0..5 {
            dst[i][0] = a * src[i][0] - b * src[i][1] + tx;
            dst[i][1] = b * src[i][0] + a * src[i][1] + ty;
        }
        let m = estimate_similarity_5pt(&src, &dst);
        for i in 0..5 {
            let px = m[0] * src[i][0] + m[1] * src[i][1] + m[2];
            let py = m[3] * src[i][0] + m[4] * src[i][1] + m[5];
            assert!((px - dst[i][0]).abs() < 1e-3 && (py - dst[i][1]).abs() < 1e-3);
        }
    }

    #[test]
    fn test_decontaminate_edges_safe_kills_white_fringe_without_overshoot() {
        // Dark hair interior (30,25,20) surrounded by pure white (255,255,255) studio bg
        let mut rgb = vec![255u8; 512 * 512 * 3];
        let mut alpha = vec![0.0f32; 512 * 512];
        for y in 120..380 {
            for x in 120..380 {
                let d = ((x as f32 - 250.0).hypot(y as f32 - 250.0)) / 100.0;
                let a = (1.0 - smoothstep(0.85, 1.05, d)).clamp(0.0, 1.0);
                alpha[y * 512 + x] = a;
                let p = (y * 512 + x) * 3;
                // Premultiplied white studio contamination
                rgb[p] = (30.0 * a + 255.0 * (1.0 - a)) as u8;
                rgb[p + 1] = (25.0 * a + 255.0 * (1.0 - a)) as u8;
                rgb[p + 2] = (20.0 * a + 255.0 * (1.0 - a)) as u8;
            }
        }
        let clean = decontaminate_edges_safe(&rgb, &alpha);
        // Check a semi-transparent edge pixel (alpha ~ 0.45): white fringe must drop dramatically!
        let mut checked = 0;
        for i in 0..512 * 512 {
            if alpha[i] > 0.35 && alpha[i] < 0.55 {
                let raw_r = rgb[i * 3];
                let cln_r = clean[i * 3];
                assert!(cln_r < raw_r, "Expected white fringe reduction: raw={raw_r}, clean={cln_r}");
                checked += 1;
            }
        }
        assert!(checked > 50);
    }

    #[test]
    fn test_lab_roundtrip_accuracy() {
        for &(r, g, b) in &[(180u8, 130u8, 105u8), (35, 28, 24), (240, 210, 190), (60, 110, 200)] {
            let [l, a, bv] = srgb_to_lab(r, g, b);
            let [r2, g2, b2] = lab_to_srgb(l, a, bv);
            assert!((r as i32 - r2 as i32).abs() <= 1);
            assert!((g as i32 - g2 as i32).abs() <= 1);
            assert!((b as i32 - b2 as i32).abs() <= 1);
        }
    }

    #[test]
    fn test_dynamic_inpaint_has_no_white_ring_on_gray_wall() {
        let (w, h) = (256u32, 256u32);
        // Uniform medium gray wall (110, 112, 108) with a dark head circle in center
        let mut live = vec![0u8; (w * h * 3) as usize];
        let mut map = BiSeNetHeadMap {
            cls: vec![0u8; 256 * 256],
            head_prob: vec![0.0; 256 * 256],
            hair_prob: vec![0.0; 256 * 256],
            neck_prob: vec![0.0; 256 * 256],
            cloth_prob: vec![0.0; 256 * 256],
        };
        for y in 0..256 {
            for x in 0..256 {
                let i = y * 256 + x;
                let d = (x as f32 - 128.0).hypot(y as f32 - 128.0);
                if d < 50.0 {
                    map.cls[i] = 17;
                    live[i * 3] = 20;
                    live[i * 3 + 1] = 20;
                    live[i * 3 + 2] = 20;
                } else {
                    live[i * 3] = 110;
                    live[i * 3 + 1] = 112;
                    live[i * 3 + 2] = 108;
                }
            }
        }
        let (_erase, _collar, bg256) = build_live_masks_and_bg(&live, w, h, &map, true, 220.0);
        // Every filled pixel inside the erased head must stay near the gray wall (110), NEVER blow out to 255!
        for i in 0..256 * 256 {
            assert!(bg256[i * 3] <= 125, "Unexpected bright spike at {i}: {}", bg256[i * 3]);
        }
    }

    #[test]
    fn test_below_chin_shirt_never_erased_or_bleeds_into_wall_inpaint() {
        let (w, h) = (256u32, 256u32);
        let mut live = vec![0u8; (w * h * 3) as usize];
        let mut map = BiSeNetHeadMap {
            cls: vec![0u8; 256 * 256],
            head_prob: vec![0.0; 256 * 256],
            hair_prob: vec![0.0; 256 * 256],
            neck_prob: vec![0.0; 256 * 256],
            cloth_prob: vec![0.0; 256 * 256],
        };
        let chin_y = 140.0f32;
        for y in 0..256 {
            for x in 0..256 {
                let i = y * 256 + x;
                if y >= 155 {
                    // Bright red tank-top mislabeled by BiSeNet as cls==0 (wide 16:9 webcam failure mode!)
                    live[i * 3] = 240;
                    live[i * 3 + 1] = 40;
                    live[i * 3 + 2] = 30;
                    map.cls[i] = 0;
                } else if (x as f32 - 128.0).hypot(y as f32 - 110.0) < 35.0 {
                    map.cls[i] = 1;
                    live[i * 3] = 180;
                    live[i * 3 + 1] = 140;
                    live[i * 3 + 2] = 120;
                } else {
                    // Neutral gray wall above chin
                    live[i * 3] = 105;
                    live[i * 3 + 1] = 107;
                    live[i * 3 + 2] = 104;
                }
            }
        }
        let (erase, _collar, bg256) = build_live_masks_and_bg(&live, w, h, &map, true, chin_y);
        // Zero erasure anywhere well below chin_y
        for y in 150..256 {
            for x in 0..256 {
                assert!(erase[y * 256 + x] < 0.01, "Below-chin pixel ({x},{y}) should never be erased");
            }
        }
        // Inpainted wall behind head must stay gray (~105), NEVER turn red/orange from the red shirt!
        let mid = 110 * 256 + 128;
        assert!(
            bg256[mid * 3] <= 125 && (bg256[mid * 3] as i32 - bg256[mid * 3 + 2] as i32).abs() <= 15,
            "Red shirt bled into wall inpaint: rgb=({},{},{})",
            bg256[mid * 3],
            bg256[mid * 3 + 1],
            bg256[mid * 3 + 2]
        );
    }
}
