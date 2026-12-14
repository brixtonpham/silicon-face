//! Skin-only CIE Lab statistics, HyperSwap mask thresholding/feathering,
//! and BiSeNet-R18 semantic region parsing (skin, eyes, glasses, inner mouth).

/// BiSeNet 19-class indices (CelebAMask-HQ / FaceFusion convention)
pub const CLS_SKIN: u8 = 1;
pub const CLS_L_BROW: u8 = 2;
pub const CLS_R_BROW: u8 = 3;
pub const CLS_L_EYE: u8 = 4;
pub const CLS_R_EYE: u8 = 5;
pub const CLS_GLASSES: u8 = 6;
pub const CLS_NOSE: u8 = 10;
pub const CLS_MOUTH_INSIDE: u8 = 11;
pub const CLS_UPPER_LIP: u8 = 12;
pub const CLS_LOWER_LIP: u8 = 13;

#[inline]
fn is_face_region(c: u8, protect_mouth: bool, protect_glasses: bool) -> bool {
    match c {
        CLS_SKIN | CLS_L_BROW | CLS_R_BROW | CLS_L_EYE | CLS_R_EYE | CLS_NOSE
        | CLS_UPPER_LIP | CLS_LOWER_LIP => true,
        CLS_MOUTH_INSIDE => !protect_mouth,
        CLS_GLASSES => !protect_glasses,
        _ => false, // excludes background(0), ears(7,8), earrings(9), neck(14,15), cloth(16), hair(17), hat(18)
    }
}

use std::sync::OnceLock;

const SRGB_LUT_N: usize = 1024;
static SRGB_TO_LINEAR_LUT: OnceLock<[f32; SRGB_LUT_N + 1]> = OnceLock::new();

#[inline]
fn srgb_lut() -> &'static [f32; SRGB_LUT_N + 1] {
    SRGB_TO_LINEAR_LUT.get_or_init(|| {
        let mut lut = [0.0_f32; SRGB_LUT_N + 1];
        for (i, slot) in lut.iter_mut().enumerate() {
            let c = (i as f32) / (SRGB_LUT_N as f32);
            *slot = if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            };
        }
        lut
    })
}

#[inline]
fn srgb_to_linear(c: f32) -> f32 {
    let x = c.clamp(0.0, 1.0) * (SRGB_LUT_N as f32);
    let idx = (x as usize).min(SRGB_LUT_N - 1);
    let frac = x - (idx as f32);
    let lut = srgb_lut();
    lut[idx] + frac * (lut[idx + 1] - lut[idx])
}

#[inline]
fn lab_f(t: f32) -> f32 {
    if t > 0.0088564516 {
        t.cbrt()
    } else {
        7.787037 * t + 16.0 / 116.0
    }
}

#[inline]
pub fn rgb_to_lab(r: f32, g: f32, b: f32) -> [f32; 3] {
    let rl = srgb_to_linear(r.clamp(0.0, 1.0));
    let gl = srgb_to_linear(g.clamp(0.0, 1.0));
    let bl = srgb_to_linear(b.clamp(0.0, 1.0));
    let x = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / 0.95047;
    let y = (0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl) / 1.00000;
    let z = (0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl) / 1.08883;
    let fx = lab_f(x);
    let fy = lab_f(y);
    let fz = lab_f(z);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// Compute weighted CIE Lab mean & std over skin pixels ONLY.
/// Subsamples stride=2 on 256x256 (16k pixels -> <0.15 ms on Apple Silicon CPU).
pub fn compute_masked_lab_stats(
    rgb_hwc: &[f32],
    skin_weight: &[f32],
    size: usize,
) -> ([f32; 3], [f32; 3]) {
    let mut sum = [0.0_f64; 3];
    let mut sum_sq = [0.0_f64; 3];
    let mut w_tot = 0.0_f64;

    for y in (0..size).step_by(2) {
        for x in (0..size).step_by(2) {
            let idx = y * size + x;
            let w = skin_weight[idx];
            if w <= 0.35 {
                continue;
            }
            let h = idx * 3;
            let lab = rgb_to_lab(rgb_hwc[h], rgb_hwc[h + 1], rgb_hwc[h + 2]);
            let wf = w as f64;
            w_tot += wf;
            for c in 0..3 {
                let v = lab[c] as f64;
                sum[c] += wf * v;
                sum_sq[c] += wf * v * v;
            }
        }
    }

    if w_tot < 20.0 {
        return ([50.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    }
    let mut mean = [0.0_f32; 3];
    let mut std = [0.0_f32; 3];
    for c in 0..3 {
        let m = sum[c] / w_tot;
        let var = (sum_sq[c] / w_tot - m * m).max(1.0);
        mean[c] = m as f32;
        std[c] = var.sqrt() as f32;
    }
    (mean, std)
}

/// Compute weighted CIE Lab mean & std for BOTH `rgb_a` and `rgb_b` over the same `skin_weight`
/// mask in a single strided pass (halves mask checks and improves cache locality).
pub fn compute_masked_lab_stats_pair(
    rgb_a: &[f32],
    rgb_b: &[f32],
    skin_weight: &[f32],
    size: usize,
) -> (([f32; 3], [f32; 3]), ([f32; 3], [f32; 3])) {
    let mut sum_a = [0.0_f64; 3];
    let mut sum_sq_a = [0.0_f64; 3];
    let mut sum_b = [0.0_f64; 3];
    let mut sum_sq_b = [0.0_f64; 3];
    let mut w_tot = 0.0_f64;

    for y in (0..size).step_by(2) {
        let row = y * size;
        for x in (0..size).step_by(2) {
            let idx = row + x;
            let w = skin_weight[idx];
            if w <= 0.35 {
                continue;
            }
            let h = idx * 3;
            let lab_a = rgb_to_lab(rgb_a[h], rgb_a[h + 1], rgb_a[h + 2]);
            let lab_b = rgb_to_lab(rgb_b[h], rgb_b[h + 1], rgb_b[h + 2]);
            let wf = w as f64;
            w_tot += wf;
            for c in 0..3 {
                let va = lab_a[c] as f64;
                sum_a[c] += wf * va;
                sum_sq_a[c] += wf * va * va;
                let vb = lab_b[c] as f64;
                sum_b[c] += wf * vb;
                sum_sq_b[c] += wf * vb * vb;
            }
        }
    }

    if w_tot < 20.0 {
        let d = ([50.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
        return (d, d);
    }
    let finish = |sum: [f64; 3], sum_sq: [f64; 3]| -> ([f32; 3], [f32; 3]) {
        let mut mean = [0.0_f32; 3];
        let mut std = [0.0_f32; 3];
        for c in 0..3 {
            let m = sum[c] / w_tot;
            let var = (sum_sq[c] / w_tot - m * m).max(1.0);
            mean[c] = m as f32;
            std[c] = var.sqrt() as f32;
        }
        (mean, std)
    };
    (finish(sum_a, sum_sq_a), finish(sum_b, sum_sq_b))
}

/// O(N) sliding-window separable 2-pass box blur approximating Gaussian blur with `sigma`.
/// Both horizontal and vertical passes stream strictly row-major so ARM64 NEON auto-vectorizes
/// the full inner width with zero column-stride cache misses.
pub fn gaussian_blur_mask(mask: &[f32], size: usize, sigma: f32) -> Vec<f32> {
    if sigma <= 0.25 || size == 0 {
        return mask.to_vec();
    }
    // 2 box passes of radius r approximate Gaussian sigma ≈ sqrt(2 * ((2r+1)^2 - 1) / 12)
    let r = ((sigma * 1.22).round() as usize).max(1);
    let mut cur = mask.to_vec();
    let mut tmp = vec![0.0_f32; size * size];
    let mut acc_row = vec![0.0_f32; size];
    let inv_w = 1.0_f32 / (2 * r + 1) as f32;
    let s_i = size as isize;
    let r_i = r as isize;

    for _pass in 0..2 {
        // Horizontal sliding window: split left edge, branchless interior, right edge
        for y in 0..size {
            let src_row = &cur[y * size..(y + 1) * size];
            let dst_row = &mut tmp[y * size..(y + 1) * size];
            let mut acc = src_row[0] * (r as f32);
            for k in 0..=r {
                acc += src_row[k.min(size - 1)];
            }
            if size > 2 * r + 1 {
                for x in 0..r {
                    dst_row[x] = acc * inv_w;
                    acc += src_row[x + r + 1] - src_row[0];
                }
                for x in r..(size - r - 1) {
                    dst_row[x] = acc * inv_w;
                    acc += src_row[x + r + 1] - src_row[x - r];
                }
                let last = src_row[size - 1];
                for x in (size - r - 1)..size {
                    dst_row[x] = acc * inv_w;
                    acc += last - src_row[x - r];
                }
            } else {
                for x in 0..size {
                    dst_row[x] = acc * inv_w;
                    let xi = x as isize;
                    let sub = src_row[(xi - r_i).clamp(0, s_i - 1) as usize];
                    let add = src_row[(xi + r_i + 1).clamp(0, s_i - 1) as usize];
                    acc += add - sub;
                }
            }
        }
        // Row-major vertical sliding window: 100% sequential L1 access & NEON vectorizable!
        let first_row = &tmp[..size];
        let rf = r as f32;
        for x in 0..size {
            acc_row[x] = first_row[x] * rf;
        }
        for k in 0..=r {
            let row = &tmp[k.min(size - 1) * size..][..size];
            for x in 0..size {
                acc_row[x] += row[x];
            }
        }
        for y in 0..size {
            let out_row = &mut cur[y * size..(y + 1) * size];
            let yi = y as isize;
            let sub_row = &tmp[((yi - r_i).clamp(0, s_i - 1) as usize) * size..][..size];
            let add_row = &tmp[((yi + r_i + 1).clamp(0, s_i - 1) as usize) * size..][..size];
            for x in 0..size {
                out_row[x] = acc_row[x] * inv_w;
                acc_row[x] += add_row[x] - sub_row[x];
            }
        }
    }
    cur
}

pub struct SemanticMasks {
    /// Final swap alpha mask in [0..1] (256x256): clean thresholded HyperSwap mask
    /// intersected with BiSeNet glasses/inner-mouth exclusions & soft border fade.
    pub swap_mask: Vec<f32>,
    /// Skin-only weight mask in [0..1] (256x256) for computing Lab stats (excludes eyes/mouth/glasses).
    pub skin_mask: Vec<f32>,
    /// Eye protection mask in [0..1] (256x256): 1.0 on eyes so color transfer preserves source eye color.
    pub eye_protect: Vec<f32>,
    /// Upper-neck & ear harmonization mask in [0..1] (256x256): softly harmonizes neck/ears to source complexion.
    pub neck_ear_mask: Vec<f32>,
}

/// Build clean swap, skin-only, and eye-protection masks at `crop_size x crop_size` (256x256).
///
/// Key fix over naive HyperSwap pasting:
/// - HyperSwap's raw built-in mask has ~0.15-0.20 dark-gray background floor outside the face.
///   Remapping `clamp((m - mask_low) / (mask_high - mask_low), 0, 1)` zeroes the outer floor
///   completely, eliminating halo bleed while preserving the hairline & jaw silhouette!
/// - When BiSeNet 512x512 class map is provided:
///   - Excludes glasses (class 6) and inner mouth/teeth (class 11) from `swap_mask`
///   - Isolates pure skin (class 1) for `skin_mask` so Lab color transfer matches true skin tone
///   - Builds soft `eye_protect` mask around eyes (classes 4 & 5) so blue/green iris never shifts!
#[allow(clippy::too_many_arguments)]
pub fn build_masks(
    raw_hs_mask: &[f32],
    bisenet_classes_512: Option<&[u8]>,
    crop_size: usize,
    mask_low: f32,
    mask_high: f32,
    blur_sigma: f32,
    protect_mouth: bool,
    protect_glasses: bool,
) -> SemanticMasks {
    let n = crop_size * crop_size;
    let denom = (mask_high - mask_low).max(0.05);
    let border = 10_usize;

    let mut base_mask = vec![0.0_f32; n];
    for y in 0..crop_size {
        let by = y.min(crop_size - 1 - y);
        let fy = if by < border {
            by as f32 / border as f32
        } else {
            1.0
        };
        for x in 0..crop_size {
            let bx = x.min(crop_size - 1 - x);
            let fx = if bx < border {
                bx as f32 / border as f32
            } else {
                1.0
            };
            let idx = y * crop_size + x;
            let remapped = ((raw_hs_mask[idx] - mask_low) / denom).clamp(0.0, 1.0);
            base_mask[idx] = remapped * fx.min(fy);
        }
    }

    let skin_mask: Vec<f32>;
    let mut eye_protect: Vec<f32>;
    let neck_ear_mask: Vec<f32>;

    if let Some(cls_map) = bisenet_classes_512 {
        // Supports both 256x256 (fast stride-2 argmax) and 512x512 class maps
        let cls_side = if cls_map.len() == crop_size * crop_size {
            crop_size
        } else {
            512
        };
        let scale = cls_side / crop_size;
        let mut keep_region = vec![1.0_f32; n];
        let mut raw_skin = vec![0.0_f32; n];
        let mut raw_eyes = vec![0.0_f32; n];
        let mut raw_neck_ear = vec![0.0_f32; n];
        let mut is_hair_occluder = vec![0_u8; n];

        // Single pass over semantic class map (replaces 2 separate passes)
        for y in 0..crop_size {
            let sy = (y * scale).min(cls_side - 1);
            let cls_row = sy * cls_side;
            let row = y * crop_size;
            for x in 0..crop_size {
                let sx = (x * scale).min(cls_side - 1);
                let c = cls_map[cls_row + sx];
                let idx = row + x;
                // Strictly keep face interior; excludes bg, ears, neck, hair, glasses, inner mouth!
                if !is_face_region(c, protect_mouth, protect_glasses) {
                    keep_region[idx] = 0.0;
                }
                if c == CLS_SKIN {
                    raw_skin[idx] = base_mask[idx];
                } else if c == CLS_L_EYE || c == CLS_R_EYE {
                    raw_eyes[idx] = 1.0;
                } else if c == 7 || c == 8 || c == 14 {
                    // Ears (7, 8) and Neck (14) for seamless complexion harmonization
                    raw_neck_ear[idx] = 1.0;
                } else if c == 17 || c == 18 {
                    // Hair (17) or Hat (18) occluder for 2px bangs erosion
                    is_hair_occluder[idx] = 1;
                }
            }
        }

        // Separable 1D 5-tap horizontal + vertical dilation of hair/hat occluder:
        // bit-for-bit identical to the 5x5 neighborhood check, in O(2*N) bitwise ORs.
        let mut h_hair = vec![0_u8; n];
        if crop_size >= 5 {
            for y in 0..crop_size {
                let row = y * crop_size;
                for x in 2..(crop_size - 2) {
                    h_hair[row + x] = is_hair_occluder[row + x - 2]
                        | is_hair_occluder[row + x - 1]
                        | is_hair_occluder[row + x]
                        | is_hair_occluder[row + x + 1]
                        | is_hair_occluder[row + x + 2];
                }
            }
            for y in 2..(crop_size - 2) {
                let r_m2 = (y - 2) * crop_size;
                let r_m1 = (y - 1) * crop_size;
                let r_0 = y * crop_size;
                let r_p1 = (y + 1) * crop_size;
                let r_p2 = (y + 2) * crop_size;
                for x in 2..(crop_size - 2) {
                    let near_hair = h_hair[r_m2 + x]
                        | h_hair[r_m1 + x]
                        | h_hair[r_0 + x]
                        | h_hair[r_p1 + x]
                        | h_hair[r_p2 + x];
                    if near_hair != 0 {
                        keep_region[r_0 + x] = 0.0;
                    }
                }
            }
        }

        let (soft_keep, mut eye_p, mut neck_p) = std::thread::scope(|s| {
            let h_eye = s.spawn(|| gaussian_blur_mask(&raw_eyes, crop_size, 2.0));
            let h_neck = s.spawn(|| gaussian_blur_mask(&raw_neck_ear, crop_size, 5.5));
            let sk = gaussian_blur_mask(&keep_region, crop_size, 3.0);
            (sk, h_eye.join().unwrap(), h_neck.join().unwrap())
        });
        for i in 0..n {
            base_mask[i] *= soft_keep[i];
        }
        skin_mask = raw_skin;
        // Tight feather around iris+sclera only (sigma=2.0, gain=1.15) so eyelid border matches cheek skin seamlessly
        for v in &mut eye_p {
            *v = (*v * 1.15).clamp(0.0, 1.0);
        }
        eye_protect = eye_p;
        for i in 0..n {
            // Keep harmonization strictly outside the already-swapped face core
            neck_p[i] = (neck_p[i] * 1.25).clamp(0.0, 1.0)
                * (1.0 - base_mask[i]).clamp(0.0, 1.0);
        }
        neck_ear_mask = neck_p;
    } else {
        let mut fallback_skin = base_mask.clone();
        eye_protect = vec![0.0_f32; n];
        neck_ear_mask = vec![0.0_f32; n];
        // Geometric fallback eye-protection ellipses around standard arcface_128 eye positions
        // Left eye: (0.362, 0.404), Right eye: (0.637, 0.402)
        let s = crop_size as f32;
        let eyes = [(0.3617 * s, 0.4039 * s), (0.6370 * s, 0.4024 * s)];
        let rx = 0.085 * s;
        let ry = 0.055 * s;
        for y in 0..crop_size {
            for x in 0..crop_size {
                let idx = y * crop_size + x;
                for (ex, ey) in eyes {
                    let d = ((x as f32 - ex) / rx).powi(2) + ((y as f32 - ey) / ry).powi(2);
                    if d < 1.0 {
                        eye_protect[idx] = eye_protect[idx].max((1.0 - d).sqrt());
                    }
                }
                if eye_protect[idx] > 0.2 {
                    fallback_skin[idx] = 0.0;
                }
            }
        }
        skin_mask = fallback_skin;
    }

    let swap_mask = gaussian_blur_mask(&base_mask, crop_size, blur_sigma);
    SemanticMasks {
        swap_mask,
        skin_mask,
        eye_protect,
        neck_ear_mask,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_remap_zeroes_hyperswap_background_floor() {
        // Simulate HyperSwap raw mask: 0.18 background floor, 0.98 center face
        let s = 64;
        let mut raw = vec![0.18_f32; s * s];
        for y in 16..48 {
            for x in 16..48 {
                raw[y * s + x] = 0.98;
            }
        }
        let masks = build_masks(&raw, None, s, 0.38, 0.78, 2.0, true, true);
        // Corners must be strictly 0.0 (zero halo bleed!)
        assert_eq!(masks.swap_mask[0], 0.0);
        assert_eq!(masks.swap_mask[s - 1], 0.0);
        // Center must be ~1.0
        assert!(masks.swap_mask[32 * s + 32] > 0.98);
    }

    #[test]
    fn srgb_lut_matches_exact_powf_within_1e5() {
        for i in 0..=2000 {
            let c = i as f32 / 2000.0;
            let exact = if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            };
            let approx = srgb_to_linear(c);
            assert!(
                (exact - approx).abs() < 1e-5,
                "sRGB LUT mismatch at c={c}: exact={exact}, approx={approx}"
            );
        }
    }

    #[test]
    fn separable_hair_erosion_matches_naive_5x5() {
        let s = 32;
        let mut is_hair = vec![0_u8; s * s];
        for x in 0..s {
            is_hair[5 * s + x] = 1;
        }
        is_hair[16 * s + 16] = 1;
        is_hair[2 * s + 29] = 1;
        is_hair[29 * s + 3] = 1;

        // Naive 5x5 reference
        let mut naive = vec![1.0_f32; s * s];
        for y in 2..(s - 2) {
            for x in 2..(s - 2) {
                let mut near = false;
                'o: for dy in -2_isize..=2 {
                    for dx in -2_isize..=2 {
                        if is_hair[((y as isize + dy) as usize) * s + (x as isize + dx) as usize] != 0 {
                            near = true;
                            break 'o;
                        }
                    }
                }
                if near {
                    naive[y * s + x] = 0.0;
                }
            }
        }

        // Separable 1D 5-tap horizontal + vertical OR (same algorithm as build_masks)
        let mut h = vec![0_u8; s * s];
        for y in 0..s {
            let row = y * s;
            for x in 2..(s - 2) {
                h[row + x] = is_hair[row + x - 2]
                    | is_hair[row + x - 1]
                    | is_hair[row + x]
                    | is_hair[row + x + 1]
                    | is_hair[row + x + 2];
            }
        }
        let mut sep = vec![1.0_f32; s * s];
        for y in 2..(s - 2) {
            for x in 2..(s - 2) {
                let near = h[(y - 2) * s + x]
                    | h[(y - 1) * s + x]
                    | h[y * s + x]
                    | h[(y + 1) * s + x]
                    | h[(y + 2) * s + x];
                if near != 0 {
                    sep[y * s + x] = 0.0;
                }
            }
        }
        assert_eq!(sep, naive);

        // Also verify full build_masks attenuates hair/hat region vs clean skin
        let raw = vec![1.0_f32; s * s];
        let mut cls = vec![CLS_SKIN; s * s];
        for y in 0..8 {
            for x in 0..s {
                cls[y * s + x] = 17;
            }
        }
        cls[16 * s + 16] = 17;
        let masks = build_masks(&raw, Some(&cls), s, 0.1, 0.9, 0.0, true, true);
        assert!(masks.swap_mask[2 * s + 16] < 0.05);
        assert!(masks.swap_mask[16 * s + 16] < masks.swap_mask[20 * s + 20]);
        assert!(masks.swap_mask[20 * s + 20] > 0.90);
    }

    #[test]
    fn lab_stats_ignores_excluded_pixels() {
        let s = 32;
        let mut rgb = vec![0.0_f32; s * s * 3];
        let mut w = vec![0.0_f32; s * s];
        for y in 0..s {
            for x in 0..s {
                let idx = y * s + x;
                if x < s / 2 {
                    // Skin patch: warm peach
                    rgb[idx * 3] = 0.8;
                    rgb[idx * 3 + 1] = 0.6;
                    rgb[idx * 3 + 2] = 0.5;
                    w[idx] = 1.0;
                } else {
                    // Blue background (excluded!)
                    rgb[idx * 3] = 0.0;
                    rgb[idx * 3 + 1] = 0.0;
                    rgb[idx * 3 + 2] = 1.0;
                    w[idx] = 0.0;
                }
            }
        }
        let (mean, _) = compute_masked_lab_stats(&rgb, &w, s);
        let expected = rgb_to_lab(0.8, 0.6, 0.5);
        for c in 0..3 {
            assert!((mean[c] - expected[c]).abs() < 1e-3);
        }
    }
}
