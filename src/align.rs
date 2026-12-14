//! Face alignment (Umeyama 4-DOF similarity transform), ArcFace templates,
//! and SCRFD (`det_10g`) anchor decoding + NMS.

#[derive(Debug, Clone, Copy)]
pub struct DetectedFace {
    pub bbox: [f32; 4],      // [x1, y1, x2, y2]
    pub score: f32,
    pub kps: [[f32; 2]; 5],  // left_eye, right_eye, nose, left_mouth, right_mouth
}

/// FaceFusion / InsightFace `arcface_112_v2` 5-point normalized template (for w600k_r50 @ 112x112)
pub const ARCFACE_112_V2: [[f32; 2]; 5] = [
    [0.34191607, 0.46157411],
    [0.65653393, 0.45983393],
    [0.50022500, 0.64050536],
    [0.37097589, 0.82469196],
    [0.63151696, 0.82325089],
];

/// FaceFusion `arcface_128` 5-point normalized template (for HyperSwap 256 / AlphaFace 256 / InSwapper 128)
pub const ARCFACE_128: [[f32; 2]; 5] = [
    [0.36167656, 0.40387734],
    [0.63696719, 0.40235469],
    [0.50019687, 0.56044219],
    [0.38710391, 0.72160547],
    [0.61507734, 0.72034453],
];

/// Closed-form 2D Umeyama similarity transform (4 DOF: uniform scale, rotation, tx, ty)
/// mapping `src[i] -> dst[i]`, returned as row-major 2x3 affine matrix:
///   u = m[0]*x + m[1]*y + m[2]
///   v = m[3]*x + m[4]*y + m[5]
/// Exact mathematical match to `skimage.transform.SimilarityTransform` / `cv2.estimateAffinePartial2D`.
pub fn estimate_similarity_2d(src: &[[f32; 2]; 5], dst: &[[f32; 2]; 5]) -> [f32; 6] {
    let n = 5.0_f64;
    let mut sm = [0.0_f64; 2];
    let mut dm = [0.0_f64; 2];
    for i in 0..5 {
        sm[0] += src[i][0] as f64;
        sm[1] += src[i][1] as f64;
        dm[0] += dst[i][0] as f64;
        dm[1] += dst[i][1] as f64;
    }
    sm[0] /= n;
    sm[1] /= n;
    dm[0] /= n;
    dm[1] /= n;

    // 2D similarity has form:
    //   [a -b] [dx]
    //   [b  a] [dy]
    // Least-squares closed form directly minimizes sum || R*s*(p-sm) - (q-dm) ||^2
    let mut denom = 0.0_f64;
    let mut a_num = 0.0_f64;
    let mut b_num = 0.0_f64;
    for i in 0..5 {
        let sx = src[i][0] as f64 - sm[0];
        let sy = src[i][1] as f64 - sm[1];
        let dx = dst[i][0] as f64 - dm[0];
        let dy = dst[i][1] as f64 - dm[1];
        denom += sx * sx + sy * sy;
        a_num += sx * dx + sy * dy;
        b_num += sx * dy - sy * dx;
    }
    if denom < 1e-12 {
        return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    }
    let a = a_num / denom;
    let b = b_num / denom;
    let tx = dm[0] - (a * sm[0] - b * sm[1]);
    let ty = dm[1] - (b * sm[0] + a * sm[1]);

    [a as f32, (-b) as f32, tx as f32, b as f32, a as f32, ty as f32]
}

/// Invert a 2x3 affine matrix `[m0, m1, m2, m3, m4, m5]`.
pub fn invert_affine_2x3(m: &[f32; 6]) -> [f32; 6] {
    let det = (m[0] as f64) * (m[4] as f64) - (m[1] as f64) * (m[3] as f64);
    if det.abs() < 1e-12 {
        return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    }
    let inv_det = 1.0 / det;
    let a = (m[4] as f64) * inv_det;
    let b = -(m[1] as f64) * inv_det;
    let c = -(m[3] as f64) * inv_det;
    let d = (m[0] as f64) * inv_det;
    let tx = -(a * (m[2] as f64) + b * (m[5] as f64));
    let ty = -(c * (m[2] as f64) + d * (m[5] as f64));
    [a as f32, b as f32, tx as f32, c as f32, d as f32, ty as f32]
}

pub fn scale_template(tmpl: &[[f32; 2]; 5], size: u32) -> [[f32; 2]; 5] {
    let s = size as f32;
    let mut out = [[0.0_f32; 2]; 5];
    for i in 0..5 {
        out[i][0] = tmpl[i][0] * s;
        out[i][1] = tmpl[i][1] * s;
    }
    out
}

/// Compute tight clamped ROI in frame coordinates covering the 4 corners of `[0..crop_size]^2`
/// mapped through `inv_m` (crop -> frame).
pub fn crop_roi_in_frame(
    inv_m: &[f32; 6],
    crop_size: u32,
    frame_w: u32,
    frame_h: u32,
    pad: i32,
) -> (u32, u32, u32, u32) {
    let s = crop_size as f32;
    let corners = [[0.0, 0.0], [s, 0.0], [s, s], [0.0, s]];
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for [u, v] in corners {
        let fx = inv_m[0] * u + inv_m[1] * v + inv_m[2];
        let fy = inv_m[3] * u + inv_m[4] * v + inv_m[5];
        min_x = min_x.min(fx);
        min_y = min_y.min(fy);
        max_x = max_x.max(fx);
        max_y = max_y.max(fy);
    }
    let x1 = (min_x.floor() as i32 - pad).clamp(0, frame_w as i32) as u32;
    let y1 = (min_y.floor() as i32 - pad).clamp(0, frame_h as i32) as u32;
    let x2 = (max_x.ceil() as i32 + pad).clamp(0, frame_w as i32) as u32;
    let y2 = (max_y.ceil() as i32 + pad).clamp(0, frame_h as i32) as u32;
    (x1, y1, x2.saturating_sub(x1), y2.saturating_sub(y1))
}

/// Letterbox resize RGB24 frame into `det_size x det_size` NCHW float32 for SCRFD `det_10g`:
/// mean = 127.5, std = 128.0, zero-padded on bottom/right (exact InsightFace `SCRFD.detect` convention).
/// Returns `(nchw_blob, det_scale)` where `coords_in_frame = coords_in_det / det_scale`.
pub fn prepare_scrfd_input(rgb: &[u8], w: u32, h: u32, det_size: u32) -> (Vec<f32>, f32) {
    let im_ratio = h as f32 / w as f32;
    let (new_w, new_h) = if im_ratio > 1.0 {
        let nh = det_size;
        let nw = ((nh as f32 / im_ratio).round() as u32).max(1).min(det_size);
        (nw, nh)
    } else {
        let nw = det_size;
        let nh = ((nw as f32 * im_ratio).round() as u32).max(1).min(det_size);
        (nw, nh)
    };
    let det_scale = new_h as f32 / h as f32;

    let plane = (det_size * det_size) as usize;
    // Zero-padded pixels in uint8 become (0 - 127.5) / 128.0
    let pad_val = -127.5_f32 / 128.0_f32;
    let mut blob = vec![pad_val; 3 * plane];

    let sx_ratio = w as f32 / new_w as f32;
    let sy_ratio = h as f32 / new_h as f32;
    let inv_std = 1.0_f32 / 128.0_f32;

    for y in 0..new_h {
        let sy = ((y as f32 + 0.5) * sy_ratio - 0.5).clamp(0.0, (h - 1) as f32);
        let y0 = sy.floor() as u32;
        let y1 = (y0 + 1).min(h - 1);
        let fy = sy - y0 as f32;

        let row0 = (y0 * w * 3) as usize;
        let row1 = (y1 * w * 3) as usize;
        let out_row = (y * det_size) as usize;

        for x in 0..new_w {
            let sx = ((x as f32 + 0.5) * sx_ratio - 0.5).clamp(0.0, (w - 1) as f32);
            let x0 = sx.floor() as u32;
            let x1 = (x0 + 1).min(w - 1);
            let fx = sx - x0 as f32;

            let i00 = row0 + (x0 * 3) as usize;
            let i10 = row0 + (x1 * 3) as usize;
            let i01 = row1 + (x0 * 3) as usize;
            let i11 = row1 + (x1 * 3) as usize;

            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;

            let o = out_row + x as usize;
            for c in 0..3 {
                let v = rgb[i00 + c] as f32 * w00
                    + rgb[i10 + c] as f32 * w10
                    + rgb[i01 + c] as f32 * w01
                    + rgb[i11 + c] as f32 * w11;
                blob[c * plane + o] = (v - 127.5) * inv_std;
            }
        }
    }
    (blob, det_scale)
}

/// Decode SCRFD `det_10g` 9 output tensors (strides 8, 16, 32; 2 anchors per cell) + NMS.
pub fn decode_scrfd(
    scores_list: &[&[f32]; 3],
    bboxes_list: &[&[f32]; 3],
    kpss_list: &[&[f32]; 3],
    det_size: u32,
    det_scale: f32,
    score_thresh: f32,
    nms_thresh: f32,
) -> Vec<DetectedFace> {
    let strides = [8_u32, 16, 32];
    let num_anchors = 2_usize;
    let inv_scale = 1.0_f32 / det_scale;
    let mut candidates = Vec::new();

    for (idx, &stride) in strides.iter().enumerate() {
        let fh = (det_size / stride) as usize;
        let fw = (det_size / stride) as usize;
        let stride_f = stride as f32;
        let scores = scores_list[idx];
        let bboxes = bboxes_list[idx];
        let kpss = kpss_list[idx];

        let mut anchor_i = 0_usize;
        for y in 0..fh {
            let cy = (y as f32) * stride_f;
            for x in 0..fw {
                let cx = (x as f32) * stride_f;
                for _ in 0..num_anchors {
                    if anchor_i < scores.len() {
                        let sc = scores[anchor_i];
                        if sc >= score_thresh {
                            let bi = anchor_i * 4;
                            let x1 = (cx - bboxes[bi] * stride_f) * inv_scale;
                            let y1 = (cy - bboxes[bi + 1] * stride_f) * inv_scale;
                            let x2 = (cx + bboxes[bi + 2] * stride_f) * inv_scale;
                            let y2 = (cy + bboxes[bi + 3] * stride_f) * inv_scale;

                            let ki = anchor_i * 10;
                            let mut kps = [[0.0_f32; 2]; 5];
                            for p in 0..5 {
                                kps[p][0] = (cx + kpss[ki + p * 2] * stride_f) * inv_scale;
                                kps[p][1] = (cy + kpss[ki + p * 2 + 1] * stride_f) * inv_scale;
                            }
                            candidates.push(DetectedFace {
                                bbox: [x1, y1, x2, y2],
                                score: sc,
                                kps,
                            });
                        }
                    }
                    anchor_i += 1;
                }
            }
        }
    }

    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut keep: Vec<DetectedFace> = Vec::new();
    for c in candidates {
        let suppressed = keep.iter().any(|k| iou(&k.bbox, &c.bbox) > nms_thresh);
        if !suppressed {
            keep.push(c);
        }
    }
    keep
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = a[2].min(b[2]);
    let y2 = a[3].min(b[3]);
    let inter = (x2 - x1 + 1.0).max(0.0) * (y2 - y1 + 1.0).max(0.0);
    let area_a = (a[2] - a[0] + 1.0).max(0.0) * (a[3] - a[1] + 1.0).max(0.0);
    let area_b = (b[2] - b[0] + 1.0).max(0.0) * (b[3] - b[1] + 1.0).max(0.0);
    inter / (area_a + area_b - inter + 1e-6)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similarity_transform_exact_recovery_and_inverse() {
        let dst = scale_template(&ARCFACE_128, 256);
        // Apply known scale=1.7, rot=18 deg, translate=(310, 145)
        let theta = 18.0_f32.to_radians();
        let s = 1.7_f32;
        let c = s * theta.cos();
        let sn = s * theta.sin();
        let tx = 310.0_f32;
        let ty = 145.0_f32;
        let mut src = [[0.0_f32; 2]; 5];
        for i in 0..5 {
            src[i][0] = c * dst[i][0] - sn * dst[i][1] + tx;
            src[i][1] = sn * dst[i][0] + c * dst[i][1] + ty;
        }
        let m = estimate_similarity_2d(&src, &dst);
        let inv = invert_affine_2x3(&m);
        for i in 0..5 {
            let u = m[0] * src[i][0] + m[1] * src[i][1] + m[2];
            let v = m[3] * src[i][0] + m[4] * src[i][1] + m[5];
            assert!((u - dst[i][0]).abs() < 1e-3, "u mismatch: {u} vs {}", dst[i][0]);
            assert!((v - dst[i][1]).abs() < 1e-3, "v mismatch: {v} vs {}", dst[i][1]);

            let rx = inv[0] * u + inv[1] * v + inv[2];
            let ry = inv[3] * u + inv[4] * v + inv[5];
            assert!((rx - src[i][0]).abs() < 1e-3);
            assert!((ry - src[i][1]).abs() < 1e-3);
        }
    }
}
