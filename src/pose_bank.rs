//! Pose-Indexed Multi-Angle Source Reference Bank.
//!
//! Mainstream open-source swappers (FaceFusion, VisoMaster) simply average
//! ArcFace embeddings across multiple source images (`mean(emb)`), diluting
//! view-specific facial geometry.
//!
//! `PoseBank` instead indexes each reference source image (whether real photos
//! or synthetic multi-angle renders from Arc2Face / Portrait4D / Qwen-MultiAngle)
//! by its estimated `(yaw, pitch)` pose derived from 5-point facial landmarks,
//! and performs smooth Gaussian RBF spherical interpolation (L2-normalized)
//! matching the live target's instantaneous head angle in <0.01 ms/frame.

use crate::align::DetectedFace;

#[derive(Debug, Clone, Copy)]
pub struct CranioShape {
    pub cheek_w: f32,
    pub jaw_w: f32,
    pub aspect_hw: f32,
}

impl CranioShape {
    /// Compute automatic smooth `(expand_x, compact_y)` craniofacial warp parameters
    /// mapping `target` skull/jaw proportions toward `source` proportions.
    pub fn warp_to(target: Self, source: Self, strength: f32) -> (f32, f32) {
        let s = strength.clamp(0.0, 1.0);
        if s <= 0.01 || target.cheek_w < 10.0 || target.jaw_w < 10.0 || source.aspect_hw < 0.3 {
            return (0.0, 0.0);
        }
        let raw_ex = 0.5 * (source.cheek_w / target.cheek_w - 1.0)
            + 0.5 * (source.jaw_w / target.jaw_w - 1.0);
        let expand_x = (raw_ex * 1.15 * s).clamp(-0.12, 0.14);
        let raw_cy = target.aspect_hw / source.aspect_hw - 1.0;
        let compact_y = (raw_cy * 0.65 * s).clamp(-0.04, 0.055);
        (expand_x, compact_y)
    }
}

#[derive(Debug, Clone)]
pub struct PoseEntry {
    pub yaw: f32,           // roughly -1.0 (left profile) .. 0.0 (frontal) .. +1.0 (right profile)
    pub pitch: f32,         // roughly -1.0 (looking up)   .. 0.0 (level)   .. +1.0 (looking down)
    pub embedding: [f32; 512],
}

#[derive(Debug, Clone)]
pub struct PoseBank {
    entries: Vec<PoseEntry>,
    sigma: f32,
    pub source_shape: Option<CranioShape>,
}

/// Fast, model-free 2D->3D proxy estimate of `(yaw, pitch)` from 5-point landmarks
/// (`[left_eye, right_eye, nose, left_mouth, right_mouth]`).
/// Rotation-invariant (projected onto the eye-line coordinate frame).
pub fn estimate_pose_proxy(kps: &[[f32; 2]; 5]) -> (f32, f32) {
    let le = kps[0];
    let re = kps[1];
    let nose = kps[2];
    let lm = kps[3];
    let rm = kps[4];

    let eye_mid = [0.5 * (le[0] + re[0]), 0.5 * (le[1] + re[1])];
    let mouth_mid = [0.5 * (lm[0] + rm[0]), 0.5 * (lm[1] + rm[1])];

    let ex = re[0] - le[0];
    let ey = re[1] - le[1];
    let iod = (ex * ex + ey * ey).sqrt().max(1e-3);
    // Unit eye-axis (right) and perpendicular (down)
    let ux = ex / iod;
    let uy = ey / iod;
    let vx = -uy;
    let vy = ux;

    // Nose offset relative to eye midpoint projected along eye axis -> yaw proxy
    let nx = nose[0] - eye_mid[0];
    let ny = nose[1] - eye_mid[1];
    let nose_x = (nx * ux + ny * uy) / iod;
    let yaw = (nose_x * 2.5).clamp(-1.0, 1.0);

    // Relative vertical position of nose between eyes and mouth -> pitch proxy
    let em_y = ((mouth_mid[0] - eye_mid[0]) * vx + (mouth_mid[1] - eye_mid[1]) * vy).max(1e-3);
    let nose_y = (nx * vx + ny * vy) / em_y;
    // Neutral frontal face in SCRFD 5-pt landmarks has nose_y ≈ 0.55
    let pitch = ((nose_y - 0.55) * 3.0).clamp(-1.0, 1.0);

    (yaw, pitch)
}

impl PoseBank {
    pub fn from_single(embedding: [f32; 512], face: &DetectedFace) -> Self {
        let (yaw, pitch) = estimate_pose_proxy(&face.kps);
        Self {
            entries: vec![PoseEntry {
                yaw,
                pitch,
                embedding,
            }],
            sigma: 0.35,
            source_shape: None,
        }
    }

    pub fn from_entries(entries: Vec<PoseEntry>, sigma: f32) -> Self {
        Self {
            entries,
            sigma: sigma.max(0.05),
            source_shape: None,
        }
    }

    pub fn with_shape(mut self, shape: Option<CranioShape>) -> Self {
        self.source_shape = shape;
        self
    }

    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Query smoothly interpolated, unit-normalized 512-D embedding for the target's current pose.
    /// Entry 0 acts as the primary Identity Anchor: auxiliary multi-angle views are
    /// similarity-gated against entry 0 and blended at 35% max so side-angle views enrich
    /// 3D geometry without ever pulling identity away from the original reference photo.
    pub fn query(&self, target_face: &DetectedFace) -> [f32; 512] {
        if self.entries.len() == 1 {
            return self.entries[0].embedding;
        }
        let anchor = &self.entries[0].embedding;
        let (yaw, pitch) = estimate_pose_proxy(&target_face.kps);
        let inv_2s2 = 1.0 / (2.0 * self.sigma * self.sigma);

        let mut acc = [0.0_f32; 512];
        let mut w_sum = 0.0_f32;
        for (idx, e) in self.entries.iter().enumerate() {
            let d2 = (e.yaw - yaw).powi(2) + (e.pitch - pitch).powi(2);
            let pose_w = (-d2 * inv_2s2).exp().max(1e-6);
            // Cosine similarity gate against the primary anchor photo (index 0)
            let quality_w = if idx == 0 {
                1.0
            } else {
                let mut cos_sim = 0.0_f32;
                for i in 0..512 {
                    cos_sim += anchor[i] * e.embedding[i];
                }
                ((cos_sim - 0.48) / 0.32).clamp(0.0, 1.0)
            };
            let w = pose_w * quality_w;
            if w <= 1e-7 {
                continue;
            }
            w_sum += w;
            for i in 0..512 {
                acc[i] += w * e.embedding[i];
            }
        }
        if w_sum <= 1e-6 {
            return *anchor;
        }
        let mut norm_sq = 0.0_f32;
        for v in &mut acc {
            *v /= w_sum;
            norm_sq += *v * *v;
        }
        let inv_pose_n = 1.0 / norm_sq.sqrt().max(1e-8);

        // Anchor-locked spherical blend: 65% real primary photo + 35% pose-matched bank
        let mut out = [0.0_f32; 512];
        let mut out_norm_sq = 0.0_f32;
        for i in 0..512 {
            let v = 0.65 * anchor[i] + 0.35 * (acc[i] * inv_pose_n);
            out[i] = v;
            out_norm_sq += v * v;
        }
        let inv_out = 1.0 / out_norm_sq.sqrt().max(1e-8);
        for v in &mut out {
            *v *= inv_out;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_face(nose_x_offset: f32) -> DetectedFace {
        DetectedFace {
            bbox: [0.0, 0.0, 100.0, 100.0],
            score: 0.99,
            kps: [
                [30.0, 40.0],
                [70.0, 40.0],
                [50.0 + nose_x_offset, 55.0],
                [35.0, 70.0],
                [65.0, 70.0],
            ],
        }
    }

    #[test]
    fn pose_bank_selects_matching_angle_smoothly() {
        // Realistic same-identity multi-angle embeddings (cos_sim ≈ 0.80 to anchor)
        let mut e_anchor = [0.0_f32; 512];
        e_anchor[0] = 1.0;
        let mut e_right = [0.0_f32; 512];
        e_right[0] = 0.8;
        e_right[1] = 0.6;
        // Dissimilar outlier (cos_sim = 0.0 -> must be gated out)
        let mut e_outlier = [0.0_f32; 512];
        e_outlier[2] = 1.0;

        let f_left = fake_face(-14.0);
        let f_right = fake_face(14.0);
        let (yl, pl) = estimate_pose_proxy(&f_left.kps);
        let (yr, pr) = estimate_pose_proxy(&f_right.kps);
        assert!(yl < -0.5 && yr > 0.5);

        let bank = PoseBank::from_entries(
            vec![
                PoseEntry { yaw: yl, pitch: pl, embedding: e_anchor },
                PoseEntry { yaw: yr, pitch: pr, embedding: e_right },
                PoseEntry { yaw: yr, pitch: pr, embedding: e_outlier },
            ],
            0.30,
        );

        let q_left = bank.query(&f_left);
        assert!(q_left[0] > 0.99 && q_left[1] < 0.05 && q_left[2].abs() < 1e-4);

        let q_right = bank.query(&f_right);
        // Right pose pulls toward e_right[1] while preserving anchor identity and rejecting outlier
        assert!(q_right[1] > 0.15 && q_right[0] > 0.90 && q_right[2].abs() < 1e-4);

        let norm: f32 = q_right.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4);
    }
}
