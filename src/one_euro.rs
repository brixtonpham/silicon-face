//! Dual One-Euro Filter (Casiez et al., CHI 2012) for jitter-free, near-zero-lag
//! temporal stabilization of both face bounding boxes and 5-point landmarks.
//!
//! Adaptive cutoff: f_c = min_cutoff + beta * |dx/dt|
//! - At rest (|dx/dt| ≈ 0): heavy smoothing kills sub-pixel detector jitter.
//! - Fast head turn (high |dx/dt|): cutoff rises automatically -> near-zero lag.

use crate::align::DetectedFace;

#[derive(Debug, Clone)]
pub struct OneEuro1D {
    min_cutoff: f32,
    beta: f32,
    d_cutoff: f32,
    x_prev: Option<f32>,
    dx_prev: f32,
}

impl OneEuro1D {
    pub fn new(min_cutoff: f32, beta: f32, d_cutoff: f32) -> Self {
        Self {
            min_cutoff,
            beta,
            d_cutoff,
            x_prev: None,
            dx_prev: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.x_prev = None;
        self.dx_prev = 0.0;
    }

    #[inline]
    fn alpha(cutoff: f32, dt: f32) -> f32 {
        let tau = 1.0 / (2.0 * std::f32::consts::PI * cutoff.max(1e-4));
        1.0 / (1.0 + tau / dt.max(1e-4))
    }

    pub fn filter(&mut self, x: f32, dt: f32) -> f32 {
        let Some(xp) = self.x_prev else {
            self.x_prev = Some(x);
            self.dx_prev = 0.0;
            return x;
        };
        let dt = dt.max(1e-4);
        let dx = (x - xp) / dt;
        let a_d = Self::alpha(self.d_cutoff, dt);
        let dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev;
        let cutoff = self.min_cutoff + self.beta * dx_hat.abs();
        let a = Self::alpha(cutoff, dt);
        let x_hat = a * x + (1.0 - a) * xp;
        self.x_prev = Some(x_hat);
        self.dx_prev = dx_hat;
        x_hat
    }
}

/// Dual stabilizer for bbox + 5-point landmarks with automatic scene-cut / identity-jump reset.
#[derive(Debug, Clone)]
pub struct FaceStabilizer {
    bbox_filters: [OneEuro1D; 4],
    kps_filters: [[OneEuro1D; 2]; 5],
    last_iod: Option<f32>,
    last_center: Option<[f32; 2]>,
}

impl FaceStabilizer {
    pub fn new(min_cutoff: f32, beta: f32) -> Self {
        let mk = || OneEuro1D::new(min_cutoff, beta, 1.0);
        Self {
            bbox_filters: [mk(), mk(), mk(), mk()],
            kps_filters: [
                [mk(), mk()],
                [mk(), mk()],
                [mk(), mk()],
                [mk(), mk()],
                [mk(), mk()],
            ],
            last_iod: None,
            last_center: None,
        }
    }

    pub fn reset(&mut self) {
        for f in &mut self.bbox_filters {
            f.reset();
        }
        for p in &mut self.kps_filters {
            p[0].reset();
            p[1].reset();
        }
        self.last_iod = None;
        self.last_center = None;
    }

    pub fn update(&mut self, face: DetectedFace, dt: f32) -> DetectedFace {
        let center = [
            0.5 * (face.kps[0][0] + face.kps[1][0]),
            0.5 * (face.kps[0][1] + face.kps[1][1]),
        ];
        let iod = ((face.kps[0][0] - face.kps[1][0]).powi(2)
            + (face.kps[0][1] - face.kps[1][1]).powi(2))
        .sqrt()
        .max(1.0);

        // Reset automatically on camera cut / sudden subject switch (> 1.8 IOD jump or 1.6x scale jump)
        if let (Some(prev_c), Some(prev_iod)) = (self.last_center, self.last_iod) {
            let jump = ((center[0] - prev_c[0]).powi(2) + (center[1] - prev_c[1]).powi(2)).sqrt();
            let scale = iod / prev_iod;
            if jump > 1.8 * prev_iod || !(0.625..=1.6).contains(&scale) {
                self.reset();
            }
        }
        self.last_center = Some(center);
        self.last_iod = Some(iod);

        let mut bbox = [0.0_f32; 4];
        for i in 0..4 {
            bbox[i] = self.bbox_filters[i].filter(face.bbox[i], dt);
        }
        let mut kps = [[0.0_f32; 2]; 5];
        for i in 0..5 {
            kps[i][0] = self.kps_filters[i][0].filter(face.kps[i][0], dt);
            kps[i][1] = self.kps_filters[i][1].filter(face.kps[i][1], dt);
        }
        DetectedFace {
            bbox,
            score: face.score,
            kps,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suppresses_stationary_jitter_while_tracking_fast_motion() {
        let mut f = OneEuro1D::new(1.0, 0.02, 1.0);
        let dt = 1.0 / 30.0;
        // Feed alternating +-2px jitter around 100.0
        let mut max_dev = 0.0_f32;
        for i in 0..60 {
            let noisy = 100.0 + if i % 2 == 0 { 2.0 } else { -2.0 };
            let y = f.filter(noisy, dt);
            if i > 10 {
                max_dev = max_dev.max((y - 100.0).abs());
            }
        }
        assert!(max_dev < 0.6, "Jitter not suppressed enough: {max_dev}");

        // Now fast ramp +15px/frame -> lag should stay small
        let mut last = 100.0;
        for step in 1..=20 {
            let target = 100.0 + (step as f32) * 15.0;
            last = f.filter(target, dt);
        }
        assert!((400.0 - last).abs() < 8.0, "Lag too high on fast turn: {last}");
    }

    #[test]
    fn monotonic_step_response_no_overshoot() {
        let mut f = OneEuro1D::new(1.5, 0.01, 1.0);
        let dt = 1.0 / 30.0;
        let _ = f.filter(0.0, dt);
        let mut prev = 0.0;
        for _ in 0..100 {
            let y = f.filter(50.0, dt);
            assert!(y >= prev - 1e-5, "Non-monotonic step: {y} < {prev}");
            assert!(y <= 50.0 + 1e-4, "Overshoot detected: {y}");
            prev = y;
        }
        assert!((prev - 50.0).abs() < 0.5);
    }
}
