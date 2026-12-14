//! Unified face-swap pipeline:
//! - Single image swap
//! - Streaming ffmpeg pipe video swap (zero temp PNGs, preserves audio & FPS)
//! - Per-stage M3 Max latency profiler
//! - Native macOS AVFoundation + Metal live webcam mode

use crate::align::{
    ARCFACE_112_V2, ARCFACE_128, DetectedFace, crop_roi_in_frame, estimate_similarity_2d,
    invert_affine_2x3, scale_template,
};
use crate::color_blend::{
    build_masks, compute_masked_lab_stats, compute_masked_lab_stats_pair, gaussian_blur_mask,
};
use crate::config::PipelineConfig;
use crate::metal::{BlendParams, LiveKey, MacCamera, MacWindow, MetalEngine};
use crate::one_euro::FaceStabilizer;
use crate::ort_engine::{DfmMode, OrtModels, upsample_mask_bilinear};
use crate::pose_bank::{CranioShape, PoseBank, PoseEntry, estimate_pose_proxy};
use anyhow::{Context, Result, bail};
use image::{ImageBuffer, Rgb};
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub struct LivePoseTelemetry {
    pub face_detected: bool,
    pub yaw: f32,
    pub pitch: f32,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub cx: f32,
    pub cy: f32,
    pub face_scale: f32,
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct StageTimings {
    pub det_ms: f64,
    pub warp_ms: f64,
    pub infer_ms: f64,
    pub mask_lab_ms: f64,
    pub metal_blend_ms: f64,
    pub total_ms: f64,
}

#[derive(Default)]
struct LabEmaState {
    initialized: bool,
    src_mean: [f32; 3],
    src_std: [f32; 3],
    tgt_mean: [f32; 3],
    tgt_std: [f32; 3],
    /// Slow ambient (a*, b*) baseline for detecting rapid active 3D color flashes in live video.
    ambient_ab: [f32; 2],
}

impl LabEmaState {
    fn reset(&mut self) {
        self.initialized = false;
    }

    /// Returns `(src_mean, src_std, tgt_mean, tgt_std, temporal_flash_boost [0..1])`.
    fn smooth(
        &mut self,
        sm: [f32; 3],
        ss: [f32; 3],
        tm: [f32; 3],
        ts: [f32; 3],
        alpha: f32,
    ) -> ([f32; 3], [f32; 3], [f32; 3], [f32; 3], f32) {
        if !self.initialized {
            self.src_mean = sm;
            self.src_std = ss;
            self.tgt_mean = tm;
            self.tgt_std = ts;
            self.ambient_ab = [tm[1], tm[2]];
            self.initialized = true;
            return (sm, ss, tm, ts, 0.0);
        }
        let flash_dist =
            ((tm[1] - self.ambient_ab[0]).powi(2) + (tm[2] - self.ambient_ab[1]).powi(2)).sqrt();
        let temporal_flash = ((flash_dist - 3.5) / 6.5).clamp(0.0, 1.0);
        // Only adapt slow ambient baseline when lighting is steady (freeze during active flash)
        if temporal_flash < 0.15 {
            self.ambient_ab[0] = 0.97 * self.ambient_ab[0] + 0.03 * tm[1];
            self.ambient_ab[1] = 0.97 * self.ambient_ab[1] + 0.03 * tm[2];
        }
        // Bypass EMA lag during an active screen color flash so frame 1 reacts immediately
        let eff_alpha = if temporal_flash > 0.25 { 1.0 } else { alpha };
        let inv = 1.0 - eff_alpha;
        for c in 0..3 {
            self.src_mean[c] = inv * self.src_mean[c] + eff_alpha * sm[c];
            self.src_std[c] = inv * self.src_std[c] + eff_alpha * ss[c];
            self.tgt_mean[c] = inv * self.tgt_mean[c] + eff_alpha * tm[c];
            self.tgt_std[c] = inv * self.tgt_std[c] + eff_alpha * ts[c];
        }
        (self.src_mean, self.src_std, self.tgt_mean, self.tgt_std, temporal_flash)
    }
}

pub struct FaceSwapPipeline {
    pub cfg: PipelineConfig,
    pub metal: MetalEngine,
    pub models: OrtModels,
    pub stabilizer: FaceStabilizer,
    pub last_pose: LivePoseTelemetry,
    lab_ema: LabEmaState,
    tgt_shape_ema: Option<CranioShape>,
    shape_frame_counter: u32,
    /// Preallocated scratch buffers (zero per-frame heap allocs in hot loop)
    buf_det_blob: Vec<f32>,
    buf_nchw_256: Vec<f32>,
    buf_tgt_hwc_256: Vec<f32>,
    buf_nchw_512: Vec<f32>,
    buf_tgt_hwc_512: Vec<f32>,
}

impl FaceSwapPipeline {
    pub fn new(cfg: PipelineConfig) -> Result<Self> {
        let t0 = Instant::now();
        let metal = MetalEngine::new()?;
        let models = OrtModels::load(&cfg)?;
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[silicon-face] Initialized on {} | BiSeNet={} | load={:.0}ms",
            metal.device_name(),
            models.has_bisenet(),
            load_ms
        );
        let det_len = 3 * (cfg.det_size as usize) * (cfg.det_size as usize);
        Ok(Self {
            cfg,
            metal,
            models,
            stabilizer: FaceStabilizer::new(1.2, 0.015),
            last_pose: LivePoseTelemetry::default(),
            lab_ema: LabEmaState::default(),
            tgt_shape_ema: None,
            shape_frame_counter: 0,
            buf_det_blob: vec![0.0_f32; det_len],
            buf_nchw_256: vec![0.0_f32; 3 * 256 * 256],
            buf_tgt_hwc_256: vec![0.0_f32; 3 * 256 * 256],
            buf_nchw_512: vec![0.0_f32; 3 * 512 * 512],
            buf_tgt_hwc_512: vec![0.0_f32; 3 * 512 * 512],
        })
    }

    /// Execute a silent 1-frame dummy pass across HyperSwap (GPU) + BiSeNet (ANE) so CoreML
    /// finishes lazy MPS/ANE command-buffer JIT before the first live camera frame arrives.
    pub fn warmup(&mut self) {
        let t0 = Instant::now();
        let mut dummy_emb = [0.0_f32; 512];
        dummy_emb[0] = 1.0;
        let bn_opt = if self.models.has_bisenet() {
            Some(self.buf_nchw_512.as_slice())
        } else {
            None
        };
        let _ = self
            .models
            .run_swap_and_parse_parallel(&dummy_emb, &self.buf_nchw_256, bn_opt);
        eprintln!(
            "[silicon-face] CoreML GPU/ANE warmup finished in {:.0}ms",
            t0.elapsed().as_secs_f64() * 1000.0
        );
    }

    /// Extract 106-point craniofacial shape (`cheek_w`, `jaw_w`, `aspect_hw`) from an RGB24 image.
    pub fn extract_shape_from_rgb(
        &mut self,
        rgb: &[u8],
        w: u32,
        h: u32,
        face: &DetectedFace,
    ) -> Result<Option<CranioShape>> {
        let tmpl_256 = scale_template(&ARCFACE_128, 256);
        let m_256 = estimate_similarity_2d(&face.kps, &tmpl_256);
        let inv_m_256 = invert_affine_2x3(&m_256);
        self.metal.warp_align_nchw(
            rgb,
            w,
            h,
            &inv_m_256,
            256,
            [0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5],
            &mut self.buf_nchw_256,
            Some(&mut self.buf_tgt_hwc_256),
        )?;
        self.models.extract_cranio_shape(&self.buf_tgt_hwc_256)
    }

    /// Load a single source photo OR a directory of multi-angle source photos into a `PoseBank`.
    pub fn load_source_bank(&mut self, source_path: &Path) -> Result<PoseBank> {
        if source_path.is_dir() {
            let mut entries = Vec::new();
            let mut primary_shape: Option<CranioShape> = None;
            let mut paths: Vec<_> = std::fs::read_dir(source_path)?
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.extension()
                        .and_then(|s| s.to_str())
                        .map(|ext| matches!(ext.to_ascii_lowercase().as_str(), "jpg" | "jpeg" | "png" | "webp"))
                        .unwrap_or(false)
                })
                .collect();
            paths.sort();
            for p in paths {
                if let Ok(img) = image::open(&p).map(|im| im.to_rgb8()) {
                    let (w, h) = img.dimensions();
                    if let Ok(Some(face)) = self.models.detect_primary_face(img.as_raw(), w, h) {
                        if let Ok(emb) = self.models.extract_embedding(&mut self.metal, img.as_raw(), w, h, &face) {
                            if primary_shape.is_none() {
                                primary_shape = self.extract_shape_from_rgb(img.as_raw(), w, h, &face).ok().flatten();
                            }
                            let (yaw, pitch) = estimate_pose_proxy(&face.kps);
                            entries.push(PoseEntry { yaw, pitch, embedding: emb });
                        }
                    }
                }
            }
            if entries.is_empty() {
                bail!("No valid source faces found in directory: {}", source_path.display());
            }
            eprintln!(
                "[silicon-face] Loaded multi-angle PoseBank: {} views from {}",
                entries.len(),
                source_path.display()
            );
            return Ok(PoseBank::from_entries(entries, 0.35).with_shape(primary_shape));
        }

        let img = image::open(source_path)
            .with_context(|| format!("Failed to open source image: {}", source_path.display()))?
            .to_rgb8();
        let (w, h) = img.dimensions();
        let face = self
            .models
            .detect_primary_face(img.as_raw(), w, h)?
            .with_context(|| format!("No face detected in source image: {}", source_path.display()))?;
        let emb = self
            .models
            .extract_embedding(&mut self.metal, img.as_raw(), w, h, &face)?;
        let shape = self.extract_shape_from_rgb(img.as_raw(), w, h, &face).ok().flatten();
        Ok(PoseBank::from_single(emb, &face).with_shape(shape))
    }

    /// FaceFusion `balance_source_embedding` formula:
    /// Maps `id_weight` in [0..1] -> [-0.35..0.35] target pull (0.5 = pure source, >0.5 = stronger source ID push).
    fn effective_embedding(
        &self,
        source_emb: &[f32; 512],
        target_emb: Option<&[f32; 512]>,
    ) -> [f32; 512] {
        let Some(tgt) = target_emb else {
            return *source_emb;
        };
        let w = 0.35 - 0.70 * self.cfg.id_weight.clamp(0.0, 1.0);
        if w.abs() < 1e-4 {
            return *source_emb;
        }
        // Match FaceFusion balance_source_embedding (no unit re-norm -> +0.005 ID on HyperSwap)
        let mut out = [0.0_f32; 512];
        for i in 0..512 {
            out[i] = source_emb[i] * (1.0 - w) + tgt[i] * w;
        }
        out
    }

    /// Process a single RGB24 frame using the active fine-tuned Auto-DFM 256 model
    /// (`WholeFace` keeping natural hair or `FullHead` swapping entire head + hair).
    pub fn process_frame_dfm_inplace(
        &mut self,
        dfm_mode: DfmMode,
        crop_size: u32,
        frame_rgb: &mut [u8],
        w: u32,
        h: u32,
        dt_sec: Option<f32>,
    ) -> Result<Option<StageTimings>> {
        let t_total = Instant::now();

        let t0 = Instant::now();
        let Some(raw_face) = self.models.detect_primary_face(frame_rgb, w, h)? else {
            if dt_sec.is_some() {
                self.stabilizer.reset();
            }
            return Ok(None);
        };
        let det_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let face: DetectedFace = if let (Some(dt), true) = (dt_sec, self.cfg.use_one_euro) {
            self.stabilizer.update(raw_face, dt)
        } else {
            raw_face
        };

        // 1. Metal GPU warp-align to exact Auto-DFM (256 or 384) canonical template (RGB [0..1])
        let t1 = Instant::now();
        let cs = crop_size as usize;
        let csf = crop_size as f32;
        let half = csf * 0.5;
        let (scale, dy_256) = dfm_mode.align_params();
        let dy = dy_256 * (csf / 256.0);
        let mut tmpl_dfm = [[0.0_f32; 2]; 5];
        for i in 0..5 {
            // ARCFACE_112_V2 is already normalized to [0..1]
            let bx = ARCFACE_112_V2[i][0] * csf;
            let by = ARCFACE_112_V2[i][1] * csf;
            tmpl_dfm[i][0] = (bx - half) * scale + half;
            tmpl_dfm[i][1] = (by - half) * scale + half + dy;
        }
        let m_crop = estimate_similarity_2d(&face.kps, &tmpl_dfm);
        let inv_m_crop = invert_affine_2x3(&m_crop);

        let mut nchw_buf = vec![0.0_f32; cs * cs * 3];
        let mut tgt_hwc = vec![0.0_f32; cs * cs * 3];
        self.metal.warp_align_nchw(
            frame_rgb,
            w,
            h,
            &inv_m_crop,
            crop_size,
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            &mut nchw_buf,
            Some(&mut tgt_hwc),
        )?;
        let warp_ms = t1.elapsed().as_secs_f64() * 1000.0;

        // 2. CoreML GPU Auto-DFM inference (supports both 256px and 384px models seamlessly)
        let t2 = Instant::now();
        let (fake_hwc, raw_mask, _) = self.models.run_dfm(&nchw_buf)?;
        let infer_ms = t2.elapsed().as_secs_f64() * 1000.0;

        // 3. Soft feathered mask + Lab stats
        let t3 = Instant::now();
        let sigma = match dfm_mode {
            DfmMode::WholeFace => 2.2 * (csf / 256.0),
            DfmMode::FullHead => 1.6 * (csf / 256.0),
        };
        let swap_mask = gaussian_blur_mask(&raw_mask, cs, sigma);
        let (src_lab_mean, src_lab_std) = compute_masked_lab_stats(&fake_hwc, &swap_mask, cs);
        let (tgt_lab_mean, tgt_lab_std) = compute_masked_lab_stats(&tgt_hwc, &swap_mask, cs);
        let eye_protect = vec![0.0_f32; cs * cs];
        let mask_lab_ms = t3.elapsed().as_secs_f64() * 1000.0;

        // 4. Metal GPU blend & inverse warp composite
        let t4 = Instant::now();
        let (roi_x, roi_y, roi_w, roi_h) = crop_roi_in_frame(&inv_m_crop, crop_size, w, h, 4);
        let eff_color = match dfm_mode {
            DfmMode::WholeFace => self.cfg.color_strength * 0.45,
            DfmMode::FullHead => 0.0, // Paired/Full-Head already matches room lighting directly
        };
        let use_lap = match dfm_mode {
            DfmMode::WholeFace => u32::from(self.cfg.use_laplacian),
            DfmMode::FullHead => 0,
        };
        let params = BlendParams {
            crop_size,
            inv_m: m_crop,
            color_strength: eff_color,
            chroma_ratio: 1.0,
            sharpen_strength: (self.cfg.sharpen_strength + 0.25).min(1.2),
            pore_transfer: if dfm_mode == DfmMode::WholeFace {
                self.cfg.pore_transfer * 0.4
            } else {
                0.0
            },
            use_laplacian: use_lap,
            split_screen: u32::from(self.cfg.split_screen),
            src_lab_mean,
            src_lab_std,
            tgt_lab_mean,
            tgt_lab_std,
            neck_delta_a: 0.0,
            neck_delta_b: 0.0,
            roi_x,
            roi_y,
            roi_w,
            roi_h,
        };
        self.metal.blend_and_composite(
            &fake_hwc,
            &tgt_hwc,
            &swap_mask,
            &eye_protect,
            None,
            &params,
            frame_rgb,
            w,
            h,
        )?;
        let metal_blend_ms = t4.elapsed().as_secs_f64() * 1000.0;

        Ok(Some(StageTimings {
            det_ms,
            warp_ms,
            infer_ms,
            mask_lab_ms,
            metal_blend_ms,
            total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
        }))
    }

    /// Process a single RGB24 frame in place, returning per-stage timings.
    pub fn process_frame_inplace(
        &mut self,
        source_bank: &PoseBank,
        cached_target_emb: Option<&[f32; 512]>,
        frame_rgb: &mut [u8],
        w: u32,
        h: u32,
        dt_sec: Option<f32>,
    ) -> Result<Option<StageTimings>> {
        if let Some((_, _, dfm_mode, crop_size)) = self.models.active_dfm_info() {
            return self.process_frame_dfm_inplace(dfm_mode, crop_size, frame_rgb, w, h, dt_sec);
        }
        let t_total = Instant::now();

        let t0 = Instant::now();
        // 0. Upload frame ONCE to Metal shared memory + GPU SCRFD letterbox + face detection
        self.metal.upload_frame(frame_rgb, w, h)?;
        let det_scale = self
            .metal
            .scrfd_letterbox(self.cfg.det_size, &mut self.buf_det_blob)?;
        let Some(raw_face) = self
            .models
            .detect_primary_face_from_blob(&self.buf_det_blob, det_scale)?
        else {
            self.last_pose = LivePoseTelemetry::default();
            if dt_sec.is_some() {
                self.stabilizer.reset();
                self.lab_ema.reset();
            }
            return Ok(None);
        };
        let det_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let face: DetectedFace = if let (Some(dt), true) = (dt_sec, self.cfg.use_one_euro) {
            self.stabilizer.update(raw_face, dt)
        } else {
            raw_face
        };
        let (pose_yaw, pose_pitch) = estimate_pose_proxy(&face.kps);
        let fw = (face.bbox[2] - face.bbox[0]).max(1.0);
        let fh = (face.bbox[3] - face.bbox[1]).max(1.0);
        self.last_pose = LivePoseTelemetry {
            face_detected: true,
            yaw: pose_yaw,
            pitch: pose_pitch,
            yaw_deg: pose_yaw * 62.0,
            pitch_deg: pose_pitch * 42.0,
            cx: (face.bbox[0] + 0.5 * fw) / (w.max(1) as f32),
            cy: (face.bbox[1] + 0.5 * fh) / (h.max(1) as f32),
            face_scale: fh / (h.max(1) as f32),
        };

        // 1. Stage-1 FlowFace Craniofacial Reshaping (BEFORE HyperSwap so jaw/cheeks expand cleanly
        //    without distorting swapped eyes/nose/mouth!) + Metal GPU warp-align
        let t1 = Instant::now();
        let tmpl_256 = scale_template(&ARCFACE_128, 256);
        let m_256 = estimate_similarity_2d(&face.kps, &tmpl_256);
        let inv_m_256 = invert_affine_2x3(&m_256);

        if self.cfg.face_shape_strength > 0.01 {
            if let Some(src_shape) = source_bank.source_shape {
                let (yaw, _) = estimate_pose_proxy(&face.kps);
                let is_single_photo = dt_sec.is_none();
                let need_measure = is_single_photo
                    || self.tgt_shape_ema.is_none()
                    || (self.shape_frame_counter % 15 == 0 && yaw.abs() < 0.28);
                self.shape_frame_counter = self.shape_frame_counter.wrapping_add(1);
                if need_measure {
                    self.metal.warp_dual_nchw_uploaded(
                        &inv_m_256,
                        [0.5, 0.5, 0.5],
                        [0.5, 0.5, 0.5],
                        &mut self.buf_nchw_256,
                        Some(&mut self.buf_tgt_hwc_256),
                        None,
                    )?;
                    if let Ok(Some(measured)) = self.models.extract_cranio_shape(&self.buf_tgt_hwc_256) {
                        self.tgt_shape_ema = Some(match (self.tgt_shape_ema, is_single_photo) {
                            (Some(prev), false) => {
                                let a = 0.15_f32;
                                CranioShape {
                                    cheek_w: prev.cheek_w * (1.0 - a) + measured.cheek_w * a,
                                    jaw_w: prev.jaw_w * (1.0 - a) + measured.jaw_w * a,
                                    aspect_hw: prev.aspect_hw * (1.0 - a) + measured.aspect_hw * a,
                                }
                            }
                            _ => measured,
                        });
                    }
                }
                if let Some(tgt_shape) = self.tgt_shape_ema {
                    let (expand_x, compact_y) =
                        CranioShape::warp_to(tgt_shape, src_shape, self.cfg.face_shape_strength);
                    if expand_x.abs() > 0.002 || compact_y.abs() > 0.002 {
                        // Compute padded ROI covering normalized [-0.45..1.45] x [-0.35..1.55]
                        let pts = [
                            [-0.45_f32 * 256.0, -0.35_f32 * 256.0],
                            [1.45_f32 * 256.0, -0.35_f32 * 256.0],
                            [1.45_f32 * 256.0, 1.55_f32 * 256.0],
                            [-0.45_f32 * 256.0, 1.55_f32 * 256.0],
                        ];
                        let mut min_x = f32::INFINITY;
                        let mut min_y = f32::INFINITY;
                        let mut max_x = f32::NEG_INFINITY;
                        let mut max_y = f32::NEG_INFINITY;
                        for [cx, cy] in pts {
                            let fx = inv_m_256[0] * cx + inv_m_256[1] * cy + inv_m_256[2];
                            let fy = inv_m_256[3] * cx + inv_m_256[4] * cy + inv_m_256[5];
                            min_x = min_x.min(fx);
                            min_y = min_y.min(fy);
                            max_x = max_x.max(fx);
                            max_y = max_y.max(fy);
                        }
                        let rx0 = (min_x.floor().max(0.0) as u32).min(w);
                        let ry0 = (min_y.floor().max(0.0) as u32).min(h);
                        let rx1 = (max_x.ceil().max(0.0) as u32).min(w);
                        let ry1 = (max_y.ceil().max(0.0) as u32).min(h);
                        if rx1 > rx0 && ry1 > ry0 {
                            self.metal.cranio_shape_warp_uploaded(
                                frame_rgb,
                                w,
                                h,
                                &m_256,
                                &inv_m_256,
                                (rx0, ry0, rx1 - rx0, ry1 - ry0),
                                expand_x,
                                compact_y,
                                self.cfg.split_screen,
                            )?;
                        }
                    }
                }
            }
        }

        let enh_512 = self
            .models
            .active_enhancer_info()
            .map(|(_, sz)| sz == 512)
            .unwrap_or(false);
        let run_semantic = self.cfg.use_semantic_mask && self.models.has_bisenet();
        let mut m_512_opt: Option<([f32; 6], [f32; 6])> = None;
        if run_semantic || enh_512 {
            let tmpl_512 = scale_template(&ARCFACE_128, 512);
            let m_512 = estimate_similarity_2d(&face.kps, &tmpl_512);
            let inv_m_512 = invert_affine_2x3(&m_512);
            self.metal.warp_dual_nchw_uploaded(
                &inv_m_256,
                [0.5, 0.5, 0.5],
                [0.5, 0.5, 0.5],
                &mut self.buf_nchw_256,
                Some(&mut self.buf_tgt_hwc_256),
                Some((
                    &inv_m_512,
                    [0.485, 0.456, 0.406],
                    [0.229, 0.224, 0.225],
                    &mut self.buf_nchw_512,
                    if enh_512 {
                        Some(&mut self.buf_tgt_hwc_512)
                    } else {
                        None
                    },
                )),
            )?;
            m_512_opt = Some((m_512, inv_m_512));
        } else {
            self.metal.warp_dual_nchw_uploaded(
                &inv_m_256,
                [0.5, 0.5, 0.5],
                [0.5, 0.5, 0.5],
                &mut self.buf_nchw_256,
                Some(&mut self.buf_tgt_hwc_256),
                None,
            )?;
        }
        let warp_ms = t1.elapsed().as_secs_f64() * 1000.0;

        // 2. Concurrent Apple Silicon execution: HyperSwap (M3 Max GPU) || BiSeNet-R18 (ANE)
        //    followed by optional CoreML Face Enhancer (GPEN-BFR-256 or GFPGAN 1.4 @ 512px)
        let t2 = Instant::now();
        let pose_emb = source_bank.query(&face);
        let eff_emb = self.effective_embedding(&pose_emb, cached_target_emb);
        let bn_slice = if run_semantic {
            Some(self.buf_nchw_512.as_slice())
        } else {
            None
        };
        let (raw_fake_hwc_256, raw_mask, bisenet_cls) = self.models.run_swap_and_parse_parallel(
            &eff_emb,
            &self.buf_nchw_256,
            bn_slice,
        )?;
        let enhanced_opt = self
            .models
            .run_enhancer(&raw_fake_hwc_256, self.cfg.enhancer_blend)?;
        let infer_ms = t2.elapsed().as_secs_f64() * 1000.0;

        // 3. Semantic mask fusion + skin-only CIE Lab statistics + Temporal EMA smoothing
        let t3 = Instant::now();
        let masks = build_masks(
            &raw_mask,
            bisenet_cls.as_deref(),
            256,
            self.cfg.mask_low,
            self.cfg.mask_high,
            self.cfg.mask_blur_sigma,
            self.cfg.protect_mouth,
            self.cfg.protect_glasses,
        );
        let (fake_for_lab, out_size): (&[f32], u32) = match enhanced_opt.as_ref() {
            Some((hwc, sz)) => (hwc.as_slice(), *sz),
            None => (raw_fake_hwc_256.as_slice(), 256),
        };
        // Compute Lab stats for src & tgt in a single pass over skin_mask with temporal EMA in live/video mode
        let src_rgb_256 = if out_size == 256 {
            fake_for_lab
        } else {
            &raw_fake_hwc_256
        };
        let ((raw_src_mean, raw_src_std), (raw_tgt_mean, raw_tgt_std)) =
            compute_masked_lab_stats_pair(src_rgb_256, &self.buf_tgt_hwc_256, &masks.skin_mask, 256);
        let (src_lab_mean, src_lab_std, tgt_lab_mean, tgt_lab_std, temporal_flash) =
            if dt_sec.is_some() {
                self.lab_ema
                    .smooth(raw_src_mean, raw_src_std, raw_tgt_mean, raw_tgt_std, 0.25)
            } else {
                (raw_src_mean, raw_src_std, raw_tgt_mean, raw_tgt_std, 0.0)
            };
        let mask_lab_ms = t3.elapsed().as_secs_f64() * 1000.0;

        // 4. Metal GPU: Split Luma/Chroma CIE Lab color transfer + edge-aware clarity/pores
        //    + 4-level Laplacian pyramid + bicubic composite + upper-neck/ear complexion harmonization
        let t4 = Instant::now();
        let _ = temporal_flash; // Already bypassed EMA lag in LabEmaState::smooth above; keep chroma_ratio constant so neutral-vs-flash differential never injects a step-function offset!
        let chroma_ratio =
            (1.0 - 0.85 * self.cfg.skin_tone_preserve.clamp(0.0, 1.0)).clamp(0.12, 1.0);
        let w_chroma = self.cfg.color_strength * chroma_ratio;
        let final_face_a = src_lab_mean[1] * (1.0 - w_chroma) + tgt_lab_mean[1] * w_chroma;
        let final_face_b = src_lab_mean[2] * (1.0 - w_chroma) + tgt_lab_mean[2] * w_chroma;
        let neck_pull = 0.90 * self.cfg.skin_tone_preserve.clamp(0.0, 1.0);
        let neck_delta_a = ((final_face_a - tgt_lab_mean[1]) * neck_pull).clamp(-12.0, 12.0);
        let neck_delta_b = ((final_face_b - tgt_lab_mean[2]) * neck_pull).clamp(-12.0, 12.0);

        if out_size == 512 {
            let (m_512, inv_m_512) = m_512_opt.unwrap_or_else(|| {
                let tmpl_512 = scale_template(&ARCFACE_128, 512);
                let m = estimate_similarity_2d(&face.kps, &tmpl_512);
                (m, invert_affine_2x3(&m))
            });
            let swap_mask_512 = upsample_mask_bilinear(&masks.swap_mask, 256, 512);
            let eye_prot_512 = upsample_mask_bilinear(&masks.eye_protect, 256, 512);
            let neck_mask_512 = upsample_mask_bilinear(&masks.neck_ear_mask, 256, 512);
            let (roi_x, roi_y, roi_w, roi_h) = crop_roi_in_frame(&inv_m_512, 512, w, h, 4);
            let params = BlendParams {
                crop_size: 512,
                inv_m: m_512,
                color_strength: self.cfg.color_strength,
                chroma_ratio,
                sharpen_strength: self.cfg.sharpen_strength * 0.65, // GFPGAN already restores crisp micro-edges
                pore_transfer: self.cfg.pore_transfer,
                use_laplacian: u32::from(self.cfg.use_laplacian),
                split_screen: u32::from(self.cfg.split_screen),
                src_lab_mean,
                src_lab_std,
                tgt_lab_mean,
                tgt_lab_std,
                neck_delta_a,
                neck_delta_b,
                roi_x,
                roi_y,
                roi_w,
                roi_h,
            };
            self.metal.blend_and_composite_uploaded(
                fake_for_lab,
                &self.buf_tgt_hwc_512,
                &swap_mask_512,
                &eye_prot_512,
                Some(&neck_mask_512),
                &params,
                frame_rgb,
                w,
                h,
            )?;
        } else {
            let (roi_x, roi_y, roi_w, roi_h) = crop_roi_in_frame(&inv_m_256, 256, w, h, 4);
            let eff_sharpen = if enhanced_opt.is_some() {
                self.cfg.sharpen_strength * 0.7
            } else {
                self.cfg.sharpen_strength
            };
            let params = BlendParams {
                crop_size: 256,
                inv_m: m_256,
                color_strength: self.cfg.color_strength,
                chroma_ratio,
                sharpen_strength: eff_sharpen,
                pore_transfer: self.cfg.pore_transfer,
                use_laplacian: u32::from(self.cfg.use_laplacian),
                split_screen: u32::from(self.cfg.split_screen),
                src_lab_mean,
                src_lab_std,
                tgt_lab_mean,
                tgt_lab_std,
                neck_delta_a,
                neck_delta_b,
                roi_x,
                roi_y,
                roi_w,
                roi_h,
            };
            self.metal.blend_and_composite_uploaded(
                fake_for_lab,
                &self.buf_tgt_hwc_256,
                &masks.swap_mask,
                &masks.eye_protect,
                Some(&masks.neck_ear_mask),
                &params,
                frame_rgb,
                w,
                h,
            )?;
        }
        let metal_blend_ms = t4.elapsed().as_secs_f64() * 1000.0;

        Ok(Some(StageTimings {
            det_ms,
            warp_ms,
            infer_ms,
            mask_lab_ms,
            metal_blend_ms,
            total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
        }))
    }

    pub fn swap_image(&mut self, source_path: &Path, target_path: &Path, output_path: &Path) -> Result<StageTimings> {
        let source_bank = self.load_source_bank(source_path)?;
        let img = image::open(target_path)
            .with_context(|| format!("Failed to open target image: {}", target_path.display()))?
            .to_rgb8();
        let (w, h) = img.dimensions();
        let mut raw = img.into_raw();

        let tgt_emb = if (self.cfg.id_weight - 0.5).abs() > 1e-3 {
            if let Some(tf) = self.models.detect_primary_face(&raw, w, h)? {
                Some(self.models.extract_embedding(&mut self.metal, &raw, w, h, &tf)?)
            } else {
                None
            }
        } else {
            None
        };

        let timings = self
            .process_frame_inplace(&source_bank, tgt_emb.as_ref(), &mut raw, w, h, None)?
            .context("No face detected in target image")?;

        let out_img: ImageBuffer<Rgb<u8>, Vec<u8>> =
            ImageBuffer::from_raw(w, h, raw).context("Invalid output image dimensions")?;
        if let Some(parent) = output_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        out_img.save(output_path)?;
        Ok(timings)
    }

    pub fn benchmark(&mut self, source_path: &Path, target_path: &Path, iters: usize) -> Result<()> {
        let source_bank = self.load_source_bank(source_path)?;
        let img = image::open(target_path)?.to_rgb8();
        let (w, h) = img.dimensions();
        let orig = img.into_raw();

        // Warmup
        for _ in 0..3 {
            let mut buf = orig.clone();
            let _ = self.process_frame_inplace(&source_bank, None, &mut buf, w, h, Some(1.0 / 30.0))?;
        }
        self.stabilizer.reset();

        let mut dets = Vec::with_capacity(iters);
        let mut warps = Vec::with_capacity(iters);
        let mut infers = Vec::with_capacity(iters);
        let mut masks = Vec::with_capacity(iters);
        let mut blends = Vec::with_capacity(iters);
        let mut totals = Vec::with_capacity(iters);

        for _ in 0..iters {
            let mut buf = orig.clone();
            if let Some(t) =
                self.process_frame_inplace(&source_bank, None, &mut buf, w, h, Some(1.0 / 30.0))?
            {
                dets.push(t.det_ms);
                warps.push(t.warp_ms);
                infers.push(t.infer_ms);
                masks.push(t.mask_lab_ms);
                blends.push(t.metal_blend_ms);
                totals.push(t.total_ms);
            }
        }

        if totals.is_empty() {
            bail!("No face detected in target image during benchmark");
        }
        let med = |mut v: Vec<f64>| -> f64 {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        let d = med(dets);
        let wa = med(warps);
        let inf = med(infers);
        let ma = med(masks);
        let bl = med(blends);
        let tot = med(totals);

        println!("=== silicon-face Benchmark ({w}x{h}, {iters} iters, Metal={}) ===", self.metal.device_name());
        println!("  SCRFD det_10g ({}):     {:6.2} ms", self.cfg.det_size, d);
        println!("  Metal warp_align:       {:6.2} ms", wa);
        println!("  GPU Swap || ANE Parse:  {:6.2} ms", inf);
        println!("  Mask + Skin Lab stats:  {:6.2} ms", ma);
        println!("  Metal Lab+Pyr+Composite:{:6.2} ms", bl);
        println!("  ----------------------------------------");
        println!("  TOTAL / frame (median): {:6.2} ms  ({:.1} FPS)", tot, 1000.0 / tot);
        Ok(())
    }

    /// Streaming zero-temp-file video swap via ffmpeg pipes.
    /// Uses `-noautorotate` + displaymatrix metadata preservation so rotated smartphone videos
    /// keep exact dimensions without frame shear, and cleans up child processes on error.
    pub fn swap_video(&mut self, source_path: &Path, target_video: &Path, output_video: &Path) -> Result<()> {
        let source_bank = self.load_source_bank(source_path)?;
        let _ = self.swap_video_with_bank(&source_bank, target_video, output_video)?;
        Ok(())
    }

    pub fn swap_video_with_bank(
        &mut self,
        source_bank: &PoseBank,
        target_video: &Path,
        output_video: &Path,
    ) -> Result<usize> {
        struct ChildGuard(Option<std::process::Child>);
        impl Drop for ChildGuard {
            fn drop(&mut self) {
                if let Some(mut c) = self.0.take() {
                    let _ = c.kill();
                    let _ = c.wait();
                }
            }
        }

        // Probe video dimensions, fps, and display-matrix rotation via ffprobe
        let probe = Command::new("ffprobe")
            .args([
                "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=width,height,avg_frame_rate,r_frame_rate:stream_tags=rotate:stream_side_data=rotation",
                "-of", "default=noprint_wrappers=1",
            ])
            .arg(target_video)
            .output()
            .context("Failed to execute ffprobe")?;
        if !probe.status.success() {
            bail!("ffprobe failed: {}", String::from_utf8_lossy(&probe.stderr));
        }
        let info = String::from_utf8_lossy(&probe.stdout);
        let (w, h, fps_str, fps) = parse_ffprobe_video_meta(&info)?;
        let dt = 1.0 / fps;

        if let Some(parent) = output_video.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }

        // Decode upright (let FFmpeg apply display-matrix autorotate so portrait phone clips
        // feed upright faces to SCRFD) and normalize VFR inputs via `-vf fps=<fps_str>` so
        // audio & video stay tightly synchronized throughout the output clip.
        let vf_fps = format!("fps={fps_str}");
        let mut reader = ChildGuard(Some(
            Command::new("ffmpeg")
                .args(["-v", "error", "-i"])
                .arg(target_video)
                .args(["-vf", &vf_fps, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
                .stdout(Stdio::piped())
                .spawn()
                .context("Failed to spawn ffmpeg reader")?,
        ));

        let size_arg = format!("{w}x{h}");
        let mut writer = ChildGuard(Some(
            Command::new("ffmpeg")
                .args([
                    "-y", "-v", "error",
                    "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", &size_arg, "-r", &fps_str,
                    "-i", "-",
                    "-i",
                ])
                .arg(target_video)
                .args([
                    "-map", "0:v:0",
                    "-map", "1:a?",
                    "-metadata:s:v:0", "rotate=0",
                    "-c:v", "h264_videotoolbox",
                    "-b:v", "8M",
                    "-pix_fmt", "yuv420p",
                    "-colorspace", "bt709",
                    "-color_primaries", "bt709",
                    "-color_trc", "bt709",
                    "-movflags", "+faststart",
                    "-c:a", "copy",
                    "-shortest",
                ])
                .arg(output_video)
                .stdin(Stdio::piped())
                .spawn()
                .context("Failed to spawn ffmpeg writer (VideoToolbox H.264)")?,
        ));

        let mut stdout = reader.0.as_mut().unwrap().stdout.take().unwrap();
        let mut stdin = writer.0.as_mut().unwrap().stdin.take().unwrap();
        let frame_bytes = (w as usize)
            .checked_mul(h as usize)
            .and_then(|v| v.checked_mul(3))
            .context("Video frame size overflow")?;
        let mut buf = vec![0_u8; frame_bytes];
        let mut frames = 0_usize;
        let mut tgt_emb: Option<[f32; 512]> = None;
        self.stabilizer.reset();

        let t_start = Instant::now();
        loop {
            match stdout.read_exact(&mut buf) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(e.into()),
            }
            // Lazily acquire target embedding on first visible face (handles fade-in / title cards)
            if tgt_emb.is_none() && (self.cfg.id_weight - 0.5).abs() > 1e-3 {
                if let Some(tf) = self.models.detect_primary_face(&buf, w, h)? {
                    tgt_emb = Some(self.models.extract_embedding(&mut self.metal, &buf, w, h, &tf)?);
                }
            }
            let _ = self.process_frame_inplace(
                &source_bank,
                tgt_emb.as_ref(),
                &mut buf,
                w,
                h,
                Some(dt),
            )?;
            stdin.write_all(&buf)?;
            frames += 1;
        }
        drop(stdin);
        let r_status = reader.0.take().unwrap().wait()?;
        let w_status = writer.0.take().unwrap().wait()?;
        if !r_status.success() {
            bail!("ffmpeg reader exited with status {r_status}");
        }
        if !w_status.success() {
            bail!("ffmpeg encoder exited with status {w_status}");
        }
        anyhow::ensure!(frames > 0, "ffmpeg reader produced 0 frames");
        let elapsed = t_start.elapsed().as_secs_f64();
        println!(
            "[silicon-face] Video done: {frames} frames ({w}x{h} @ {fps:.1}fps) in {:.2}s => {:.2} FPS avg -> {}",
            elapsed,
            frames as f64 / elapsed.max(1e-6),
            output_video.display()
        );
        Ok(frames)
    }

    /// Native macOS AVFoundation webcam + Metal/AppKit real-time live preview.
    pub fn run_live(
        &mut self,
        source_path: &Path,
        camera_idx: i32,
        req_w: u32,
        req_h: u32,
        virtual_cam: bool,
    ) -> Result<()> {
        let source_bank = self.load_source_bank(source_path)?;
        let mut cam = MacCamera::open(camera_idx, req_w, req_h, 60)?;
        let mut vcam = if virtual_cam {
            Some(crate::metal::MacVirtualCamera::open(req_w, req_h)?)
        } else {
            None
        };
        let mut win = MacWindow::new("Silicon-Face Live (Metal + CoreML)", req_w.min(1280), req_h.min(720))?;

        eprintln!("[silicon-face] Live hotkeys: [B] Laplacian/Alpha | [C] Color | [H] Sharpen | [M] BiSeNet | [O] One-Euro | [S] Split | [Space] Pause | [Q/Esc] Quit");

        let mut frame_buf = vec![0_u8; 1920 * 1080 * 3];
        let mut tgt_emb: Option<[f32; 512]> = None;
        let mut paused = false;
        let mut last_t = Instant::now();
        let mut fps_t = Instant::now();
        let mut fps_frames = 0_u32;

        while win.is_open() {
            loop {
                match win.poll_key() {
                    LiveKey::None => break,
                    LiveKey::Quit => return Ok(()),
                    LiveKey::ToggleLaplacian => self.cfg.use_laplacian = !self.cfg.use_laplacian,
                    LiveKey::ToggleColor => {
                        self.cfg.color_strength = if self.cfg.color_strength > 0.1 { 0.0 } else { 0.85 };
                    }
                    LiveKey::ToggleSharpen => {
                        self.cfg.sharpen_strength = if self.cfg.sharpen_strength > 0.1 { 0.0 } else { 0.55 };
                    }
                    LiveKey::ToggleSemantic => self.cfg.use_semantic_mask = !self.cfg.use_semantic_mask,
                    LiveKey::ToggleStabilize => {
                        self.cfg.use_one_euro = !self.cfg.use_one_euro;
                        self.stabilizer.reset();
                    }
                    LiveKey::ToggleSplit => self.cfg.split_screen = !self.cfg.split_screen,
                    LiveKey::TogglePause => paused = !paused,
                }
            }

            if paused {
                std::thread::sleep(std::time::Duration::from_millis(16));
                continue;
            }

            let Some((w, h)) = cam.grab_rgb(&mut frame_buf, 50) else {
                continue;
            };
            let now = Instant::now();
            let dt = (now - last_t).as_secs_f32().clamp(1.0 / 120.0, 0.2);
            last_t = now;

            let slice = &mut frame_buf[..(w as usize * h as usize * 3)];
            if tgt_emb.is_none() && (self.cfg.id_weight - 0.5).abs() > 1e-3 {
                if let Some(tf) = self.models.detect_primary_face(slice, w, h)? {
                    tgt_emb = Some(self.models.extract_embedding(&mut self.metal, slice, w, h, &tf)?);
                }
            }
            let timing = self.process_frame_inplace(&source_bank, tgt_emb.as_ref(), slice, w, h, Some(dt))?;
            if let Some(vc) = vcam.as_mut() {
                vc.send_rgb(slice, w, h);
            }
            win.present_rgb(slice, w, h);

            fps_frames += 1;
            let elapsed = fps_t.elapsed().as_secs_f64();
            if elapsed >= 0.5 {
                let fps = fps_frames as f64 / elapsed;
                let ms = timing.map(|t| t.total_ms).unwrap_or(0.0);
                let title = format!(
                    "Silicon-Face | {:.1} FPS ({:.1}ms) | {} | {} | {} | {}",
                    fps,
                    ms,
                    if self.cfg.use_laplacian { "LapPyr" } else { "Alpha" },
                    if self.cfg.color_strength > 0.1 { "LabColor" } else { "NoColor" },
                    if self.cfg.use_semantic_mask { "BiSeNet" } else { "FastMask" },
                    if self.cfg.split_screen { "SPLIT" } else { "FULL" },
                );
                win.set_title(&title);
                fps_t = Instant::now();
                fps_frames = 0;
            }
        }
        Ok(())
    }
}

/// Parse `ffprobe -of default=noprint_wrappers=1` stream metadata, swapping `(w, h)` when
/// display-matrix or tag rotation is ±90° / ±270° (matching FFmpeg's upright autorotate output)
/// and preferring `avg_frame_rate` over `r_frame_rate` for VFR phone recordings.
fn parse_ffprobe_video_meta(info: &str) -> Result<(u32, u32, String, f32)> {
    let mut raw_w: Option<u32> = None;
    let mut raw_h: Option<u32> = None;
    let mut avg_fps: Option<String> = None;
    let mut r_fps: Option<String> = None;
    let mut rotation: i32 = 0;

    for line in info.lines() {
        let Some((k, v)) = line.trim().split_once('=') else { continue };
        let v = v.trim();
        match k {
            "width" => {
                if raw_w.is_none() {
                    raw_w = v.parse().ok();
                }
            }
            "height" => {
                if raw_h.is_none() {
                    raw_h = v.parse().ok();
                }
            }
            "avg_frame_rate" => {
                if avg_fps.is_none() {
                    avg_fps = Some(v.to_string());
                }
            }
            "r_frame_rate" => {
                if r_fps.is_none() {
                    r_fps = Some(v.to_string());
                }
            }
            "rotation" | "TAG:rotate" => {
                if let Ok(deg) = v.parse::<f32>() {
                    rotation = deg.round() as i32;
                }
            }
            _ => {}
        }
    }

    let raw_w = raw_w.context("ffprobe output missing video width")?;
    let raw_h = raw_h.context("ffprobe output missing video height")?;
    anyhow::ensure!(raw_w > 0 && raw_h > 0, "Invalid video dimensions {raw_w}x{raw_h}");

    let rotated_90 = (rotation.abs() % 180) == 90;
    let (w, h) = if rotated_90 { (raw_h, raw_w) } else { (raw_w, raw_h) };

    let parse_fps = |s: &str| -> Option<(String, f32)> {
        let val = if let Some((num, den)) = s.split_once('/') {
            let n: f32 = num.parse().ok()?;
            let d: f32 = den.parse().ok()?;
            if d <= 0.0 {
                return None;
            }
            n / d
        } else {
            s.parse().ok()?
        };
        if val.is_finite() && val > 0.5 && val <= 240.0 {
            Some((s.to_string(), val))
        } else {
            None
        }
    };
    let (fps_str, fps) = avg_fps
        .as_deref()
        .and_then(parse_fps)
        .or_else(|| r_fps.as_deref().and_then(parse_fps))
        .unwrap_or_else(|| ("30".to_string(), 30.0));

    Ok((w, h, fps_str, fps))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_ffprobe_swaps_dims_for_portrait_rotation_and_prefers_avg_vfr() {
        // iPhone portrait VFR clip: stored 1920x1080 with rotation=-90, r_frame_rate=600/1 (bogus), avg=30000/1001
        let sample = "\
width=1920
height=1080
r_frame_rate=600/1
avg_frame_rate=30000/1001
rotation=-90
";
        let (w, h, fps_str, fps) = parse_ffprobe_video_meta(sample).unwrap();
        assert_eq!((w, h), (1080, 1920));
        assert_eq!(fps_str, "30000/1001");
        assert!((fps - 29.97).abs() < 0.01);
    }

    #[test]
    fn parse_ffprobe_keeps_dims_for_landscape_and_180_rotation() {
        let sample = "\
width=1280
height=720
avg_frame_rate=0/0
r_frame_rate=25/1
TAG:rotate=180
";
        let (w, h, fps_str, fps) = parse_ffprobe_video_meta(sample).unwrap();
        assert_eq!((w, h), (1280, 720));
        assert_eq!(fps_str, "25/1");
        assert!((fps - 25.0).abs() < 1e-4);
    }
}
