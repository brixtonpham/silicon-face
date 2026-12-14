use crate::gui::helpers::{StudioPalette, encoded_bytes_to_render_image, lucide_icon};
use crate::gui::learn_stage::LearnChapter;
use crate::gui::modes::{kyc_gate_principle, render_kyc_step_principle_card};
use crate::gui::StudioApp;
use crate::pipeline::LivePoseTelemetry;
use gpui_kit::assets::IconName as LucideIcon;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum KycPhase {
    Idle,
    Center,
    ProximityFar,
    ProximityNear,
    Left,
    Right,
    Up,
    Down,
    ReturnCenter,
    Flash,
    Evaluating,
    Verdict,
}

impl KycPhase {
    /// Stepper rank aligned with the 6-step KYC v2 bar:
    /// 0: Quality & Center, 1: 3D Proximity, 2: Random Poses, 3: 3D Flash, 4: Analyze, 5: Verdict
    pub fn step_rank(self) -> usize {
        match self {
            Self::Idle | Self::Center => 0,
            Self::ProximityFar | Self::ProximityNear => 1,
            Self::Left | Self::Right | Self::Up | Self::Down => 2,
            Self::ReturnCenter | Self::Flash => 3,
            Self::Evaluating => 4,
            Self::Verdict => 5,
        }
    }

    pub fn is_guided_pose(self) -> bool {
        matches!(
            self,
            Self::Center
                | Self::ProximityFar
                | Self::ProximityNear
                | Self::Left
                | Self::Right
                | Self::Up
                | Self::Down
                | Self::ReturnCenter
        )
    }

    pub fn is_running(self) -> bool {
        self.is_guided_pose() || matches!(self, Self::Flash | Self::Evaluating)
    }

    pub fn prompt_copy(self) -> (&'static str, &'static str) {
        match self {
            Self::Idle => (
                "ISO 30107-3 & 29794-5 Anti-Deepfake Detection",
                "Quality baseline → 3D Proximity → Randomized Pose Sectors → 5-Color 3D Flash → 9-Gate Scoring.",
            ),
            Self::Center => (
                "Center your face · Neutral expression",
                "Look straight ahead inside the oval — eyes open, mouth closed, even lighting.",
            ),
            Self::ProximityFar => (
                "Move slightly back",
                "Step back gently until your face fits comfortably inside the guide ring.",
            ),
            Self::ProximityNear => (
                "Move closer to the camera",
                "Lean forward smoothly to verify 3D pinhole perspective depth.",
            ),
            Self::Left => (
                "Turn your head gently LEFT",
                "Follow the highlighted left arc until it locks emerald green.",
            ),
            Self::Right => (
                "Turn your head gently RIGHT",
                "Follow the highlighted right arc until it locks emerald green.",
            ),
            Self::Up => (
                "Tilt your chin slightly UP",
                "Follow the highlighted top arc until it locks emerald green.",
            ),
            Self::Down => (
                "Tilt your chin slightly DOWN",
                "Follow the highlighted bottom arc until it locks emerald green.",
            ),
            Self::ReturnCenter => (
                "Return to center",
                "Face forward to start the randomized 5-Color 3D Reflectance Flash.",
            ),
            Self::Flash => (
                "Hold still — 3D Color Flash",
                "Measuring NDSS 2018 RGB skin reflection timing & 3D Lambertian spread.",
            ),
            Self::Evaluating => (
                "Running 9-Gate Biometric & Forensic Scoring",
                "ISO FIQA · Sensor IAD · 3D Proximity · Random Challenge · PAD+Moiré · ViT+NPR · Dual ID…",
            ),
            Self::Verdict => ("Biometric Verdict", ""),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct KycGateSummary {
    pub id: String,
    pub title: String,
    pub score: f64,
    pub max: f64,
    pub status: String,
    pub summary: String,
    pub detail: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct KycPoseScore {
    pub key: String,
    pub label: String,
    pub detected: bool,
    pub arcface: f64,
    pub adaface: f64,
    pub df_real_pct: f64,
    pub yaw_deg: f64,
    pub pitch_deg: f64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct KycMetricsSummary {
    pub arcface: f64,
    pub adaface: f64,
    pub pad_live_pct: f64,
    pub df_real_pct: f64,
    pub pred_age: f64,
    pub ref_age: f64,
}

#[derive(Clone, Debug)]
pub struct KycVerdictSummary {
    pub mode: String,
    pub decision: String,
    pub verdict_label: String,
    pub risk_tier: String,
    pub recommended_action: String,
    pub score: f64,
    pub elapsed_ms: f64,
    pub frames_evaluated: usize,
    pub head_turn_span_deg: f64,
    pub saved_dataset_dir: Option<String>,
    pub flags: Vec<String>,
    pub gates: Vec<KycGateSummary>,
    pub pose_scores: Vec<KycPoseScore>,
    pub metrics: KycMetricsSummary,
}

#[derive(Clone)]
pub struct KycPhotoCard {
    pub key: String,
    pub label: String,
    pub image: Arc<RenderImage>,
    pub pose_score: Option<KycPoseScore>,
}

pub struct KycStageState {
    pub phase: KycPhase,
    pub flash_rgb: Option<[u8; 3]>,
    pub flash_idx: usize,
    pub hold_progress: f32,
    pub celebration: Option<(String, String)>,
    pub progress_msg: String,
    /// Tracks which of [Left, Right, Up, Down] have been locked in the current randomized run.
    pub done_quadrants: [bool; 4],
    pub challenge_sequence_label: String,
    pub target_far_scale: f32,
    pub target_near_scale: f32,
    pub analyze_elapsed_ms: u64,
    pub analyze_step: usize,
    pub analyze_has_active: bool,
    pub cancel_flag: Option<Arc<AtomicBool>>,
    /// Live captured pose thumbnails populated step-by-step during guided KYC.
    pub live_captures: Vec<KycPhotoCard>,
    /// Reference + captured output thumbnails shown on the Verdict screen (VRAM-dropped on replace).
    pub verdict_photos: Vec<KycPhotoCard>,
    /// Optional manually inspected step pill (0..=5) for the Step Principle panel; None tracks live phase.
    pub inspected_step: Option<usize>,
    pub latest: Option<KycVerdictSummary>,
    pub history: Vec<KycVerdictSummary>,
}

impl Default for KycStageState {
    fn default() -> Self {
        Self {
            phase: KycPhase::Idle,
            flash_rgb: None,
            flash_idx: 0,
            hold_progress: 0.0,
            celebration: None,
            progress_msg: String::new(),
            done_quadrants: [false; 4],
            challenge_sequence_label: String::new(),
            target_far_scale: 0.42,
            target_near_scale: 0.50,
            analyze_elapsed_ms: 0,
            analyze_step: 0,
            analyze_has_active: false,
            cancel_flag: None,
            live_captures: Vec::new(),
            verdict_photos: Vec::new(),
            inspected_step: None,
            latest: None,
            history: Vec::new(),
        }
    }
}

const EVAL_ALGORITHMS: [(&str, &str, &str); 9] = [
    ("FIQA", "ISO 29794-5 Quality & Compliance", "Lighting L* · L/R shadow asym · glare · EAR/MAR · occlusion"),
    ("L1 IAD", "Sensor Metadata, Cadence & Velocity", "Hardware sensor traits · zero-diff replay · cluster velocity"),
    ("L2b 3D", "3D Proximity & Pinhole Perspective", "Near/far nose-cheek foreshortening & 1k3d68 Z-relief"),
    ("L2d", "Randomized Pose Challenge & Cadence", "Server-verified shuffled turn order & angular attainment"),
    ("L2a", "3D Color Flash Lambertian Depth", "NDSS 2018 randomized 5-color RGB correlation & 3D spread"),
    ("L2c PAD", "Multi-Scale Passive PAD + FFT Moiré", "MiniFASNetV2 2.7x+4.0x context & 2D FFT screen-grid peaks"),
    ("L2c ViT", "Anti-Deepfake ViT + NPR Forensics", "Deep-Fake-Detector-v2 + CVPR-24 NPR face/neck seam residual"),
    ("L3 ID", "Dual 1:1 Identity (ArcFace + AdaFace)", "Independent 512-D cosine match across captured angles"),
    ("FISWG", "Demographics, Ocular, Skin & Jaw Seam", "Age/Gender · Iris -b* · eyelid Δb* · 33-pt contour · neck ΔLab"),
];

const FLASH_PALETTE: [[u8; 3]; 6] = [
    [255, 10, 10],  // Saturated Red
    [10, 255, 30],  // Saturated Green
    [15, 65, 255],  // Saturated Blue
    [0, 245, 255],  // Saturated Cyan
    [255, 15, 235], // Saturated Magenta
    [255, 240, 10], // Saturated Yellow
];

fn next_flash_sequence() -> [[u8; 3]; 5] {
    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as usize)
        .unwrap_or(7);
    let mut seq = [[0_u8; 3]; 5];
    for (i, slot) in seq.iter_mut().enumerate() {
        *slot = FLASH_PALETTE[(seed + i * 2 + (seed % 3)) % FLASH_PALETTE.len()];
    }
    seq
}

/// Generate a fresh randomized permutation of `[Left, Right, Up, Down]` so pre-recorded fixed-order
/// head-turn videos cannot replay across sessions.
pub fn next_random_pose_challenge(seed: u64) -> [KycPhase; 4] {
    let mut arr = [KycPhase::Left, KycPhase::Right, KycPhase::Up, KycPhase::Down];
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    for i in (1..arr.len()).rev() {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let j = ((s >> 33) as usize) % (i + 1);
        arr.swap(i, j);
    }
    arr
}

const POSE_ORDER: [(&str, &str); 5] = [
    ("center", "Center"),
    ("left", "Left"),
    ("right", "Right"),
    ("up", "Up"),
    ("down", "Down"),
];

pub fn pose_label(key: &str) -> String {
    for (k, label) in POSE_ORDER {
        if k == key {
            return label.to_string();
        }
    }
    match key {
        "reference" => "Reference".into(),
        "captured" => "Captured".into(),
        "zoom_near" => "3D Near".into(),
        "zoom_far" => "3D Far".into(),
        other => other.to_string(),
    }
}

pub fn phase_pose_key(phase: KycPhase) -> &'static str {
    match phase {
        KycPhase::Center => "center",
        KycPhase::Left => "left",
        KycPhase::Right => "right",
        KycPhase::Up => "up",
        KycPhase::Down => "down",
        _ => "neutral",
    }
}

/// Exact directional & proximity hold predicates matching `LivePoseTelemetry`.
pub fn pose_matches_center(p: &LivePoseTelemetry) -> bool {
    p.face_detected
        && p.yaw.abs() <= 0.20
        && p.pitch.abs() <= 0.26
        && (p.cx - 0.50).abs() <= 0.14
        && (p.cy - 0.49).abs() <= 0.13
        && p.face_scale >= 0.18
}

pub fn pose_matches_proximity_far(p: &LivePoseTelemetry, max_far_scale: f32) -> bool {
    p.face_detected
        && p.yaw.abs() <= 0.24
        && p.pitch.abs() <= 0.28
        && (p.cx - 0.50).abs() <= 0.18
        && (p.cy - 0.49).abs() <= 0.16
        && p.face_scale >= 0.14
        && p.face_scale <= max_far_scale
}

pub fn pose_matches_proximity_near(p: &LivePoseTelemetry, min_near_scale: f32) -> bool {
    p.face_detected
        && p.yaw.abs() <= 0.24
        && p.pitch.abs() <= 0.28
        && (p.cx - 0.50).abs() <= 0.18
        && (p.cy - 0.49).abs() <= 0.16
        && p.face_scale >= min_near_scale
}

pub fn pose_matches_left(p: &LivePoseTelemetry) -> bool {
    p.face_detected && p.yaw >= 0.42
}

pub fn pose_matches_right(p: &LivePoseTelemetry) -> bool {
    p.face_detected && p.yaw <= -0.42
}

pub fn pose_matches_up(p: &LivePoseTelemetry) -> bool {
    p.face_detected && p.pitch <= -0.18
}

pub fn pose_matches_down(p: &LivePoseTelemetry) -> bool {
    p.face_detected && p.pitch >= 0.20
}

pub fn pose_matches_return_center(p: &LivePoseTelemetry) -> bool {
    p.face_detected
        && p.yaw.abs() <= 0.22
        && p.pitch.abs() <= 0.28
        && (p.cx - 0.50).abs() <= 0.16
        && (p.cy - 0.49).abs() <= 0.15
}

/// Compute ergonomic Far & Near scale targets from the captured Center baseline so
/// users seated at normal MacBook desk distance (face_scale 0.40–0.62) can complete
/// a real >= 18% 3D pinhole zoom sweep comfortably without standing behind their chair.
pub fn compute_proximity_targets(center_scale: f32) -> (f32, f32) {
    let target_far = if center_scale <= 0.36 {
        (center_scale + 0.03).min(0.38)
    } else {
        (center_scale * 0.84).clamp(0.26, 0.48)
    };
    let target_near = (target_far * 1.18).clamp(0.33, 0.68);
    (target_far, target_near)
}

pub fn pose_matches_phase(
    phase: KycPhase,
    p: &LivePoseTelemetry,
    target_far_scale: f32,
    target_near_scale: f32,
) -> bool {
    match phase {
        KycPhase::Center => pose_matches_center(p),
        KycPhase::ProximityFar => pose_matches_proximity_far(p, target_far_scale),
        KycPhase::ProximityNear => pose_matches_proximity_near(p, target_near_scale),
        KycPhase::Left => pose_matches_left(p),
        KycPhase::Right => pose_matches_right(p),
        KycPhase::Up => pose_matches_up(p),
        KycPhase::Down => pose_matches_down(p),
        KycPhase::ReturnCenter => pose_matches_return_center(p),
        _ => false,
    }
}

/// Pure hold-progress accumulator: increments while on-target, decays 1.4× faster when off-target.
pub fn advance_hold_ms(held_ms: f32, dt_ms: f32, matched: bool, required_ms: f32) -> (f32, f32) {
    let next = if matched {
        (held_ms + dt_ms).min(required_ms)
    } else {
        (held_ms - dt_ms * 1.4).max(0.0)
    };
    let progress = if required_ms > 0.0 {
        (next / required_ms).clamp(0.0, 1.0)
    } else {
        1.0
    };
    (next, progress)
}

/// Parse the JSON payload returned by `verify_suite/kyc_worker.py` (v2 9-gate + risk-tier schema).
pub fn parse_kyc_verdict(mode_label: &str, v: &serde_json::Value) -> KycVerdictSummary {
    let decision = v
        .get("decision")
        .and_then(|x| x.as_str())
        .unwrap_or("UNKNOWN")
        .to_string();
    let verdict_label = v
        .get("verdict_label")
        .and_then(|x| x.as_str())
        .unwrap_or(&decision)
        .to_string();
    let risk_tier = v
        .get("risk_tier")
        .and_then(|x| x.as_str())
        .unwrap_or(match decision.as_str() {
            "PASS" => "LOW",
            "REVIEW" => "MEDIUM",
            _ => "HIGH",
        })
        .to_string();
    let recommended_action = v
        .get("recommended_action")
        .and_then(|x| x.as_str())
        .unwrap_or(match decision.as_str() {
            "PASS" => "APPROVE",
            "REVIEW" => "MANUAL_REVIEW",
            _ => "REJECT",
        })
        .to_string();
    let score = v
        .get("score")
        .or_else(|| v.get("overall_score"))
        .and_then(|x| x.as_f64())
        .unwrap_or(0.0);
    let elapsed_ms = v.get("elapsed_ms").and_then(|x| x.as_f64()).unwrap_or(0.0);
    let frames_evaluated = v
        .get("frames_evaluated")
        .and_then(|x| x.as_u64())
        .unwrap_or(0) as usize;
    let head_turn_span_deg = v
        .get("head_turn_span_deg")
        .and_then(|x| x.as_f64())
        .unwrap_or(0.0);
    let saved_dataset_dir = v
        .get("saved_dataset_dir")
        .and_then(|x| x.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string());
    let flags: Vec<String> = v
        .get("flags")
        .and_then(|x| x.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();

    let mut gates = Vec::new();
    if let Some(arr) = v.get("gates").and_then(|x| x.as_array()) {
        for g in arr {
            let id = g.get("id").and_then(|x| x.as_str()).unwrap_or("").to_string();
            let title = g
                .get("title")
                .or_else(|| g.get("name"))
                .and_then(|x| x.as_str())
                .unwrap_or("Check")
                .to_string();
            let g_score = g.get("score").and_then(|x| x.as_f64()).unwrap_or(0.0);
            let g_max = g.get("max").and_then(|x| x.as_f64()).unwrap_or(0.0);
            let status = g.get("status").and_then(|x| x.as_str()).unwrap_or("INFO").to_string();
            let summary = g.get("summary").and_then(|x| x.as_str()).unwrap_or("").to_string();
            let detail = g.get("detail").and_then(|x| x.as_str()).unwrap_or("").to_string();
            gates.push(KycGateSummary {
                id,
                title,
                score: g_score,
                max: g_max,
                status,
                summary,
                detail,
            });
        }
    }

    let mut pose_scores = Vec::new();
    if let Some(ps_obj) = v.get("pose_scores").and_then(|x| x.as_object()) {
        for (key, label) in POSE_ORDER {
            if let Some(item) = ps_obj.get(key) {
                pose_scores.push(KycPoseScore {
                    key: key.to_string(),
                    label: label.to_string(),
                    detected: item.get("detected").and_then(|x| x.as_bool()).unwrap_or(false),
                    arcface: item.get("arcface").and_then(|x| x.as_f64()).unwrap_or(0.0),
                    adaface: item.get("adaface").and_then(|x| x.as_f64()).unwrap_or(0.0),
                    df_real_pct: item.get("df_real_pct").and_then(|x| x.as_f64()).unwrap_or(0.0),
                    yaw_deg: item.get("yaw_deg").and_then(|x| x.as_f64()).unwrap_or(0.0),
                    pitch_deg: item.get("pitch_deg").and_then(|x| x.as_f64()).unwrap_or(0.0),
                });
            }
        }
    }

    let metrics = if let Some(m) = v.get("metrics") {
        KycMetricsSummary {
            arcface: m.get("arcface").and_then(|x| x.as_f64()).unwrap_or(0.0),
            adaface: m.get("adaface").and_then(|x| x.as_f64()).unwrap_or(0.0),
            pad_live_pct: m.get("pad_live_pct").and_then(|x| x.as_f64()).unwrap_or(0.0),
            df_real_pct: m.get("df_real_pct").and_then(|x| x.as_f64()).unwrap_or(0.0),
            pred_age: m.get("pred_age").and_then(|x| x.as_f64()).unwrap_or(0.0),
            ref_age: m.get("ref_age").and_then(|x| x.as_f64()).unwrap_or(0.0),
        }
    } else {
        KycMetricsSummary::default()
    };

    KycVerdictSummary {
        mode: mode_label.to_string(),
        decision,
        verdict_label,
        risk_tier,
        recommended_action,
        score,
        elapsed_ms,
        frames_evaluated,
        head_turn_span_deg,
        saved_dataset_dir,
        flags,
        gates,
        pose_scores,
        metrics,
    }
}

fn build_verdict_photo_cards(
    ref_jpeg: Option<&[u8]>,
    captured: &[(String, Vec<u8>)],
    pose_scores: &[KycPoseScore],
) -> Vec<KycPhotoCard> {
    let mut cards = Vec::new();
    if let Some(rj) = ref_jpeg {
        if let Some(img) = encoded_bytes_to_render_image(rj) {
            cards.push(KycPhotoCard {
                key: "reference".into(),
                label: "Reference".into(),
                image: img,
                pose_score: None,
            });
        }
    }
    for (k, bytes) in captured {
        if let Some(img) = encoded_bytes_to_render_image(bytes) {
            let ps = pose_scores.iter().find(|p| p.key == *k).cloned();
            cards.push(KycPhotoCard {
                key: k.clone(),
                label: pose_label(k),
                image: img,
                pose_score: ps,
            });
        }
    }
    cards
}

impl StudioApp {
    fn drop_kyc_live_captures(&mut self, window: &mut Window) {
        for card in self.kyc.live_captures.drain(..) {
            let _ = window.drop_image(card.image);
        }
    }

    fn replace_kyc_verdict_photos(&mut self, next: Vec<KycPhotoCard>, window: &mut Window) {
        let old = std::mem::replace(&mut self.kyc.verdict_photos, next);
        for card in old {
            let _ = window.drop_image(card.image);
        }
    }

    pub fn cancel_kyc(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(flag) = self.kyc.cancel_flag.take() {
            flag.store(true, Ordering::SeqCst);
        }
        self.kyc.flash_rgb = None;
        self.kyc.hold_progress = 0.0;
        self.kyc.celebration = None;
        self.kyc.done_quadrants = [false; 4];
        self.kyc.progress_msg.clear();
        self.kyc.phase = KycPhase::Idle;
        self.drop_kyc_live_captures(window);
        cx.notify();
    }

    /// Open native macOS file picker to run static photo KYC on a user-selected portrait.
    pub fn pick_and_run_photo_kyc(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.kyc.phase.is_running() {
            return;
        }
        let paths_rx = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Select Portrait Photo for Static Detection".into()),
        });
        cx.spawn_in(window, async move |weak, cx| {
            let Ok(Ok(Some(paths))) = paths_rx.await else {
                return;
            };
            let Some(path) = paths.into_iter().next() else {
                return;
            };
            let label = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("Chosen Photo")
                .to_string();
            let Ok(bytes) = std::fs::read(&path) else {
                let _ = weak.update_in(cx, |this, _, cx| {
                    this.show_toast("Failed reading selected image.".into(), true);
                    cx.notify();
                });
                return;
            };
            let _ = weak.update_in(cx, |this, window, cx| {
                this.run_static_kyc_bytes(bytes, label, window, cx);
            });
        })
        .detach();
    }

    /// Run a 1-click defensive KYC check against the bundled sample target photo.
    pub fn run_static_kyc_sample(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.kyc.phase.is_running() {
            return;
        }
        let Some(target_sample) = self.state.samples.iter().find(|s| s.kind == "target").cloned() else {
            self.show_toast("No target sample found — use Choose Photo… for static detection.".into(), true);
            cx.notify();
            return;
        };
        let Ok(bytes) = std::fs::read(&target_sample.path) else {
            self.show_toast("Failed reading target sample.".into(), true);
            cx.notify();
            return;
        };
        self.run_static_kyc_bytes(bytes, target_sample.name, window, cx);
    }

    /// Evaluate an already-swapped JPEG from 1-Shot Photo Studio directly through the 9-gate
    /// defensive KYC suite without running the face swapper a second time.
    pub fn run_static_kyc_prebuilt_jpeg(
        &mut self,
        swapped_jpg: Vec<u8>,
        sample_label: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.kyc.phase.is_running() {
            return;
        }
        if self.status.source_views.is_empty() {
            self.show_toast("Load an Active Identity in the left panel first.".into(), true);
            cx.notify();
            return;
        }
        self.kyc.inspected_step = None;
        self.drop_kyc_live_captures(window);
        let cancel = Arc::new(AtomicBool::new(false));
        self.kyc.cancel_flag = Some(cancel.clone());
        self.kyc.phase = KycPhase::Evaluating;
        self.kyc.hold_progress = 1.0;
        self.kyc.celebration = None;
        self.kyc.analyze_elapsed_ms = 0;
        self.kyc.analyze_step = 0;
        self.kyc.analyze_has_active = false;
        self.kyc.progress_msg = format!("Auditing 1-Shot photo '{sample_label}' across 9-gate defensive suite…");
        cx.notify();

        let state = self.state.clone();
        cx.spawn_in(window, async move |weak, cx| {
            let eval_done = Arc::new(AtomicBool::new(false));
            let eval_t0 = Instant::now();
            let done_bg = eval_done.clone();
            let worker_task = cx.background_executor().spawn(async move {
                let ref_thumb = state.primary_source_thumb_jpeg();
                let res = (|| -> anyhow::Result<(KycVerdictSummary, Vec<KycPhotoCard>)> {
                    let json = state.run_prebuilt_photo_kyc(&swapped_jpg)?;
                    let summary = parse_kyc_verdict("1-Shot Photo Audit", &json);
                    let cards = build_verdict_photo_cards(
                        ref_thumb.as_deref(),
                        &[("captured".to_string(), swapped_jpg)],
                        &summary.pose_scores,
                    );
                    Ok((summary, cards))
                })();
                done_bg.store(true, Ordering::SeqCst);
                res
            });

            let mut cur_step: usize = 0;
            while !eval_done.load(Ordering::Acquire) || cur_step < EVAL_ALGORITHMS.len() {
                if cancel.load(Ordering::Relaxed) {
                    return;
                }
                let el_ms = eval_t0.elapsed().as_millis() as u64;
                if eval_done.load(Ordering::Acquire) {
                    cur_step = (cur_step + 1).min(EVAL_ALGORITHMS.len());
                } else {
                    let target = ((el_ms / 220) as usize).min(EVAL_ALGORITHMS.len().saturating_sub(1));
                    if target > cur_step {
                        cur_step = target;
                    }
                }
                let step_now = cur_step;
                let _ = weak.update_in(cx, |this, _, cx| {
                    this.kyc.analyze_elapsed_ms = el_ms;
                    this.kyc.analyze_step = step_now;
                    cx.notify();
                });
                cx.background_executor().timer(Duration::from_millis(60)).await;
            }

            let res = worker_task.await;
            if cancel.load(Ordering::Relaxed) {
                return;
            }
            let _ = weak.update_in(cx, |this, window, cx| {
                this.kyc.cancel_flag = None;
                match res {
                    Ok((summary, cards)) => {
                        this.replace_kyc_verdict_photos(cards, window);
                        this.kyc.latest = Some(summary.clone());
                        this.kyc.history.insert(0, summary);
                        this.kyc.history.truncate(8);
                        this.kyc.phase = KycPhase::Verdict;
                    }
                    Err(e) => {
                        this.kyc.phase = KycPhase::Idle;
                        this.show_toast(format!("Anti-Deepfake audit failed: {e}"), true);
                    }
                }
                this.kyc.hold_progress = 0.0;
                this.kyc.progress_msg.clear();
                cx.notify();
            });
        })
        .detach();
    }

    fn run_static_kyc_bytes(
        &mut self,
        bytes: Vec<u8>,
        sample_label: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.status.source_views.is_empty() {
            self.show_toast("Load an Active Identity in the left panel first.".into(), true);
            cx.notify();
            return;
        }
        self.drop_kyc_live_captures(window);
        let cancel = Arc::new(AtomicBool::new(false));
        self.kyc.cancel_flag = Some(cancel.clone());
        self.kyc.phase = KycPhase::Evaluating;
        self.kyc.hold_progress = 1.0;
        self.kyc.celebration = None;
        self.kyc.analyze_elapsed_ms = 0;
        self.kyc.analyze_step = 0;
        self.kyc.analyze_has_active = false;
        self.kyc.progress_msg = format!("Evaluating '{sample_label}' across 9-gate defensive suite…");
        cx.notify();

        let state = self.state.clone();
        cx.spawn_in(window, async move |weak, cx| {
            let eval_done = Arc::new(AtomicBool::new(false));
            let eval_t0 = Instant::now();
            let done_bg = eval_done.clone();
            let worker_task = cx.background_executor().spawn(async move {
                let ref_thumb = state.primary_source_thumb_jpeg();
                let res = (|| -> anyhow::Result<(KycVerdictSummary, Vec<KycPhotoCard>)> {
                    let (swapped_jpg, json) = state.run_static_photo_kyc(&bytes)?;
                    let summary = parse_kyc_verdict("Static Photo Check", &json);
                    let cards = build_verdict_photo_cards(
                        ref_thumb.as_deref(),
                        &[("captured".to_string(), swapped_jpg)],
                        &summary.pose_scores,
                    );
                    Ok((summary, cards))
                })();
                done_bg.store(true, Ordering::SeqCst);
                res
            });

            let mut cur_step: usize = 0;
            while !eval_done.load(Ordering::Acquire) || cur_step < EVAL_ALGORITHMS.len() {
                if cancel.load(Ordering::Relaxed) {
                    return;
                }
                let el_ms = eval_t0.elapsed().as_millis() as u64;
                if eval_done.load(Ordering::Acquire) {
                    cur_step = (cur_step + 1).min(EVAL_ALGORITHMS.len());
                } else {
                    let target = ((el_ms / 220) as usize).min(EVAL_ALGORITHMS.len().saturating_sub(1));
                    if target > cur_step {
                        cur_step = target;
                    }
                }
                let step_now = cur_step;
                let _ = weak.update_in(cx, |this, _, cx| {
                    this.kyc.analyze_elapsed_ms = el_ms;
                    this.kyc.analyze_step = step_now;
                    cx.notify();
                });
                cx.background_executor().timer(Duration::from_millis(60)).await;
            }

            let res = worker_task.await;
            if cancel.load(Ordering::Relaxed) {
                return;
            }
            let _ = weak.update_in(cx, |this, window, cx| {
                this.kyc.cancel_flag = None;
                match res {
                    Ok((summary, cards)) => {
                        this.replace_kyc_verdict_photos(cards, window);
                        this.kyc.latest = Some(summary.clone());
                        this.kyc.history.insert(0, summary);
                        this.kyc.history.truncate(8);
                        this.kyc.phase = KycPhase::Verdict;
                    }
                    Err(e) => {
                        this.kyc.phase = KycPhase::Idle;
                        this.show_toast(format!("Anti-Deepfake check failed: {e}"), true);
                    }
                }
                this.kyc.hold_progress = 0.0;
                this.kyc.progress_msg.clear();
                cx.notify();
            });
        })
        .detach();
    }

    /// Run an instant 3-frame Quick Live KYC check (no proximity, pose, or flash challenge).
    pub fn run_quick_live_kyc(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.kyc.phase.is_running() {
            return;
        }
        if self.status.source_views.is_empty() {
            self.show_toast("Load an Active Identity in the left panel first.".into(), true);
            cx.notify();
            return;
        }
        let auto_started = if !self.status.live_running {
            if let Err(e) = self.state.start_live(self.selected_camera) {
                self.show_toast(format!("Start Live camera first: {e}"), true);
                cx.notify();
                return;
            }
            self.status = self.state.snapshot_status();
            true
        } else {
            false
        };

        let cancel = Arc::new(AtomicBool::new(false));
        self.kyc.cancel_flag = Some(cancel.clone());
        self.drop_kyc_live_captures(window);
        self.kyc.phase = KycPhase::Evaluating;
        self.kyc.hold_progress = 0.5;
        self.kyc.celebration = None;
        self.kyc.analyze_elapsed_ms = 0;
        self.kyc.analyze_step = 0;
        self.kyc.analyze_has_active = false;
        self.kyc.progress_msg = "Capturing 3 live frames for Quick Biometric Check…".into();
        cx.notify();

        let state = self.state.clone();
        cx.spawn_in(window, async move |weak, cx| {
            if auto_started {
                let warm_start = Instant::now();
                while warm_start.elapsed() < Duration::from_millis(2500) {
                    if cancel.load(Ordering::Relaxed) {
                        return;
                    }
                    if state.grab_live_jpeg().is_some() && warm_start.elapsed() >= Duration::from_millis(650) {
                        break;
                    }
                    cx.background_executor().timer(Duration::from_millis(80)).await;
                }
            }

            let t0 = Instant::now();
            let mut neutral_jpegs = Vec::new();
            let mut timestamps_ms = Vec::new();
            for _ in 0..3 {
                if cancel.load(Ordering::Relaxed) {
                    return;
                }
                cx.background_executor().timer(Duration::from_millis(140)).await;
                if let Some(jpg) = state.grab_live_jpeg() {
                    neutral_jpegs.push(jpg);
                    timestamps_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                }
            }

            let preview_jpg = neutral_jpegs.get(1).or_else(|| neutral_jpegs.first()).cloned();
            let eval_done = Arc::new(AtomicBool::new(false));
            let eval_t0 = Instant::now();
            let done_bg = eval_done.clone();
            let worker_task = cx.background_executor().spawn(async move {
                let ref_thumb = state.primary_source_thumb_jpeg();
                let empty_ts = HashMap::new();
                let res = (|| -> anyhow::Result<(KycVerdictSummary, Vec<KycPhotoCard>)> {
                    let json = state.run_kyc_eval_direct(
                        "quick",
                        &neutral_jpegs,
                        &[],
                        &[],
                        &[],
                        &[],
                        &timestamps_ms,
                        &[],
                        &[],
                        &empty_ts,
                    )?;
                    let summary = parse_kyc_verdict("Quick Live Check", &json);
                    let cap = preview_jpg
                        .map(|b| vec![("captured".to_string(), b)])
                        .unwrap_or_default();
                    let cards = build_verdict_photo_cards(ref_thumb.as_deref(), &cap, &summary.pose_scores);
                    Ok((summary, cards))
                })();
                done_bg.store(true, Ordering::SeqCst);
                res
            });

            let mut cur_step: usize = 0;
            while !eval_done.load(Ordering::Acquire) || cur_step < EVAL_ALGORITHMS.len() {
                if cancel.load(Ordering::Relaxed) {
                    return;
                }
                let el_ms = eval_t0.elapsed().as_millis() as u64;
                if eval_done.load(Ordering::Acquire) {
                    cur_step = (cur_step + 1).min(EVAL_ALGORITHMS.len());
                } else {
                    let target = ((el_ms / 220) as usize).min(EVAL_ALGORITHMS.len().saturating_sub(1));
                    if target > cur_step {
                        cur_step = target;
                    }
                }
                let step_now = cur_step;
                let _ = weak.update_in(cx, |this, _, cx| {
                    this.kyc.analyze_elapsed_ms = el_ms;
                    this.kyc.analyze_step = step_now;
                    cx.notify();
                });
                cx.background_executor().timer(Duration::from_millis(60)).await;
            }

            let res = worker_task.await;
            if cancel.load(Ordering::Relaxed) {
                return;
            }
            let _ = weak.update_in(cx, |this, window, cx| {
                this.kyc.cancel_flag = None;
                match res {
                    Ok((summary, cards)) => {
                        this.replace_kyc_verdict_photos(cards, window);
                        this.kyc.latest = Some(summary.clone());
                        this.kyc.history.insert(0, summary);
                        this.kyc.history.truncate(8);
                        this.kyc.phase = KycPhase::Verdict;
                    }
                    Err(e) => {
                        this.kyc.phase = KycPhase::Idle;
                        this.show_toast(format!("Quick Live detection failed: {e}"), true);
                    }
                }
                this.kyc.hold_progress = 0.0;
                this.kyc.progress_msg.clear();
                cx.notify();
            });
        })
        .detach();
    }

    /// Run full ISO-aligned Guided KYC v2:
    /// `Center (FIQA) -> 3D Proximity (Far -> Near) -> Randomized 4-Sector Head Poses -> Return Center -> 5-Color 3D Flash -> 9-Gate Scoring`.
    pub fn run_full_live_kyc(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.kyc.phase.is_running() {
            return;
        }
        if self.status.source_views.is_empty() {
            self.show_toast("Load an Active Identity in the left panel first.".into(), true);
            cx.notify();
            return;
        }
        let auto_started = if !self.status.live_running {
            if let Err(e) = self.state.start_live(self.selected_camera) {
                self.show_toast(format!("Start Live camera first: {e}"), true);
                cx.notify();
                return;
            }
            self.status = self.state.snapshot_status();
            true
        } else {
            false
        };

        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(42);
        let rand_poses = next_random_pose_challenge(seed);
        let seq_label = rand_poses
            .iter()
            .map(|ph| pose_label(phase_pose_key(*ph)))
            .collect::<Vec<_>>()
            .join(" → ");

        let cancel = Arc::new(AtomicBool::new(false));
        self.kyc.cancel_flag = Some(cancel.clone());
        self.drop_kyc_live_captures(window);
        self.kyc.flash_rgb = None;
        self.kyc.hold_progress = 0.0;
        self.kyc.celebration = None;
        self.kyc.done_quadrants = [false; 4];
        self.kyc.challenge_sequence_label = seq_label;
        self.kyc.target_far_scale = 0.42;
        self.kyc.target_near_scale = 0.50;
        self.kyc.phase = KycPhase::Center;
        self.kyc.progress_msg = if auto_started {
            "Warming up camera… center your face inside the oval.".into()
        } else {
            "Look straight ahead with neutral expression.".into()
        };
        cx.notify();

        let state = self.state.clone();
        cx.spawn_in(window, async move |weak, cx| {
            if auto_started {
                let warm_start = Instant::now();
                while warm_start.elapsed() < Duration::from_millis(2500) {
                    if cancel.load(Ordering::Relaxed) {
                        return;
                    }
                    if state.grab_live_jpeg().is_some() && warm_start.elapsed() >= Duration::from_millis(650) {
                        break;
                    }
                    cx.background_executor().timer(Duration::from_millis(80)).await;
                }
            }

            let t0 = Instant::now();
            let mut neutral_jpegs: Vec<Vec<u8>> = Vec::new();
            let mut pose_jpegs: Vec<(String, Vec<u8>)> = Vec::new();
            let mut zoom_jpegs: Vec<Vec<u8>> = Vec::new();
            let mut timestamps_ms: Vec<f64> = Vec::new();
            let mut challenge_order: Vec<String> = Vec::new();
            let mut pose_timestamps_ms: HashMap<String, f64> = HashMap::new();

            // Helper closure-style wait loop for any guided phase
            let wait_hold = |phase: KycPhase, required_ms: f32, timeout_ms: u64, target_far: f32, target_near: f32| {
                let state = state.clone();
                let cancel = cancel.clone();
                let weak = weak.clone();
                async move |cx: &mut AsyncWindowContext| -> Option<f32> {
                    let start = Instant::now();
                    let mut last_tick = Instant::now();
                    let mut held_ms = 0.0_f32;
                    let mut last_scale = 0.25_f32;
                    while start.elapsed() < Duration::from_millis(timeout_ms) {
                        if cancel.load(Ordering::Relaxed) {
                            return None;
                        }
                        cx.background_executor().timer(Duration::from_millis(80)).await;
                        let dt_ms = (last_tick.elapsed().as_secs_f32() * 1000.0).min(240.0);
                        last_tick = Instant::now();
                        let pose = *state.live_pose.lock().unwrap();
                        if pose.face_detected {
                            last_scale = pose.face_scale;
                        }
                        let matched = pose_matches_phase(phase, &pose, target_far, target_near);
                        let (next_held, prog) = advance_hold_ms(held_ms, dt_ms, matched, required_ms);
                        held_ms = next_held;
                        let _ = weak.update_in(cx, |this, _, cx| {
                            this.kyc.hold_progress = prog;
                            cx.notify();
                        });
                        if held_ms >= required_ms {
                            return Some(last_scale);
                        }
                    }
                    None
                }
            };

            // === STAGE 1: Center (ISO 29794-5 FIQA baseline) ===
            let Some(center_scale) = wait_hold(KycPhase::Center, 520.0, 20_000, 0.42, 0.50)(cx).await else {
                if !cancel.load(Ordering::Relaxed) {
                    let _ = weak.update_in(cx, |this, window, cx| {
                        this.cancel_kyc(window, cx);
                        this.show_toast("Timed out waiting for centered neutral pose.".into(), true);
                    });
                }
                return;
            };
            if let Some(jpg) = state.grab_live_jpeg() {
                let ts = t0.elapsed().as_secs_f64() * 1000.0;
                neutral_jpegs.push(jpg.clone());
                timestamps_ms.push(ts);
                pose_jpegs.push(("center".into(), jpg.clone()));
                challenge_order.push("center".into());
                pose_timestamps_ms.insert("center".into(), ts);
                if let Some(thumb) = encoded_bytes_to_render_image(&jpg) {
                    let _ = weak.update_in(cx, |this, _, cx| {
                        this.kyc.live_captures.push(KycPhotoCard {
                            key: "center".into(),
                            label: "Center".into(),
                            image: thumb,
                            pose_score: None,
                        });
                        this.kyc.hold_progress = 1.0;
                        this.kyc.celebration = Some((
                            "Center verified".into(),
                            "Now verify 3D depth: move slightly back".into(),
                        ));
                        cx.notify();
                    });
                }
            }
            cx.background_executor().timer(Duration::from_millis(600)).await;
            if cancel.load(Ordering::Relaxed) {
                return;
            }

            // === STAGE 2: Active 3D Proximity (Far -> Near pinhole foreshortening) ===
            let (target_far, _) = compute_proximity_targets(center_scale);
            let _ = weak.update_in(cx, |this, _, cx| {
                this.kyc.target_far_scale = target_far;
                this.kyc.phase = KycPhase::ProximityFar;
                this.kyc.hold_progress = 0.0;
                this.kyc.celebration = None;
                cx.notify();
            });
            let far_scale = if center_scale <= 0.36 {
                // Already at a comfortable far baseline — capture 2 far frames immediately after brief hold
                wait_hold(KycPhase::ProximityFar, 260.0, 12_000, target_far, 0.50)(cx)
                    .await
                    .unwrap_or(center_scale)
            } else {
                match wait_hold(KycPhase::ProximityFar, 300.0, 18_000, target_far, 0.50)(cx).await {
                    Some(sc) => sc,
                    None => {
                        if !cancel.load(Ordering::Relaxed) {
                            let _ = weak.update_in(cx, |this, window, cx| {
                                this.cancel_kyc(window, cx);
                                this.show_toast("Timed out waiting to lean slightly back for 3D proximity.".into(), true);
                            });
                        }
                        return;
                    }
                }
            };
            for _ in 0..2 {
                if let Some(jpg) = state.grab_live_jpeg() {
                    zoom_jpegs.push(jpg);
                }
                cx.background_executor().timer(Duration::from_millis(120)).await;
            }

            // Require at least +18% scale growth over the locked Far baseline for genuine near-field pinhole perspective
            let target_near = (far_scale * 1.18).clamp(0.33, 0.68);
            let _ = weak.update_in(cx, |this, _, cx| {
                this.kyc.target_near_scale = target_near;
                this.kyc.phase = KycPhase::ProximityNear;
                this.kyc.hold_progress = 0.0;
                this.kyc.celebration = Some((
                    "Far baseline locked".into(),
                    "Move closer to the camera until the ring fills".into(),
                ));
                cx.notify();
            });
            cx.background_executor().timer(Duration::from_millis(450)).await;
            let _ = weak.update_in(cx, |this, _, cx| {
                this.kyc.celebration = None;
                cx.notify();
            });

            if wait_hold(KycPhase::ProximityNear, 320.0, 18_000, target_far, target_near)(cx)
                .await
                .is_none()
            {
                if !cancel.load(Ordering::Relaxed) {
                    let _ = weak.update_in(cx, |this, window, cx| {
                        this.cancel_kyc(window, cx);
                        this.show_toast("Timed out waiting to lean closer for 3D proximity check.".into(), true);
                    });
                }
                return;
            }
            for _ in 0..2 {
                if let Some(jpg) = state.grab_live_jpeg() {
                    zoom_jpegs.push(jpg);
                }
                cx.background_executor().timer(Duration::from_millis(120)).await;
            }
            let first_pose_label = pose_label(phase_pose_key(rand_poses[0]));
            let _ = weak.update_in(cx, |this, _, cx| {
                this.kyc.hold_progress = 1.0;
                this.kyc.celebration = Some((
                    "3D Proximity verified".into(),
                    format!("Random pose 1/4: turn {first_pose_label}"),
                ));
                cx.notify();
            });
            cx.background_executor().timer(Duration::from_millis(620)).await;
            if cancel.load(Ordering::Relaxed) {
                return;
            }

            // === STAGE 3: Randomized 4-Sector Head Pose Challenges ===
            for (idx, &stage_phase) in rand_poses.iter().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    return;
                }
                let pkey = phase_pose_key(stage_phase);
                let plabel = pose_label(pkey);
                let req_ms = if matches!(stage_phase, KycPhase::Left | KycPhase::Right) {
                    340.0
                } else {
                    310.0
                };
                let _ = weak.update_in(cx, |this, _, cx| {
                    this.kyc.phase = stage_phase;
                    this.kyc.hold_progress = 0.0;
                    this.kyc.celebration = None;
                    cx.notify();
                });

                if wait_hold(stage_phase, req_ms, 20_000, target_far, target_near)(cx)
                    .await
                    .is_none()
                {
                    if !cancel.load(Ordering::Relaxed) {
                        let _ = weak.update_in(cx, |this, window, cx| {
                            this.cancel_kyc(window, cx);
                            this.show_toast(format!("Timed out waiting for randomized '{plabel}' pose."), true);
                        });
                    }
                    return;
                }

                if let Some(jpg) = state.grab_live_jpeg() {
                    let ts = t0.elapsed().as_secs_f64() * 1000.0;
                    pose_jpegs.push((pkey.to_string(), jpg.clone()));
                    challenge_order.push(pkey.to_string());
                    pose_timestamps_ms.insert(pkey.to_string(), ts);
                    let q_idx = match stage_phase {
                        KycPhase::Left => 0,
                        KycPhase::Right => 1,
                        KycPhase::Up => 2,
                        KycPhase::Down => 3,
                        _ => 0,
                    };
                    let next_hint = if idx + 1 < rand_poses.len() {
                        format!(
                            "Random pose {}/4: {}",
                            idx + 2,
                            pose_label(phase_pose_key(rand_poses[idx + 1]))
                        )
                    } else {
                        "Return to center for 3D Color Flash".into()
                    };
                    if let Some(thumb) = encoded_bytes_to_render_image(&jpg) {
                        let _ = weak.update_in(cx, |this, _, cx| {
                            this.kyc.done_quadrants[q_idx] = true;
                            this.kyc.live_captures.push(KycPhotoCard {
                                key: pkey.to_string(),
                                label: plabel.clone(),
                                image: thumb,
                                pose_score: None,
                            });
                            this.kyc.hold_progress = 1.0;
                            this.kyc.celebration = Some((format!("{plabel} verified"), next_hint));
                            cx.notify();
                        });
                    }
                }
                cx.background_executor().timer(Duration::from_millis(620)).await;
            }

            if cancel.load(Ordering::Relaxed) {
                return;
            }

            // === STAGE 4: Return to Center + Randomized 5-Color 3D Flash ===
            let _ = weak.update_in(cx, |this, _, cx| {
                this.kyc.phase = KycPhase::ReturnCenter;
                this.kyc.hold_progress = 0.0;
                this.kyc.celebration = None;
                cx.notify();
            });
            if wait_hold(KycPhase::ReturnCenter, 320.0, 15_000, target_far, target_near)(cx)
                .await
                .is_none()
            {
                if !cancel.load(Ordering::Relaxed) {
                    let _ = weak.update_in(cx, |this, window, cx| {
                        this.cancel_kyc(window, cx);
                        this.show_toast("Timed out waiting to return to center before 3D Flash.".into(), true);
                    });
                }
                return;
            }
            if let Some(jpg) = state.grab_live_jpeg() {
                neutral_jpegs.push(jpg);
                timestamps_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            let _ = weak.update_in(cx, |this, _, cx| {
                this.kyc.hold_progress = 1.0;
                this.kyc.celebration = Some((
                    "Centered — starting 3D Flash".into(),
                    "Hold still for 1.5 seconds".into(),
                ));
                cx.notify();
            });
            cx.background_executor().timer(Duration::from_millis(400)).await;

            let flash_seq = next_flash_sequence();
            let mut flash_jpegs = Vec::new();
            let mut flash_ts = Vec::new();
            let _ = weak.update_in(cx, |this, _, cx| {
                this.kyc.celebration = None;
                cx.notify();
            });
            for (idx, color) in flash_seq.iter().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    return;
                }
                let c = *color;
                let _ = weak.update_in(cx, |this, _, cx| {
                    this.kyc.phase = KycPhase::Flash;
                    this.kyc.flash_rgb = Some(c);
                    this.kyc.flash_idx = idx;
                    cx.notify();
                });
                let cur_fps = *state.live_fps.lock().unwrap();
                let settle_ms = if cur_fps > 1.0 {
                    ((3.2 / cur_fps) * 1000.0).clamp(320.0, 560.0) as u64
                } else {
                    340
                };
                cx.background_executor().timer(Duration::from_millis(settle_ms)).await;
                if cancel.load(Ordering::Relaxed) {
                    return;
                }
                if let Some(jpg) = state.grab_live_jpeg() {
                    flash_jpegs.push(jpg);
                    flash_ts.push(t0.elapsed().as_secs_f64() * 1000.0);
                }
            }

            // === STAGE 5: Evaluate via warm kyc_worker.py with live 9-algorithm scanner ===
            let _ = weak.update_in(cx, |this, _, cx| {
                this.kyc.flash_rgb = None;
                this.kyc.phase = KycPhase::Evaluating;
                this.kyc.analyze_elapsed_ms = 0;
                this.kyc.analyze_step = 0;
                this.kyc.analyze_has_active = true;
                cx.notify();
            });

            let eval_done = Arc::new(AtomicBool::new(false));
            let eval_t0 = Instant::now();
            let done_bg = eval_done.clone();
            let worker_task = cx.background_executor().spawn(async move {
                let ref_thumb = state.primary_source_thumb_jpeg();
                let res = (|| -> anyhow::Result<(KycVerdictSummary, Vec<KycPhotoCard>)> {
                    let json = state.run_kyc_eval_direct(
                        "full",
                        &neutral_jpegs,
                        &pose_jpegs,
                        &zoom_jpegs,
                        &flash_jpegs,
                        &flash_seq,
                        &timestamps_ms,
                        &flash_ts,
                        &challenge_order,
                        &pose_timestamps_ms,
                    )?;
                    let summary = parse_kyc_verdict("Full Anti-Deepfake (5-Pose + 3D Zoom + Flash)", &json);
                    // Order captured photos canonically: Center, Left, Right, Up, Down (+ Near 3D)
                    let mut display_caps: Vec<(String, Vec<u8>)> = Vec::new();
                    for (pk, _) in POSE_ORDER {
                        if let Some((_, bytes)) = pose_jpegs.iter().find(|(k, _)| k == pk) {
                            display_caps.push((pk.to_string(), bytes.clone()));
                        }
                    }
                    if let Some(near_b) = zoom_jpegs.last() {
                        display_caps.push(("zoom_near".to_string(), near_b.clone()));
                    }
                    let cards = build_verdict_photo_cards(
                        ref_thumb.as_deref(),
                        &display_caps,
                        &summary.pose_scores,
                    );
                    Ok((summary, cards))
                })();
                done_bg.store(true, Ordering::SeqCst);
                res
            });

            let mut cur_step: usize = 0;
            while !eval_done.load(Ordering::Acquire) || cur_step < EVAL_ALGORITHMS.len() {
                if cancel.load(Ordering::Relaxed) {
                    return;
                }
                let el_ms = eval_t0.elapsed().as_millis() as u64;
                if eval_done.load(Ordering::Acquire) {
                    cur_step = (cur_step + 1).min(EVAL_ALGORITHMS.len());
                } else {
                    let target = ((el_ms / 240) as usize).min(EVAL_ALGORITHMS.len().saturating_sub(1));
                    if target > cur_step {
                        cur_step = target;
                    }
                }
                let step_now = cur_step;
                let _ = weak.update_in(cx, |this, _, cx| {
                    this.kyc.analyze_elapsed_ms = el_ms;
                    this.kyc.analyze_step = step_now;
                    cx.notify();
                });
                cx.background_executor().timer(Duration::from_millis(60)).await;
            }

            let res = worker_task.await;
            if cancel.load(Ordering::Relaxed) {
                return;
            }
            let _ = weak.update_in(cx, |this, window, cx| {
                this.kyc.cancel_flag = None;
                this.drop_kyc_live_captures(window);
                match res {
                    Ok((summary, cards)) => {
                        this.replace_kyc_verdict_photos(cards, window);
                        this.kyc.latest = Some(summary.clone());
                        this.kyc.history.insert(0, summary);
                        this.kyc.history.truncate(8);
                        this.kyc.phase = KycPhase::Verdict;
                    }
                    Err(e) => {
                        this.kyc.phase = KycPhase::Idle;
                        this.show_toast(format!("Anti-Deepfake evaluation failed: {e}"), true);
                    }
                }
                this.kyc.hold_progress = 0.0;
                this.kyc.celebration = None;
                this.kyc.progress_msg.clear();
                cx.notify();
            });
        })
        .detach();
    }

    pub fn render_kyc_stage(&self, p: StudioPalette, cx: &mut Context<Self>) -> impl IntoElement {
        let phase = self.kyc.phase;
        let cur_rank = phase.step_rank();
        let steps = [
            "1. Center",
            "2. 3D Zoom",
            "3. Random Poses",
            "4. 3D Flash",
            "5. Analyze",
            "6. Verdict",
        ];
        let flash_rgb = self.kyc.flash_rgb;
        let pose = *self.state.live_pose.lock().unwrap();
        let hold_progress = self.kyc.hold_progress;
        let target_far = self.kyc.target_far_scale;
        let target_near = self.kyc.target_near_scale;
        let done_quads = self.kyc.done_quadrants;
        let is_running = phase.is_running();
        let has_celebration = self.kyc.celebration.is_some();
        let (prompt_title, prompt_sub) = phase.prompt_copy();
        let inspected_step = if is_running {
            cur_rank
        } else {
            self.kyc.inspected_step.unwrap_or(cur_rank)
        };
        let is_step_pinned = !is_running && self.kyc.inspected_step.is_some();
        let show_guide = self.show_learn_guide;

        div()
            .relative()
            .flex_1()
            .h_full()
            .min_w_0()
            .flex()
            .flex_col()
            .bg(p.bg_canvas)
            // Top 6-step progress bar (zero clipping at any width; action buttons live in docked bottom bar)
            .child(
                div()
                    .min_h(px(44.0))
                    .w_full()
                    .px(px(16.0))
                    .py(px(5.0))
                    .bg(p.bg_panel)
                    .border_b_1()
                    .border_color(p.border)
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .justify_between()
                    .gap(px(8.0))
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .gap(px(5.0))
                            .children(steps.into_iter().enumerate().map(|(i, label)| {
                                let is_cur = phase != KycPhase::Idle && i == cur_rank;
                                let is_done = phase == KycPhase::Verdict
                                    || (phase != KycPhase::Idle && i < cur_rank);
                                let is_inspected = show_guide && i == inspected_step;
                                div()
                                    .id(SharedString::from(format!("kyc-step-pill-{i}")))
                                    .px(px(8.0))
                                    .py(px(3.5))
                                    .rounded(px(6.0))
                                    .cursor_pointer()
                                    .border_1()
                                    .border_color(if is_inspected {
                                        p.accent
                                    } else {
                                        transparent_black()
                                    })
                                    .bg(if is_cur || is_inspected {
                                        p.accent_soft
                                    } else if is_done {
                                        p.success_soft
                                    } else {
                                        p.bg_elevated
                                    })
                                    .hover(move |s| s.bg(p.bg_hover))
                                    .text_size(px(11.0))
                                    .font_weight(if is_cur || is_inspected {
                                        FontWeight::SEMIBOLD
                                    } else {
                                        FontWeight::NORMAL
                                    })
                                    .text_color(if is_cur || is_inspected {
                                        p.accent
                                    } else if is_done {
                                        p.success
                                    } else {
                                        p.text_muted
                                    })
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.show_learn_guide = true;
                                        if this.kyc.inspected_step == Some(i) {
                                            this.kyc.inspected_step = None;
                                        } else {
                                            this.kyc.inspected_step = Some(i);
                                        }
                                        cx.notify();
                                    }))
                                    .child(label)
                            })),
                    )
                    .when(is_running, |hdr| {
                        hdr.child(
                            div()
                                .id("kyc-cancel-btn")
                                .px(px(10.0))
                                .py(px(4.5))
                                .rounded(px(6.5))
                                .cursor_pointer()
                                .bg(p.danger_soft)
                                .flex()
                                .items_center()
                                .gap(px(5.0))
                                .on_click(cx.listener(|this, _, window, cx| {
                                    this.cancel_kyc(window, cx);
                                }))
                                .child(lucide_icon(LucideIcon::X, 12.5, p.danger))
                                .child(
                                    div()
                                        .text_size(px(11.5))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(p.danger)
                                        .child("Cancel"),
                                ),
                        )
                    })
                    .when(!is_running && !self.kyc.challenge_sequence_label.is_empty(), |hdr| {
                        hdr.child(
                            div()
                                .text_size(px(10.5))
                                .text_color(p.text_muted)
                                .child(format!("Last order: {}", self.kyc.challenge_sequence_label)),
                        )
                    }),
            )
            // Scrollable main content
            .child(
                div()
                    .id("kyc-body-scroll")
                    .flex_1()
                    .w_full()
                    .min_h_0()
                    .overflow_y_scroll()
                    .p(px(18.0))
                    .flex()
                    .flex_col()
                    .gap(px(14.0))
                    // Step-by-step Algorithmic Principle & Defense Note (clickable via top stepper pills)
                    .when(show_guide, |el| {
                        el.child(render_kyc_step_principle_card(
                            inspected_step,
                            is_step_pinned,
                            p,
                            cx.listener(move |this, _, _, cx| {
                                this.learn.selected_kyc_step = inspected_step;
                                this.open_learn_chapter(LearnChapter::KycDefense, cx);
                            }),
                        ))
                    })
                    // === LIVE 9-ALGORITHM BIOMETRIC EVALUATION SCANNER ===
                    .when(phase == KycPhase::Evaluating, |el| {
                        let elapsed_ms = self.kyc.analyze_elapsed_ms;
                        let step = self.kyc.analyze_step;
                        let has_active = self.kyc.analyze_has_active;
                        let pct = ((step.min(EVAL_ALGORITHMS.len()) as f32) / (EVAL_ALGORITHMS.len() as f32)).clamp(0.06, 1.0);

                        el.child(
                            div()
                                .w_full()
                                .max_w(px(660.0))
                                .mx_auto()
                                .p(px(18.0))
                                .rounded(px(12.0))
                                .bg(p.bg_panel)
                                .border_1()
                                .border_color(p.border)
                                .flex()
                                .flex_col()
                                .gap(px(12.0))
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(14.0))
                                        .child(
                                            div()
                                                .relative()
                                                .size(px(52.0))
                                                .flex()
                                                .items_center()
                                                .justify_center()
                                                .child(
                                                    canvas(
                                                        |bounds, _, _| bounds,
                                                        move |bounds, _, window, _| {
                                                            let cx_p = bounds.origin.x + bounds.size.width * 0.5;
                                                            let cy_p = bounds.origin.y + bounds.size.height * 0.5;
                                                            let r_outer = px(23.0);
                                                            let r_inner = px(16.0);
                                                            let base = (elapsed_ms as f32 / 1000.0) * 4.2;

                                                            let mut track = PathBuilder::stroke(px(2.0));
                                                            for i in 0..=36 {
                                                                let a = (i as f32 / 36.0) * std::f32::consts::TAU;
                                                                let pt = point(cx_p + r_outer * a.cos(), cy_p + r_outer * a.sin());
                                                                if i == 0 { track.move_to(pt); } else { track.line_to(pt); }
                                                            }
                                                            if let Ok(path) = track.build() {
                                                                window.paint_path(path, hsla(0.0, 0.0, 1.0, 0.12));
                                                            }

                                                            let mut arc1 = PathBuilder::stroke(px(2.8));
                                                            for i in 0..=18 {
                                                                let a = base + (i as f32 / 18.0) * 2.1;
                                                                let pt = point(cx_p + r_outer * a.cos(), cy_p + r_outer * a.sin());
                                                                if i == 0 { arc1.move_to(pt); } else { arc1.line_to(pt); }
                                                            }
                                                            if let Ok(path) = arc1.build() {
                                                                window.paint_path(path, rgb(0x3B82F6));
                                                            }

                                                            let mut arc2 = PathBuilder::stroke(px(2.2));
                                                            for i in 0..=14 {
                                                                let a = -base * 1.45 + (i as f32 / 14.0) * 1.6;
                                                                let pt = point(cx_p + r_inner * a.cos(), cy_p + r_inner * a.sin());
                                                                if i == 0 { arc2.move_to(pt); } else { arc2.line_to(pt); }
                                                            }
                                                            if let Ok(path) = arc2.build() {
                                                                window.paint_path(path, rgb(0x22C55E));
                                                            }
                                                        },
                                                    )
                                                    .absolute()
                                                    .inset_0(),
                                                )
                                                .child(lucide_icon(LucideIcon::ShieldCheck, 18.0, p.accent)),
                                        )
                                        .child(
                                            div()
                                                .flex()
                                                .flex_col()
                                                .gap(px(2.5))
                                                .child(
                                                    div()
                                                        .text_size(px(15.0))
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .text_color(p.text_primary)
                                                        .child("Running 9-Gate Anti-Deepfake Scoring"),
                                                )
                                                .child(
                                                    div()
                                                        .text_size(px(11.5))
                                                        .text_color(p.text_secondary)
                                                        .child(format!(
                                                            "Algorithm {}/{} · {:.1}s elapsed",
                                                            step.min(EVAL_ALGORITHMS.len()),
                                                            EVAL_ALGORITHMS.len(),
                                                            elapsed_ms as f64 / 1000.0
                                                        )),
                                                ),
                                        ),
                                )
                                .child(
                                    div()
                                        .w_full()
                                        .h(px(4.5))
                                        .rounded(px(999.0))
                                        .bg(p.bg_elevated)
                                        .overflow_hidden()
                                        .child(
                                            div()
                                                .w(relative(pct))
                                                .h_full()
                                                .rounded(px(999.0))
                                                .bg(if step >= EVAL_ALGORITHMS.len() { p.success } else { p.accent }),
                                        ),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .flex_col()
                                        .gap(px(5.0))
                                        .children(EVAL_ALGORITHMS.into_iter().enumerate().map(|(i, (layer, name, desc))| {
                                            let is_skipped = !has_active && matches!(layer, "L2b 3D" | "L2d" | "L2a");
                                            let is_done = i < step;
                                            let is_cur = i == step && step < EVAL_ALGORITHMS.len();
                                            let row_bg = if is_cur { p.bg_elevated } else { hsla(0.0, 0.0, 0.0, 0.0) };
                                            let badge_text = if is_skipped && (is_done || is_cur) {
                                                "Skipped"
                                            } else if is_done {
                                                "Done"
                                            } else if is_cur {
                                                "Scoring…"
                                            } else {
                                                "Queued"
                                            };
                                            let badge_col = if is_skipped && (is_done || is_cur) {
                                                p.text_muted
                                            } else if is_done {
                                                p.success
                                            } else if is_cur {
                                                p.accent
                                            } else {
                                                p.text_muted
                                            };
                                            let badge_bg = if is_skipped && (is_done || is_cur) {
                                                p.bg_elevated
                                            } else if is_done {
                                                p.success_soft
                                            } else if is_cur {
                                                p.accent_soft
                                            } else {
                                                p.bg_elevated
                                            };

                                            div()
                                                .px(px(9.0))
                                                .py(px(6.0))
                                                .rounded(px(7.5))
                                                .bg(row_bg)
                                                .flex()
                                                .items_center()
                                                .justify_between()
                                                .gap(px(8.0))
                                                .child(
                                                    div()
                                                        .flex()
                                                        .items_center()
                                                        .gap(px(8.0))
                                                        .min_w_0()
                                                        .child(if is_done && !is_skipped {
                                                            lucide_icon(LucideIcon::CircleCheck, 14.0, p.success).into_any_element()
                                                        } else if is_cur {
                                                            div()
                                                                .size(px(9.0))
                                                                .mx(px(2.5))
                                                                .rounded(px(999.0))
                                                                .bg(p.accent)
                                                                .into_any_element()
                                                        } else {
                                                            div()
                                                                .size(px(7.5))
                                                                .mx(px(3.2))
                                                                .rounded(px(999.0))
                                                                .bg(p.border)
                                                                .into_any_element()
                                                        })
                                                        .child(
                                                            div()
                                                                .w(px(50.0))
                                                                .px(px(4.5))
                                                                .py(px(1.5))
                                                                .rounded(px(4.0))
                                                                .bg(p.bg_elevated)
                                                                .text_center()
                                                                .text_size(px(9.5))
                                                                .font_weight(FontWeight::SEMIBOLD)
                                                                .text_color(if is_cur { p.accent } else { p.text_secondary })
                                                                .child(layer),
                                                        )
                                                        .child(
                                                            div()
                                                                .flex()
                                                                .flex_col()
                                                                .child(
                                                                    div()
                                                                        .text_size(px(11.5))
                                                                        .font_weight(if is_cur { FontWeight::SEMIBOLD } else { FontWeight::MEDIUM })
                                                                        .text_color(if is_done || is_cur { p.text_primary } else { p.text_muted })
                                                                        .child(name),
                                                                )
                                                                .child(
                                                                    div()
                                                                        .text_size(px(10.0))
                                                                        .text_color(p.text_muted)
                                                                        .child(desc),
                                                                ),
                                                        ),
                                                )
                                                .child(
                                                    div()
                                                        .flex_shrink_0()
                                                        .px(px(7.0))
                                                        .py(px(2.0))
                                                        .rounded(px(4.5))
                                                        .bg(badge_bg)
                                                        .text_size(px(10.0))
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .text_color(badge_col)
                                                        .child(badge_text),
                                                )
                                        })),
                                ),
                        )
                        .when(!self.kyc.live_captures.is_empty(), |col| {
                            col.child(
                                div()
                                    .w_full()
                                    .max_w(px(660.0))
                                    .mx_auto()
                                    .p(px(12.0))
                                    .rounded(px(10.0))
                                    .bg(p.bg_panel)
                                    .border_1()
                                    .border_color(p.border)
                                    .flex()
                                    .flex_col()
                                    .gap(px(8.0))
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(p.text_secondary)
                                            .child(format!(
                                                "Scoring {} Captured Pose Angles",
                                                self.kyc.live_captures.len()
                                            )),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(10.0))
                                            .children(self.kyc.live_captures.iter().map(|card| {
                                                div()
                                                    .w(px(108.0))
                                                    .flex()
                                                    .flex_col()
                                                    .items_center()
                                                    .gap(px(4.0))
                                                    .child(
                                                        div()
                                                            .w(px(108.0))
                                                            .h(px(108.0))
                                                            .rounded(px(8.0))
                                                            .overflow_hidden()
                                                            .bg(p.bg_viewport)
                                                            .border_1()
                                                            .border_color(p.success)
                                                            .child(
                                                                img(card.image.clone())
                                                                    .size_full()
                                                                    .object_fit(ObjectFit::Cover),
                                                            ),
                                                    )
                                                    .child(
                                                        div()
                                                            .text_size(px(11.0))
                                                            .font_weight(FontWeight::MEDIUM)
                                                            .text_color(p.text_primary)
                                                            .child(card.label.clone()),
                                                    )
                                            })),
                                    ),
                            )
                        })
                    })
                    // === GUIDED CAPTURE / IDLE VIEW ===
                    .when(phase != KycPhase::Verdict && phase != KycPhase::Evaluating, |el| {
                        let is_aligned = pose_matches_phase(phase, &pose, target_far, target_near);
                        let target_hint = match phase {
                            KycPhase::Center => {
                                if !pose.face_detected {
                                    "Place your face inside the oval".to_string()
                                } else if pose.cy < 0.36 {
                                    "Move face lower into the oval".to_string()
                                } else if pose.cy > 0.62 {
                                    "Move face higher into the oval".to_string()
                                } else if (pose.cx - 0.50).abs() > 0.14 {
                                    "Center face horizontally inside the oval".to_string()
                                } else if pose.yaw.abs() > 0.20 {
                                    "Face straight ahead · Yaw ±12°".to_string()
                                } else {
                                    "Hold still inside the oval…".to_string()
                                }
                            }
                            KycPhase::ProximityFar => {
                                if pose.face_detected && (pose.cy < 0.33 || pose.cy > 0.65 || (pose.cx - 0.50).abs() > 0.18) {
                                    format!(
                                        "Keep face inside oval · Scale {:.0}% → ≤ {:.0}%",
                                        pose.face_scale * 100.0,
                                        target_far * 100.0
                                    )
                                } else if pose.face_detected && pose.yaw.abs() > 0.24 {
                                    format!(
                                        "Face straight ahead · Scale {:.0}% → ≤ {:.0}%",
                                        pose.face_scale * 100.0,
                                        target_far * 100.0
                                    )
                                } else {
                                    format!(
                                        "Scale {:.0}% · Lean back to ≤ {:.0}%",
                                        pose.face_scale * 100.0,
                                        target_far * 100.0
                                    )
                                }
                            }
                            KycPhase::ProximityNear => {
                                if pose.face_detected && (pose.cy < 0.33 || pose.cy > 0.65 || (pose.cx - 0.50).abs() > 0.18) {
                                    format!(
                                        "Keep face inside oval · Scale {:.0}% → ≥ {:.0}%",
                                        pose.face_scale * 100.0,
                                        target_near * 100.0
                                    )
                                } else if pose.face_detected && pose.yaw.abs() > 0.24 {
                                    format!(
                                        "Face straight ahead · Scale {:.0}% → ≥ {:.0}%",
                                        pose.face_scale * 100.0,
                                        target_near * 100.0
                                    )
                                } else {
                                    format!(
                                        "Scale {:.0}% · Lean closer to ≥ {:.0}%",
                                        pose.face_scale * 100.0,
                                        target_near * 100.0
                                    )
                                }
                            }
                            KycPhase::Left => "Random Sector: Turn Left (Yaw ≥ +26°)".to_string(),
                            KycPhase::Right => "Random Sector: Turn Right (Yaw ≤ −26°)".to_string(),
                            KycPhase::Up => "Random Sector: Tilt Up (Pitch ≤ −8°)".to_string(),
                            KycPhase::Down => "Random Sector: Tilt Down (Pitch ≥ +8°)".to_string(),
                            KycPhase::ReturnCenter => "Return Center · Yaw ±13°".to_string(),
                            _ => String::new(),
                        };

                        el.child(
                            div()
                                .flex()
                                .flex_col()
                                .items_center()
                                .gap(px(3.0))
                                .child(
                                    div()
                                        .text_size(px(16.5))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(p.text_primary)
                                        .child(prompt_title),
                                )
                                .child(
                                    div()
                                        .text_size(px(12.0))
                                        .text_color(p.text_secondary)
                                        .child(prompt_sub),
                                ),
                        )
                        .child(
                            div()
                                .relative()
                                .w_full()
                                .h(px(410.0))
                                .rounded(px(12.0))
                                .bg(p.bg_viewport)
                                .overflow_hidden()
                                .flex()
                                .items_center()
                                .justify_center()
                                .when_some(self.live_frame.clone(), |inner, frame| {
                                    inner.child(img(frame).size_full().object_fit(ObjectFit::Contain))
                                })
                                .when(self.live_frame.is_none(), |inner| {
                                    inner.child(
                                        div()
                                            .flex()
                                            .flex_col()
                                            .items_center()
                                            .gap(px(7.0))
                                            .child(lucide_icon(LucideIcon::ShieldCheck, 28.0, rgb(0x525967).into()))
                                            .child(
                                                div()
                                                    .text_size(px(13.5))
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(rgb(0xF3F4F6))
                                                    .child("Anti-Deepfake Lab v2"),
                                            )
                                            .child(
                                                div()
                                                    .max_w(px(192.0))
                                                    .text_center()
                                                    .text_size(px(11.0))
                                                    .text_color(rgb(0x8E95A4))
                                                    .child("ISO 29794-5 FIQA · 3D Proximity · Random Sectors · 3D Flash · PAD+Moiré · ViT+NPR"),
                                            ),
                                    )
                                })
                                // Live 60-Tick Directional & Proximity Ring in Native Metal Canvas
                                .child(
                                    canvas(
                                        |bounds, _, _| bounds,
                                        move |bounds, _, window, _| {
                                            let cx_p = bounds.origin.x + bounds.size.width * 0.5;
                                            let cy_p = bounds.origin.y + bounds.size.height * 0.49;
                                            let min_dim = bounds.size.height.min(bounds.size.width);
                                            // Visually expand oval during ProximityNear and contract slightly during ProximityFar
                                            let scale_mult = match phase {
                                                KycPhase::ProximityFar => 0.86_f32,
                                                KycPhase::ProximityNear => 1.14_f32,
                                                _ => 1.0_f32,
                                            };
                                            let ry = (min_dim * 0.35 * scale_mult).min(px(164.0));
                                            let rx = ry * 0.76;

                                            let head_dx = if pose.face_detected { -pose.yaw / 0.42 } else { 0.0 };
                                            let head_dy = if pose.face_detected { pose.pitch / 0.19 } else { 0.0 };
                                            let head_mag = (head_dx * head_dx + head_dy * head_dy).sqrt().min(1.2);
                                            let head_angle = head_dy.atan2(head_dx);

                                            let active_arc_center: Option<f32> = match phase {
                                                KycPhase::Left => Some(180.0),
                                                KycPhase::Right => Some(0.0),
                                                KycPhase::Up => Some(270.0),
                                                KycPhase::Down => Some(90.0),
                                                _ => None,
                                            };

                                            // 1. Draw smooth 64-segment guide oval
                                            let oval_col: Hsla = if has_celebration
                                                || is_aligned
                                                || hold_progress > 0.05
                                                || phase == KycPhase::Flash
                                            {
                                                rgb(0x22C55E).into()
                                            } else if matches!(phase, KycPhase::ProximityFar | KycPhase::ProximityNear) {
                                                rgb(0x8B5CF6).into()
                                            } else {
                                                hsla(0.0, 0.0, 1.0, 0.42)
                                            };
                                            let mut oval = PathBuilder::stroke(px(2.2));
                                            for s in 0..=64 {
                                                let a = (s as f32 / 64.0) * std::f32::consts::TAU;
                                                let pt = point(cx_p + rx * a.cos(), cy_p + ry * a.sin());
                                                if s == 0 { oval.move_to(pt); } else { oval.line_to(pt); }
                                            }
                                            if let Ok(path) = oval.build() {
                                                window.paint_path(path, oval_col);
                                            }

                                            // 2. Highlighted target sector arc for randomized pose challenge
                                            if let Some(ctr_deg) = active_arc_center {
                                                let mut sector = PathBuilder::stroke(px(7.0));
                                                for k in 0..=20 {
                                                    let a = (ctr_deg - 38.0 + (k as f32 / 20.0) * 76.0).to_radians();
                                                    let pt = point(
                                                        cx_p + (rx + px(13.0)) * a.cos(),
                                                        cy_p + (ry + px(13.0)) * a.sin(),
                                                    );
                                                    if k == 0 { sector.move_to(pt); } else { sector.line_to(pt); }
                                                }
                                                if let Ok(path) = sector.build() {
                                                    let scol: Hsla = if is_aligned {
                                                        hsla(142.0 / 360.0, 0.71, 0.45, 0.40)
                                                    } else {
                                                        hsla(262.0 / 360.0, 0.83, 0.65, 0.42)
                                                    };
                                                    window.paint_path(path, scol);
                                                }
                                            }

                                            // 3. 60 directional FaceID ticks locked per completed randomized quadrant
                                            for idx in 0..60 {
                                                let deg = (idx as f32 / 60.0) * 360.0 - 90.0;
                                                let rad = deg.to_radians();
                                                let norm_deg = ((deg % 360.0) + 360.0) % 360.0;

                                                let is_up_arc = (225.0..=315.0).contains(&norm_deg);
                                                let is_right_arc = norm_deg >= 315.0 || norm_deg <= 45.0;
                                                let is_down_arc = (45.0..=135.0).contains(&norm_deg);
                                                let is_left_arc = (135.0..=225.0).contains(&norm_deg);

                                                let done = matches!(phase, KycPhase::Flash | KycPhase::Verdict)
                                                    || (is_left_arc && done_quads[0])
                                                    || (is_right_arc && done_quads[1])
                                                    || (is_up_arc && done_quads[2])
                                                    || (is_down_arc && done_quads[3]);

                                                let in_active_arc = (is_left_arc && phase == KycPhase::Left)
                                                    || (is_right_arc && phase == KycPhase::Right)
                                                    || (is_up_arc && phase == KycPhase::Up)
                                                    || (is_down_arc && phase == KycPhase::Down)
                                                    || matches!(
                                                        phase,
                                                        KycPhase::Center
                                                            | KycPhase::ProximityFar
                                                            | KycPhase::ProximityNear
                                                            | KycPhase::ReturnCenter
                                                    );

                                                let ang_diff = |a: f32, b: f32| -> f32 {
                                                    ((((a - b) % 360.0) + 540.0) % 360.0 - 180.0).abs()
                                                };

                                                let arc_fill_hit = match phase {
                                                    KycPhase::Center
                                                    | KycPhase::ProximityFar
                                                    | KycPhase::ProximityNear
                                                    | KycPhase::ReturnCenter => {
                                                        (idx as f32 / 60.0) <= hold_progress && hold_progress > 0.02
                                                    }
                                                    _ => active_arc_center.is_some_and(|ctr| {
                                                        in_active_arc
                                                            && hold_progress > 0.02
                                                            && ang_diff(norm_deg, ctr)
                                                                <= 45.0 * (hold_progress * 1.15).min(1.0)
                                                    }),
                                                };

                                                let dir_cos = (rad - head_angle).cos();
                                                let allow_dir_glow = matches!(
                                                    phase,
                                                    KycPhase::Left | KycPhase::Right | KycPhase::Up | KycPhase::Down
                                                );
                                                let live_glow = if allow_dir_glow
                                                    && pose.face_detected
                                                    && head_mag > 0.22
                                                    && dir_cos > 0.52
                                                {
                                                    (((dir_cos - 0.52) / 0.42) * ((head_mag - 0.22) / 0.55)).clamp(0.0, 1.0)
                                                } else {
                                                    0.0
                                                };

                                                let is_lit_green = done
                                                    || arc_fill_hit
                                                    || live_glow > 0.25
                                                    || (has_celebration && in_active_arc);

                                                let inner_off = px(6.0);
                                                let outer_off = if is_lit_green {
                                                    px(20.0)
                                                } else if in_active_arc {
                                                    px(16.0)
                                                } else {
                                                    px(13.5)
                                                };
                                                let p0 = point(
                                                    cx_p + (rx + inner_off) * rad.cos(),
                                                    cy_p + (ry + inner_off) * rad.sin(),
                                                );
                                                let p1 = point(
                                                    cx_p + (rx + outer_off) * rad.cos(),
                                                    cy_p + (ry + outer_off) * rad.sin(),
                                                );
                                                let col: Hsla = if is_lit_green {
                                                    rgb(0x22C55E).into()
                                                } else if in_active_arc {
                                                    hsla(262.0 / 360.0, 0.83, 0.72, 0.75)
                                                } else {
                                                    hsla(0.0, 0.0, 1.0, 0.20)
                                                };
                                                let stroke_w = if is_lit_green {
                                                    px(3.0)
                                                } else if in_active_arc {
                                                    px(2.4)
                                                } else {
                                                    px(1.7)
                                                };
                                                let mut pb = PathBuilder::stroke(stroke_w);
                                                pb.move_to(p0);
                                                pb.line_to(p1);
                                                if let Ok(path) = pb.build() {
                                                    window.paint_path(path, col);
                                                }
                                            }

                                            // 4. Moving head-pose tracker dot
                                            if phase.is_guided_pose() && pose.face_detected {
                                                let dx = -(pose.yaw * 1.35).clamp(-1.0, 1.0);
                                                let dy = (pose.pitch * 1.35).clamp(-1.0, 1.0);
                                                let dot_x = cx_p + (rx - px(14.0)) * dx;
                                                let dot_y = cy_p + (ry - px(18.0)) * dy;
                                                let dot_r = px(6.0);
                                                let dot_col: Hsla = if is_aligned {
                                                    rgb(0x22C55E).into()
                                                } else {
                                                    rgb(0x8B5CF6).into()
                                                };
                                                window.paint_quad(PaintQuad {
                                                    bounds: Bounds::centered_at(
                                                        point(dot_x, dot_y),
                                                        size(dot_r * 2.0, dot_r * 2.0),
                                                    ),
                                                    corner_radii: Corners::all(dot_r),
                                                    background: dot_col.into(),
                                                    border_widths: Edges::all(px(1.5)),
                                                    border_color: hsla(0.0, 0.0, 1.0, 0.85),
                                                    border_style: BorderStyle::Solid,
                                                });
                                            }
                                        },
                                    )
                                    .absolute()
                                    .inset_0(),
                                )
                                // Directional prompt badges
                                .when(phase == KycPhase::Left, |inner| {
                                    inner.child(
                                        div()
                                            .absolute()
                                            .left(px(20.0))
                                            .px(px(12.0))
                                            .py(px(6.5))
                                            .rounded(px(999.0))
                                            .bg(hsla(0.0, 0.0, 0.05, 0.84))
                                            .border_1()
                                            .border_color(if is_aligned { p.success } else { rgb(0x8B5CF6).into() })
                                            .flex()
                                            .items_center()
                                            .gap(px(6.0))
                                            .child(lucide_icon(
                                                LucideIcon::ArrowLeft,
                                                15.0,
                                                if is_aligned { p.success } else { rgb(0xF3F4F6).into() },
                                            ))
                                            .child(
                                                div()
                                                    .text_size(px(12.0))
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(if is_aligned { p.success } else { rgb(0xF3F4F6).into() })
                                                    .child("Turn Left"),
                                            ),
                                    )
                                })
                                .when(phase == KycPhase::Right, |inner| {
                                    inner.child(
                                        div()
                                            .absolute()
                                            .right(px(20.0))
                                            .px(px(12.0))
                                            .py(px(6.5))
                                            .rounded(px(999.0))
                                            .bg(hsla(0.0, 0.0, 0.05, 0.84))
                                            .border_1()
                                            .border_color(if is_aligned { p.success } else { rgb(0x8B5CF6).into() })
                                            .flex()
                                            .items_center()
                                            .gap(px(6.0))
                                            .child(
                                                div()
                                                    .text_size(px(12.0))
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(if is_aligned { p.success } else { rgb(0xF3F4F6).into() })
                                                    .child("Turn Right"),
                                            )
                                            .child(lucide_icon(
                                                LucideIcon::ArrowRight,
                                                15.0,
                                                if is_aligned { p.success } else { rgb(0xF3F4F6).into() },
                                            )),
                                    )
                                })
                                .when(phase == KycPhase::Up, |inner| {
                                    inner.child(
                                        div()
                                            .absolute()
                                            .top(px(12.0))
                                            .px(px(12.0))
                                            .py(px(5.5))
                                            .rounded(px(999.0))
                                            .bg(hsla(0.0, 0.0, 0.05, 0.84))
                                            .border_1()
                                            .border_color(if is_aligned { p.success } else { rgb(0x8B5CF6).into() })
                                            .flex()
                                            .items_center()
                                            .gap(px(6.0))
                                            .child(lucide_icon(
                                                LucideIcon::ArrowUp,
                                                15.0,
                                                if is_aligned { p.success } else { rgb(0xF3F4F6).into() },
                                            ))
                                            .child(
                                                div()
                                                    .text_size(px(12.0))
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(if is_aligned { p.success } else { rgb(0xF3F4F6).into() })
                                                    .child("Tilt Up"),
                                            ),
                                    )
                                })
                                .when(phase == KycPhase::Down, |inner| {
                                    inner.child(
                                        div()
                                            .absolute()
                                            .bottom(px(56.0))
                                            .px(px(12.0))
                                            .py(px(5.5))
                                            .rounded(px(999.0))
                                            .bg(hsla(0.0, 0.0, 0.05, 0.84))
                                            .border_1()
                                            .border_color(if is_aligned { p.success } else { rgb(0x8B5CF6).into() })
                                            .flex()
                                            .items_center()
                                            .gap(px(6.0))
                                            .child(lucide_icon(
                                                LucideIcon::ArrowDown,
                                                15.0,
                                                if is_aligned { p.success } else { rgb(0xF3F4F6).into() },
                                            ))
                                            .child(
                                                div()
                                                    .text_size(px(12.0))
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(if is_aligned { p.success } else { rgb(0xF3F4F6).into() })
                                                    .child("Tilt Down"),
                                            ),
                                    )
                                })
                                // Pose verified celebration banner
                                .when_some(self.kyc.celebration.clone(), |inner, (title, sub)| {
                                    inner.child(
                                        div()
                                            .absolute()
                                            .top(px(14.0))
                                            .px(px(14.0))
                                            .py(px(7.5))
                                            .rounded(px(10.0))
                                            .bg(hsla(142.0 / 360.0, 0.71, 0.20, 0.92))
                                            .border_1()
                                            .border_color(p.success)
                                            .flex()
                                            .items_center()
                                            .gap(px(8.0))
                                            .child(lucide_icon(LucideIcon::CircleCheck, 15.5, p.success))
                                            .child(
                                                div()
                                                    .flex()
                                                    .flex_col()
                                                    .child(
                                                        div()
                                                            .text_size(px(12.0))
                                                            .font_weight(FontWeight::SEMIBOLD)
                                                            .text_color(rgb(0xF0FDF4))
                                                            .child(title),
                                                    )
                                                    .child(
                                                        div()
                                                            .text_size(px(10.5))
                                                            .text_color(rgb(0xBBF7D0))
                                                            .child(sub),
                                                    ),
                                            ),
                                    )
                                })
                                // Bottom live pose & distance telemetry HUD while running
                                .when(is_running, |inner| {
                                    inner.child(
                                        div()
                                            .absolute()
                                            .bottom(px(10.0))
                                            .px(px(14.0))
                                            .py(px(7.0))
                                            .rounded(px(10.0))
                                            .bg(hsla(0.0, 0.0, 0.04, 0.85))
                                            .flex()
                                            .flex_col()
                                            .items_center()
                                            .gap(px(5.0))
                                            .child(
                                                div()
                                                    .text_size(px(11.5))
                                                    .text_color(rgb(0xE5E7EB))
                                                    .child(if pose.face_detected {
                                                        format!(
                                                            "Yaw {:+.0}° · Pitch {:+.0}° · {}",
                                                            pose.yaw_deg, pose.pitch_deg, target_hint
                                                        )
                                                    } else {
                                                        "No face detected — position your face inside the oval".into()
                                                    }),
                                            )
                                            .when(phase.is_guided_pose(), |hud| {
                                                let fill_w = (220.0 * hold_progress.clamp(0.0, 1.0)).max(2.0);
                                                hud.child(
                                                    div()
                                                        .w(px(220.0))
                                                        .h(px(4.5))
                                                        .rounded(px(999.0))
                                                        .bg(hsla(0.0, 0.0, 1.0, 0.16))
                                                        .overflow_hidden()
                                                        .child(
                                                            div()
                                                                .w(px(fill_w))
                                                                .h_full()
                                                                .rounded(px(999.0))
                                                                .bg(if is_aligned { p.success } else { rgb(0x8B5CF6).into() }),
                                                        ),
                                                )
                                            }),
                                    )
                                }),
                        )
                        // Live captured pose strip while running
                        .when(is_running && !self.kyc.live_captures.is_empty(), |col| {
                            col.child(
                                div()
                                    .p(px(12.0))
                                    .rounded(px(10.0))
                                    .bg(p.bg_panel)
                                    .border_1()
                                    .border_color(p.border)
                                    .flex()
                                    .flex_col()
                                    .gap(px(8.0))
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(p.text_secondary)
                                            .child(format!(
                                                "Captured Pose Angles ({} / 5)",
                                                self.kyc.live_captures.len()
                                            )),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(10.0))
                                            .children(POSE_ORDER.into_iter().map(|(key, label)| {
                                                let found = self.kyc.live_captures.iter().find(|c| c.key == key);
                                                div()
                                                    .w(px(90.0))
                                                    .flex()
                                                    .flex_col()
                                                    .items_center()
                                                    .gap(px(4.0))
                                                    .child(
                                                        div()
                                                            .w(px(90.0))
                                                            .h(px(90.0))
                                                            .rounded(px(8.0))
                                                            .overflow_hidden()
                                                            .bg(p.bg_elevated)
                                                            .border_1()
                                                            .border_color(if found.is_some() { p.success } else { p.border })
                                                            .flex()
                                                            .items_center()
                                                            .justify_center()
                                                            .when_some(found, |box_el, card| {
                                                                box_el.child(
                                                                    img(card.image.clone())
                                                                        .size_full()
                                                                        .object_fit(ObjectFit::Cover),
                                                                )
                                                            })
                                                            .when(found.is_none(), |box_el| {
                                                                box_el.child(
                                                                    div()
                                                                        .text_size(px(10.5))
                                                                        .text_color(p.text_muted)
                                                                        .child("Pending"),
                                                                )
                                                            }),
                                                    )
                                                    .child(
                                                        div()
                                                            .text_size(px(10.5))
                                                            .text_color(if found.is_some() { p.success } else { p.text_muted })
                                                            .child(label),
                                                    )
                                            })),
                                    ),
                            )
                        })
                    })
                    // === FULL 9-GATE VERDICT & RISK-TIER DASHBOARD ===
                    .when_some(if is_running { None } else { self.kyc.latest.clone() }, |el, v| {
                        let decision_col = match v.decision.as_str() {
                            "PASS" => p.success,
                            "REVIEW" => p.warning,
                            _ => p.danger,
                        };
                        let decision_soft = match v.decision.as_str() {
                            "PASS" => p.success_soft,
                            "REVIEW" => p.warning_soft,
                            _ => p.danger_soft,
                        };
                        let decision_icon = match v.decision.as_str() {
                            "PASS" => LucideIcon::CircleCheck,
                            "REVIEW" => LucideIcon::TriangleAlert,
                            _ => LucideIcon::CircleX,
                        };

                        let mut meta_parts = vec![format!("Evaluated in {:.2}s", v.elapsed_ms / 1000.0)];
                        if v.frames_evaluated > 0 {
                            meta_parts.push(format!("{} frame(s)", v.frames_evaluated));
                        }
                        if v.head_turn_span_deg > 0.0 {
                            meta_parts.push(format!("{:.0}° head-turn span", v.head_turn_span_deg));
                        }

                        let verdict_photos = self.kyc.verdict_photos.clone();
                        let saved_dir = v.saved_dataset_dir.clone();

                        el.child(
                            div()
                                .p(px(16.0))
                                .rounded(px(12.0))
                                .bg(p.bg_panel)
                                .border_1()
                                .border_color(p.border)
                                .flex()
                                .flex_col()
                                .gap(px(12.0))
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .justify_between()
                                        .gap(px(12.0))
                                        .child(
                                            div()
                                                .flex()
                                                .items_center()
                                                .gap(px(12.0))
                                                .child(
                                                    div()
                                                        .size(px(38.0))
                                                        .rounded(px(10.0))
                                                        .bg(decision_soft)
                                                        .flex()
                                                        .items_center()
                                                        .justify_center()
                                                        .child(lucide_icon(decision_icon, 21.0, decision_col)),
                                                )
                                                .child(
                                                    div()
                                                        .flex()
                                                        .flex_col()
                                                        .gap(px(3.0))
                                                        .child(
                                                            div()
                                                                .flex()
                                                                .items_center()
                                                                .flex_wrap()
                                                                .gap(px(7.0))
                                                                .child(
                                                                    div()
                                                                        .text_size(px(15.5))
                                                                        .font_weight(FontWeight::BOLD)
                                                                        .text_color(decision_col)
                                                                        .child(format!("{} · {:.1} / 100", v.verdict_label, v.score)),
                                                                )
                                                                .child(
                                                                    div()
                                                                        .px(px(7.0))
                                                                        .py(px(2.0))
                                                                        .rounded(px(5.0))
                                                                        .bg(decision_soft)
                                                                        .text_size(px(10.0))
                                                                        .font_weight(FontWeight::SEMIBOLD)
                                                                        .text_color(decision_col)
                                                                        .child(format!("{} RISK · {}", v.risk_tier, v.recommended_action)),
                                                                )
                                                                .child(
                                                                    div()
                                                                        .px(px(7.0))
                                                                        .py(px(2.0))
                                                                        .rounded(px(5.0))
                                                                        .bg(p.bg_elevated)
                                                                        .text_size(px(10.0))
                                                                        .text_color(p.text_secondary)
                                                                        .child(v.mode.clone()),
                                                                ),
                                                        )
                                                        .child(
                                                            div()
                                                                .text_size(px(11.5))
                                                                .text_color(p.text_muted)
                                                                .child(meta_parts.join(" · ")),
                                                        ),
                                                ),
                                        )
                                        .child(
                                            div()
                                                .id("kyc-run-again-btn")
                                                .px(px(10.0))
                                                .py(px(5.5))
                                                .rounded(px(7.0))
                                                .cursor_pointer()
                                                .bg(p.bg_elevated)
                                                .hover(move |s| s.bg(p.bg_hover))
                                                .flex()
                                                .items_center()
                                                .gap(px(5.0))
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.kyc.phase = KycPhase::Idle;
                                                    cx.notify();
                                                }))
                                                .child(lucide_icon(LucideIcon::RotateCcw, 12.5, p.text_primary))
                                                .child(
                                                    div()
                                                        .text_size(px(11.5))
                                                        .font_weight(FontWeight::MEDIUM)
                                                        .text_color(p.text_primary)
                                                        .child("Back to Camera"),
                                                ),
                                        ),
                                )
                                // Flags Strip
                                .child(
                                    div()
                                        .flex()
                                        .flex_wrap()
                                        .gap(px(6.0))
                                        .when(v.flags.is_empty(), |row| {
                                            row.child(
                                                div()
                                                    .px(px(9.0))
                                                    .py(px(4.0))
                                                    .rounded(px(6.0))
                                                    .bg(p.success_soft)
                                                    .flex()
                                                    .items_center()
                                                    .gap(px(5.0))
                                                    .child(lucide_icon(LucideIcon::Check, 12.5, p.success))
                                                    .child(
                                                        div()
                                                            .text_size(px(11.5))
                                                            .font_weight(FontWeight::MEDIUM)
                                                            .text_color(p.success)
                                                            .child("All Checks Passed — Zero Flags"),
                                                    ),
                                            )
                                        })
                                        .children(v.flags.iter().map(|flag| {
                                            div()
                                                .px(px(8.5))
                                                .py(px(3.5))
                                                .rounded(px(6.0))
                                                .bg(p.danger_soft)
                                                .text_size(px(10.5))
                                                .font_weight(FontWeight::MEDIUM)
                                                .text_color(p.danger)
                                                .child(flag.clone())
                                        })),
                                )
                                // Reference + Captured Face Angles Strip
                                .when(!verdict_photos.is_empty(), |card| {
                                    card.child(div().h(px(1.0)).w_full().bg(p.border_subtle))
                                        .child(
                                            div()
                                                .flex()
                                                .flex_col()
                                                .gap(px(8.0))
                                                .child(
                                                    div()
                                                        .flex()
                                                        .items_center()
                                                        .justify_between()
                                                        .child(
                                                            div()
                                                                .text_size(px(12.0))
                                                                .font_weight(FontWeight::SEMIBOLD)
                                                                .text_color(p.text_primary)
                                                                .child("Reference & Captured Face Angles"),
                                                        )
                                                        .when(v.head_turn_span_deg > 0.0, |hdr| {
                                                            hdr.child(
                                                                div()
                                                                    .text_size(px(11.0))
                                                                    .text_color(p.text_muted)
                                                                    .child(format!(
                                                                        "Left↔Right Yaw Span: {:.1}°",
                                                                        v.head_turn_span_deg
                                                                    )),
                                                            )
                                                        }),
                                                )
                                                .child(
                                                    div()
                                                        .flex()
                                                        .flex_wrap()
                                                        .gap(px(9.0))
                                                        .children(verdict_photos.into_iter().map(|photo| {
                                                            let is_ref = photo.key == "reference";
                                                            let ps = photo.pose_score.clone();
                                                            div()
                                                                .w(px(126.0))
                                                                .p(px(5.5))
                                                                .rounded(px(9.0))
                                                                .bg(p.bg_elevated)
                                                                .flex()
                                                                .flex_col()
                                                                .gap(px(4.5))
                                                                .child(
                                                                    div()
                                                                        .w(px(115.0))
                                                                        .h(px(115.0))
                                                                        .rounded(px(7.0))
                                                                        .overflow_hidden()
                                                                        .bg(p.bg_viewport)
                                                                        .child(
                                                                            img(photo.image)
                                                                                .size_full()
                                                                                .object_fit(ObjectFit::Cover),
                                                                        ),
                                                                )
                                                                .child(
                                                                    div()
                                                                        .flex()
                                                                        .items_center()
                                                                        .justify_between()
                                                                        .child(
                                                                            div()
                                                                                .text_size(px(11.0))
                                                                                .font_weight(FontWeight::SEMIBOLD)
                                                                                .text_color(if is_ref { p.accent } else { p.text_primary })
                                                                                .child(photo.label),
                                                                        )
                                                                        .when_some(ps.as_ref(), |row, s| {
                                                                            row.child(
                                                                                div()
                                                                                    .text_size(px(9.5))
                                                                                    .text_color(p.text_muted)
                                                                                    .child(if photo.key == "up" || photo.key == "down" {
                                                                                        format!("P {:+.0}°", s.pitch_deg)
                                                                                    } else {
                                                                                        format!("Y {:+.0}°", s.yaw_deg)
                                                                                    }),
                                                                            )
                                                                        }),
                                                                )
                                                                .when_some(ps, |col, s| {
                                                                    let id_col = if !s.detected || s.arcface < 0.48 || s.adaface < 0.42 {
                                                                        p.danger
                                                                    } else if s.arcface < 0.62 || s.adaface < 0.56 {
                                                                        p.warning
                                                                    } else {
                                                                        p.success
                                                                    };
                                                                    col.child(
                                                                        div()
                                                                            .flex()
                                                                            .flex_col()
                                                                            .gap(px(1.0))
                                                                            .child(
                                                                                div()
                                                                                    .text_size(px(10.0))
                                                                                    .font_weight(FontWeight::MEDIUM)
                                                                                    .text_color(id_col)
                                                                                    .child(if s.detected {
                                                                                        format!("AF {:.2} · Ada {:.2}", s.arcface, s.adaface)
                                                                                    } else {
                                                                                        "No face".into()
                                                                                    }),
                                                                            )
                                                                            .when(s.detected, |m| {
                                                                                m.child(
                                                                                    div()
                                                                                        .text_size(px(9.5))
                                                                                        .text_color(p.text_muted)
                                                                                        .child(format!("ViT {:.0}% real", s.df_real_pct)),
                                                                                )
                                                                            }),
                                                                    )
                                                                })
                                                        })),
                                                ),
                                        )
                                }),
                        )
                        // All 9 Scored Biometric Gate Cards
                        .when(!v.gates.is_empty(), |col| {
                            col.child(
                                div()
                                    .flex()
                                    .flex_wrap()
                                    .gap(px(10.0))
                                    .children(v.gates.into_iter().map(|g| {
                                        let (st_col, st_soft, st_icon) = match g.status.as_str() {
                                            "PASS" => (p.success, p.success_soft, LucideIcon::CircleCheck),
                                            "REVIEW" => (p.warning, p.warning_soft, LucideIcon::TriangleAlert),
                                            "FAIL" => (p.danger, p.danger_soft, LucideIcon::CircleX),
                                            _ => (p.text_muted, p.bg_elevated, LucideIcon::ShieldCheck),
                                        };
                                        let ratio = if g.max > 0.0 {
                                            (g.score / g.max).clamp(0.0, 1.0) as f32
                                        } else {
                                            0.0
                                        };
                                        let score_label = if g.max > 0.0 {
                                            format!("{:.1} / {:.0}", g.score, g.max)
                                        } else {
                                            "Skipped".into()
                                        };
                                        div()
                                            .flex_1()
                                            .min_w(px(240.0))
                                            .overflow_hidden()
                                            .p(px(12.0))
                                            .rounded(px(10.0))
                                            .bg(p.bg_panel)
                                            .border_1()
                                            .border_color(p.border)
                                            .flex()
                                            .flex_col()
                                            .gap(px(6.5))
                                            .child(
                                                div()
                                                    .flex()
                                                    .items_center()
                                                    .justify_between()
                                                    .gap(px(6.0))
                                                    .child(
                                                        div()
                                                            .flex_1()
                                                            .min_w_0()
                                                            .flex()
                                                            .items_center()
                                                            .gap(px(6.0))
                                                            .child(div().flex_shrink_0().child(lucide_icon(st_icon, 13.5, st_col)))
                                                            .child(
                                                                div()
                                                                    .flex_1()
                                                                    .min_w_0()
                                                                    .text_size(px(11.5))
                                                                    .font_weight(FontWeight::SEMIBOLD)
                                                                    .text_color(p.text_primary)
                                                                    .child(g.title),
                                                            ),
                                                    )
                                                    .child(
                                                        div()
                                                            .flex_shrink_0()
                                                            .px(px(5.5))
                                                            .py(px(1.5))
                                                            .rounded(px(4.0))
                                                            .bg(st_soft)
                                                            .text_size(px(9.5))
                                                            .font_weight(FontWeight::SEMIBOLD)
                                                            .text_color(st_col)
                                                            .child(g.status),
                                                    ),
                                            )
                                            .child(
                                                div()
                                                    .flex()
                                                    .items_center()
                                                    .gap(px(8.0))
                                                    .child(
                                                        div()
                                                            .flex_1()
                                                            .h(px(4.5))
                                                            .rounded(px(999.0))
                                                            .bg(p.bg_elevated)
                                                            .overflow_hidden()
                                                            .child(
                                                                div()
                                                                    .w(relative(ratio))
                                                                    .h_full()
                                                                    .rounded(px(999.0))
                                                                    .bg(st_col),
                                                            ),
                                                    )
                                                    .child(
                                                        div()
                                                            .text_size(px(10.0))
                                                            .font_weight(FontWeight::MEDIUM)
                                                            .text_color(p.text_secondary)
                                                            .child(score_label),
                                                    ),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(11.0))
                                                    .font_weight(FontWeight::MEDIUM)
                                                    .text_color(p.text_primary)
                                                    .child(g.summary),
                                            )
                                            .when(!g.detail.is_empty(), |c| {
                                                c.child(
                                                    div()
                                                        .text_size(px(10.0))
                                                        .text_color(p.text_muted)
                                                        .child(g.detail),
                                                )
                                            })
                                            .when(show_guide, |c| {
                                                c.child(
                                                    div()
                                                        .pt(px(4.5))
                                                        .border_t_1()
                                                        .border_color(p.border_subtle)
                                                        .text_size(px(9.5))
                                                        .text_color(p.text_secondary)
                                                        .child(kyc_gate_principle(&g.id)),
                                                )
                                            })
                                    })),
                            )
                        })
                        .when_some(saved_dir, |col, dir_str| {
                            let dir_for_click = PathBuf::from(&dir_str);
                            col.child(
                                div()
                                    .px(px(12.0))
                                    .py(px(8.5))
                                    .rounded(px(9.0))
                                    .bg(p.bg_panel)
                                    .border_1()
                                    .border_color(p.border)
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(10.0))
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(8.0))
                                            .min_w_0()
                                            .child(lucide_icon(LucideIcon::FolderOpen, 13.5, p.text_secondary))
                                            .child(
                                                div()
                                                    .text_size(px(11.0))
                                                    .text_color(p.text_secondary)
                                                    .child("Saved forensic report & captures:"),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(10.5))
                                                    .text_color(p.text_muted)
                                                    .truncate()
                                                    .child(dir_str),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .id("kyc-reveal-report-btn")
                                            .flex_shrink_0()
                                            .px(px(9.0))
                                            .py(px(4.0))
                                            .rounded(px(6.0))
                                            .cursor_pointer()
                                            .bg(p.bg_elevated)
                                            .hover(move |s| s.bg(p.bg_hover))
                                            .text_size(px(11.0))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(p.text_primary)
                                            .on_click(move |_, _, cx| {
                                                cx.reveal_path(&dir_for_click);
                                            })
                                            .child("Reveal in Finder"),
                                    ),
                            )
                        })
                    })
                    // Session History
                    .when(!is_running && !self.kyc.history.is_empty(), |col| {
                        let hist = self.kyc.history.clone();
                        col.child(
                            div()
                                .p(px(14.0))
                                .rounded(px(10.0))
                                .bg(p.bg_panel)
                                .border_1()
                                .border_color(p.border)
                                .flex()
                                .flex_col()
                                .gap(px(7.0))
                                .child(
                                    div()
                                        .text_size(px(12.0))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(p.text_primary)
                                        .child(format!("Session History ({})", hist.len())),
                                )
                                .children(hist.into_iter().map(|h| {
                                    let (hc, hsoft) = match h.decision.as_str() {
                                        "PASS" => (p.success, p.success_soft),
                                        "REVIEW" => (p.warning, p.warning_soft),
                                        _ => (p.danger, p.danger_soft),
                                    };
                                    div()
                                        .py(px(5.5))
                                        .border_t_1()
                                        .border_color(p.border_subtle)
                                        .flex()
                                        .items_center()
                                        .justify_between()
                                        .gap(px(10.0))
                                        .child(
                                            div()
                                                .flex()
                                                .items_center()
                                                .gap(px(8.0))
                                                .child(
                                                    div()
                                                        .px(px(6.0))
                                                        .py(px(1.5))
                                                        .rounded(px(4.0))
                                                        .bg(hsoft)
                                                        .text_size(px(9.5))
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .text_color(hc)
                                                        .child(format!("{} · {}", h.decision, h.risk_tier)),
                                                )
                                                .child(
                                                    div()
                                                        .text_size(px(11.5))
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .text_color(p.text_primary)
                                                        .child(format!("{:.1} / 100", h.score)),
                                                )
                                                .child(
                                                    div()
                                                        .text_size(px(10.5))
                                                        .text_color(p.text_muted)
                                                        .child(format!(
                                                            "AF {:.2} · Ada {:.2} · PAD {:.0}% · ViT {:.0}% · {:.0}y",
                                                            h.metrics.arcface,
                                                            h.metrics.adaface,
                                                            h.metrics.pad_live_pct,
                                                            h.metrics.df_real_pct,
                                                            h.metrics.pred_age
                                                        )),
                                                ),
                                        )
                                        .child(
                                            div()
                                                .px(px(7.0))
                                                .py(px(2.0))
                                                .rounded(px(4.5))
                                                .bg(p.bg_elevated)
                                                .text_size(px(10.0))
                                                .text_color(p.text_secondary)
                                                .child(h.mode),
                                        )
                                })),
                        )
                    }),
            )
            // Bottom Docked Studio Action Bar (zero clipping on 1360px+ windows, matches LiveStage!)
            .child(
                div()
                    .h(px(52.0))
                    .w_full()
                    .px(px(16.0))
                    .bg(p.bg_panel)
                    .border_t_1()
                    .border_color(p.border)
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(10.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .id("kyc-upload-photo-btn")
                                    .px(px(10.0))
                                    .py(px(6.0))
                                    .rounded(px(7.0))
                                    .cursor_pointer()
                                    .bg(p.bg_elevated)
                                    .hover(move |s| s.bg(p.bg_hover))
                                    .flex()
                                    .items_center()
                                    .gap(px(5.0))
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.pick_and_run_photo_kyc(window, cx);
                                    }))
                                    .child(lucide_icon(LucideIcon::Upload, 13.0, p.text_secondary))
                                    .child(
                                        div()
                                            .text_size(px(12.0))
                                            .text_color(p.text_primary)
                                            .child("Choose Photo…"),
                                    ),
                            )
                            .child(
                                div()
                                    .id("kyc-static-btn")
                                    .px(px(10.0))
                                    .py(px(6.0))
                                    .rounded(px(7.0))
                                    .cursor_pointer()
                                    .bg(p.bg_elevated)
                                    .hover(move |s| s.bg(p.bg_hover))
                                    .text_size(px(12.0))
                                    .text_color(p.text_primary)
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.run_static_kyc_sample(window, cx);
                                    }))
                                    .child("Static Photo"),
                            )
                            .child(
                                div()
                                    .id("kyc-quick-btn")
                                    .px(px(10.0))
                                    .py(px(6.0))
                                    .rounded(px(7.0))
                                    .cursor_pointer()
                                    .bg(p.bg_elevated)
                                    .hover(move |s| s.bg(p.bg_hover))
                                    .flex()
                                    .items_center()
                                    .gap(px(5.0))
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.run_quick_live_kyc(window, cx);
                                    }))
                                    .child(lucide_icon(LucideIcon::Zap, 13.0, p.text_secondary))
                                    .child(
                                        div()
                                            .text_size(px(12.0))
                                            .text_color(p.text_primary)
                                            .child("Quick Live"),
                                    ),
                            ),
                    )
                    .child(
                        div()
                            .id("kyc-start-full-btn")
                            .px(px(14.0))
                            .py(px(6.5))
                            .rounded(px(7.5))
                            .cursor_pointer()
                            .bg(if is_running { p.bg_elevated } else { p.primary_btn_bg })
                            .flex()
                            .items_center()
                            .gap(px(6.5))
                            .on_click(cx.listener(move |this, _, window, cx| {
                                if !is_running {
                                    this.run_full_live_kyc(window, cx);
                                }
                            }))
                            .child(lucide_icon(
                                LucideIcon::ShieldCheck,
                                14.0,
                                if is_running { p.text_muted } else { p.primary_btn_fg },
                            ))
                            .child(
                                div()
                                    .text_size(px(12.5))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(if is_running { p.text_muted } else { p.primary_btn_fg })
                                    .child(if is_running {
                                        "Detection Running…"
                                    } else {
                                        "Start Guided Detection"
                                    }),
                            ),
                    ),
            )
            // Full-stage 5-Color 3D Flash illumination overlay when active
            .when_some(flash_rgb, |el, [r, g, b]| {
                let hex_col = ((r as u32) << 16) | ((g as u32) << 8) | (b as u32);
                el.child(
                    div()
                        .absolute()
                        .inset_0()
                        .bg(rgb(hex_col))
                        .flex()
                        .items_center()
                        .justify_center()
                        .child(
                            div()
                                .px(px(16.0))
                                .py(px(8.0))
                                .rounded(px(10.0))
                                .bg(hsla(0.0, 0.0, 0.0, 0.55))
                                .text_size(px(14.0))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(rgb(0xFFFFFF))
                                .child(format!(
                                    "3D Reflectance Flash {}/5 — hold still",
                                    self.kyc.flash_idx + 1,
                                )),
                        ),
                )
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[::core::prelude::v1::test]
    fn test_parse_kyc_verdict_matches_9_gate_v2_schema() {
        let sample_worker_json: serde_json::Value = serde_json::from_str(
            r#"{
            "ok": true,
            "mode": "full",
            "decision": "PASS",
            "verdict_label": "PASS — Authentic / Verified",
            "risk_tier": "LOW",
            "recommended_action": "APPROVE",
            "score": 92.6,
            "elapsed_ms": 2380.4,
            "frames_evaluated": 5,
            "flags": [],
            "gates": [
                {"id": "identity", "title": "1:1 Dual Identity", "score": 26.2, "max": 28, "status": "PASS", "summary": "ArcFace 0.786 · AdaFace 0.739", "detail": "Dual 512-D match across 5 frame(s)"},
                {"id": "fiqa", "title": "ISO 29794-5 Quality", "score": 8.0, "max": 8, "status": "PASS", "summary": "L* 62 · Shadow Δ3.1 · Glare 0.2%", "detail": "Focus 180 · EAR 0.26 · MAR 0.03"},
                {"id": "pad", "title": "Multi-Scale Passive PAD", "score": 13.8, "max": 14, "status": "PASS", "summary": "98.8% Live · Moire z=3.2", "detail": "MiniFASNetV2 (2.7x + 4.0x context) & 2D FFT screen-grid spectrum"},
                {"id": "deepfake", "title": "Anti-Deepfake ViT + NPR", "score": 11.2, "max": 12, "status": "PASS", "summary": "91.5% Authentic · NPR ratio 1.05", "detail": "Deep-Fake-Detector-v2 ViT + CVPR-24 NPR face/neck upsampling residual"},
                {"id": "zoom_3d", "title": "3D Proximity & Depth", "score": 9.5, "max": 10, "status": "PASS", "summary": "Scale +22% · ΔPersp +0.0190 · Z 0.42", "detail": "Pinhole nose/cheek foreshortening & 1k3d68 3D topographic relief"},
                {"id": "flash", "title": "3D Color Flash", "score": 9.4, "max": 10, "status": "PASS", "summary": "Sync r=0.94 · 3D spread=0.31", "detail": "NDSS 2018 randomized RGB reflection timing & 3D Lambertian depth"},
                {"id": "challenge", "title": "Random Pose Challenge", "score": 8.0, "max": 8, "status": "PASS", "summary": "5/5 poses · Span 58°", "detail": "Server-verified randomized turn sequence & chronological cadence"},
                {"id": "demographics", "title": "Age & Gender", "score": 4.9, "max": 5, "status": "PASS", "summary": "38.0y vs Ref 40y · Male", "detail": "Age delta 2.0y · Gender matched"},
                {"id": "ocular_skin", "title": "FISWG Ocular, Skin & Seam", "score": 9.2, "max": 10, "status": "PASS", "summary": "Iris +4.2 · Skin b* +13.1 · Jaw 0.041", "detail": "Lid Δb* 1.9 · Neck seam ΔLab 4.2 · FFT 0.91"}
            ],
            "pose_scores": {
                "down":   {"detected": true, "arcface": 0.76, "adaface": 0.71, "df_real_pct": 89.2, "yaw_deg": 1.1, "pitch_deg": 12.4},
                "center": {"detected": true, "arcface": 0.81, "adaface": 0.76, "df_real_pct": 94.0, "yaw_deg": -0.8, "pitch_deg": 1.0},
                "left":   {"detected": true, "arcface": 0.78, "adaface": 0.73, "df_real_pct": 90.5, "yaw_deg": 29.6, "pitch_deg": 0.4},
                "right":  {"detected": true, "arcface": 0.77, "adaface": 0.72, "df_real_pct": 91.1, "yaw_deg": -28.8, "pitch_deg": -0.5},
                "up":     {"detected": true, "arcface": 0.79, "adaface": 0.74, "df_real_pct": 92.7, "yaw_deg": 0.3, "pitch_deg": -10.8}
            },
            "head_turn_span_deg": 58.4,
            "saved_dataset_dir": "/tmp/kyc_test_v2",
            "metrics": {
                "arcface": 0.786,
                "adaface": 0.739,
                "pad_live_pct": 98.8,
                "df_real_pct": 91.5,
                "pred_age": 38.0,
                "ref_age": 40.0
            }
        }"#,
        )
        .unwrap();

        let v = parse_kyc_verdict("Full Anti-Deepfake", &sample_worker_json);
        assert_eq!(v.decision, "PASS");
        assert_eq!(v.risk_tier, "LOW");
        assert_eq!(v.recommended_action, "APPROVE");
        assert!((v.score - 92.6).abs() < 1e-6);
        assert_eq!(v.gates.len(), 9, "all 9 kyc_worker.py v2 gates must parse without silent drop");
        assert_eq!(v.gates[1].id, "fiqa");
        assert_eq!(v.gates[4].id, "zoom_3d");
        assert_eq!(v.gates[6].id, "challenge");
        let keys: Vec<&str> = v.pose_scores.iter().map(|p| p.key.as_str()).collect();
        assert_eq!(keys, vec!["center", "left", "right", "up", "down"]);
    }

    #[::core::prelude::v1::test]
    fn test_random_pose_challenge_contains_all_four_directions_uniquely() {
        for seed in 0..32_u64 {
            let seq = next_random_pose_challenge(seed);
            assert!(seq.contains(&KycPhase::Left));
            assert!(seq.contains(&KycPhase::Right));
            assert!(seq.contains(&KycPhase::Up));
            assert!(seq.contains(&KycPhase::Down));
        }
        // Across 32 seeds, shuffling must actually produce multiple distinct orders
        let s0 = next_random_pose_challenge(1);
        let s1 = next_random_pose_challenge(1001);
        let s2 = next_random_pose_challenge(99991);
        assert!(s0 != s1 || s1 != s2, "challenge order must vary across sessions");
    }

    #[::core::prelude::v1::test]
    fn test_proximity_predicates_require_real_scale_change() {
        let far = LivePoseTelemetry {
            face_detected: true,
            yaw: 0.0,
            pitch: 0.0,
            yaw_deg: 0.0,
            pitch_deg: 0.0,
            cx: 0.5,
            cy: 0.5,
            face_scale: 0.24,
        };
        let near = LivePoseTelemetry { face_scale: 0.36, ..far };
        assert!(pose_matches_proximity_far(&far, 0.30));
        assert!(!pose_matches_proximity_near(&far, 0.33));
        assert!(pose_matches_proximity_near(&near, 0.33));
        assert!(!pose_matches_proximity_far(&near, 0.30));

        // Realistic MacBook desk distance (face_scale = 0.57): must yield ergonomic Far <= 0.48 & Near >= +18%
        let (desk_far, desk_near) = compute_proximity_targets(0.57);
        assert!((0.44..=0.48).contains(&desk_far), "desk_far={desk_far}");
        assert!(desk_near >= desk_far * 1.17, "desk_near={desk_near} vs desk_far={desk_far}");
        let seated_back = LivePoseTelemetry { face_scale: 0.46, ..far };
        let seated_near = LivePoseTelemetry { face_scale: 0.57, ..far };
        assert!(pose_matches_proximity_far(&seated_back, desk_far));
        assert!(pose_matches_proximity_near(&seated_near, desk_near));
        // Turning sideways during ProximityFar must not match
        let turned_sideways = LivePoseTelemetry { yaw: 0.56, ..seated_back };
        assert!(!pose_matches_proximity_far(&turned_sideways, desk_far));
    }

    #[::core::prelude::v1::test]
    fn test_pose_hold_predicates_enforce_direction_and_sign() {
        let base = LivePoseTelemetry {
            face_detected: true,
            yaw: 0.0,
            pitch: 0.0,
            yaw_deg: 0.0,
            pitch_deg: 0.0,
            cx: 0.5,
            cy: 0.5,
            face_scale: 0.30,
        };
        assert!(pose_matches_center(&base));
        // Off-center faces (e.g., clipped at top edge cy=0.16 or shifted side cx=0.25) must NOT match Center
        assert!(!pose_matches_center(&LivePoseTelemetry { cy: 0.16, ..base }));
        assert!(!pose_matches_center(&LivePoseTelemetry { cy: 0.80, ..base }));
        assert!(!pose_matches_center(&LivePoseTelemetry { cx: 0.25, ..base }));
        assert!(!pose_matches_proximity_far(&LivePoseTelemetry { cy: 0.18, ..base }, 0.45));
        assert!(!pose_matches_left(&base));
        assert!(!pose_matches_right(&base));

        let turned_left = LivePoseTelemetry { yaw: 0.48, ..base };
        assert!(pose_matches_left(&turned_left));
        assert!(!pose_matches_right(&turned_left));

        let turned_right = LivePoseTelemetry { yaw: -0.48, ..base };
        assert!(pose_matches_right(&turned_right));
        assert!(!pose_matches_left(&turned_right));

        let tilted_up = LivePoseTelemetry { pitch: -0.22, ..base };
        assert!(pose_matches_up(&tilted_up));
        assert!(!pose_matches_down(&tilted_up));

        let tilted_down = LivePoseTelemetry { pitch: 0.25, ..base };
        assert!(pose_matches_down(&tilted_down));
        assert!(!pose_matches_up(&tilted_down));
    }

    #[::core::prelude::v1::test]
    fn test_pose_hold_accumulator_decays_when_off_target() {
        let (h1, p1) = advance_hold_ms(0.0, 200.0, true, 400.0);
        assert!((h1 - 200.0).abs() < 1e-5);
        assert!((p1 - 0.5).abs() < 1e-5);

        let (h2, p2) = advance_hold_ms(h1, 100.0, false, 400.0);
        assert!((h2 - 60.0).abs() < 1e-5);
        assert!((p2 - 0.15).abs() < 1e-5);
    }
}
