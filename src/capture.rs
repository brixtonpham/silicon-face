//! Guided Face Capture Engine (`Capture Studio`).
//!
//! Guides the user through an Apple Face-ID style multi-angle + expression capture
//! flow, evaluates real-time framing, lighting, sharpness, and 3D head pose proxy
//! via SCRFD 5-point landmarks, records a full-resolution H.264 VideoToolbox MP4,
//! and curates sharp pose-diverse keyframes into a self-contained Capture Session
//! Bundle (`~/.cache/silicon-face/captures/<session_id>/`) ready for downstream
//! multi-angle PoseBank use or cloud auto fine-tuning.

use crate::align::DetectedFace;
use crate::pipeline::FaceSwapPipeline;
use crate::pose_bank::estimate_pose_proxy;
use anyhow::{Context, Result, bail};
use image::codecs::jpeg::JpegEncoder;
use image::{ColorType, ImageBuffer, Rgb};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::thread::JoinHandle;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub const NUM_RING_SECTORS: usize = 12;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaptureStepId {
    Center,
    Left,
    Right,
    Up,
    Down,
    Orbit,
    Expressions,
}

impl CaptureStepId {
    pub const ALL: [CaptureStepId; 7] = [
        CaptureStepId::Center,
        CaptureStepId::Left,
        CaptureStepId::Right,
        CaptureStepId::Up,
        CaptureStepId::Down,
        CaptureStepId::Orbit,
        CaptureStepId::Expressions,
    ];

    pub fn index(self) -> usize {
        match self {
            CaptureStepId::Center => 0,
            CaptureStepId::Left => 1,
            CaptureStepId::Right => 2,
            CaptureStepId::Up => 3,
            CaptureStepId::Down => 4,
            CaptureStepId::Orbit => 5,
            CaptureStepId::Expressions => 6,
        }
    }

    pub fn from_index(idx: usize) -> Option<Self> {
        Self::ALL.get(idx).copied()
    }

    pub fn slug(self) -> &'static str {
        match self {
            CaptureStepId::Center => "center",
            CaptureStepId::Left => "left",
            CaptureStepId::Right => "right",
            CaptureStepId::Up => "up",
            CaptureStepId::Down => "down",
            CaptureStepId::Orbit => "orbit",
            CaptureStepId::Expressions => "expressions",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            CaptureStepId::Center => "Look Straight",
            CaptureStepId::Left => "Turn Left",
            CaptureStepId::Right => "Turn Right",
            CaptureStepId::Up => "Tilt Up",
            CaptureStepId::Down => "Tilt Down",
            CaptureStepId::Orbit => "Slow Circle",
            CaptureStepId::Expressions => "Speak & Smile",
        }
    }

    pub fn instruction(self) -> &'static str {
        match self {
            CaptureStepId::Center => "Center your face inside the ring with a relaxed, neutral expression.",
            CaptureStepId::Left => "Slowly turn your head to the left until your profile reaches ~45°.",
            CaptureStepId::Right => "Slowly turn your head to the right until your profile reaches ~45°.",
            CaptureStepId::Up => "Gently tilt your chin upward while keeping both eyes in frame.",
            CaptureStepId::Down => "Gently tilt your chin downward toward the bottom of the ring.",
            CaptureStepId::Orbit => "Roll your head smoothly in one slow circle to cover diagonal angles.",
            CaptureStepId::Expressions => "Smile naturally, blink, and say a short phrase aloud for 4 seconds.",
        }
    }

    pub fn target_frames(self) -> usize {
        match self {
            CaptureStepId::Center => 8,
            CaptureStepId::Left => 9,
            CaptureStepId::Right => 9,
            CaptureStepId::Up => 7,
            CaptureStepId::Down => 7,
            CaptureStepId::Orbit => 12,
            CaptureStepId::Expressions => 14,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepProgressDto {
    pub id: CaptureStepId,
    pub index: usize,
    pub title: String,
    pub instruction: String,
    pub captured: usize,
    pub target: usize,
    pub completed: bool,
    pub skipped: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameTelemetry {
    pub face_detected: bool,
    /// Mirror-intuitive screen yaw in [-1.0..1.0] (negative = left, positive = right).
    pub yaw: f32,
    /// Estimated yaw in degrees (screen space).
    pub yaw_deg: f32,
    /// Pitch in [-1.0..1.0] (negative = looking up, positive = looking down).
    pub pitch: f32,
    /// Estimated pitch in degrees.
    pub pitch_deg: f32,
    /// Head roll angle in degrees.
    pub roll_deg: f32,
    /// Normalized bounding box [x1, y1, x2, y2] in raw frame coordinates (0..1).
    pub bbox_norm: [f32; 4],
    /// Face height / frame height.
    pub face_scale: f32,
    /// Laplacian variance sharpness score on the face crop.
    pub sharpness: f32,
    /// Mean luma (0..255) on the face crop.
    pub brightness: f32,
    /// "good" | "too_far" | "too_close" | "no_face"
    pub distance_status: String,
    /// "good" | "too_dark" | "too_bright" | "no_face"
    pub lighting_status: String,
    pub centered: bool,
    pub sharp_ok: bool,
    pub quality_ok: bool,
    pub hint: String,
}

impl Default for FrameTelemetry {
    fn default() -> Self {
        Self {
            face_detected: false,
            yaw: 0.0,
            yaw_deg: 0.0,
            pitch: 0.0,
            pitch_deg: 0.0,
            roll_deg: 0.0,
            bbox_norm: [0.0; 4],
            face_scale: 0.0,
            sharpness: 0.0,
            brightness: 0.0,
            distance_status: "no_face".into(),
            lighting_status: "no_face".into(),
            centered: false,
            sharp_ok: false,
            quality_ok: false,
            hint: "Position your face inside the guide ring".into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CuratedFrameMeta {
    pub filename: String,
    pub step_id: CaptureStepId,
    pub yaw: f32,
    pub pitch: f32,
    pub roll_deg: f32,
    pub sharpness: f32,
    pub brightness: f32,
    pub bbox_norm: [f32; 4],
    pub timestamp_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaptureSessionManifest {
    pub session_id: String,
    pub label: String,
    pub created_at_unix: u64,
    pub source_kind: String, // "webcam" | "imported_video"
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub duration_s: f64,
    pub total_frames: u32,
    pub coverage_score: u32,
    pub center_hits: u32,
    pub sectors: [u32; NUM_RING_SECTORS],
    pub avg_sharpness: f32,
    pub avg_brightness: f32,
    pub face_detection_rate: f32,
    pub has_video: bool,
    pub bundle_dir: String,
    pub steps: Vec<StepProgressDto>,
    pub curated_frames: Vec<CuratedFrameMeta>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaptureStateDto {
    pub preview_running: bool,
    pub recording: bool,
    pub active_camera: Option<i32>,
    pub preview_fps: f64,
    pub current_step_idx: usize,
    pub all_steps_done: bool,
    pub elapsed_s: f64,
    pub recorded_frames: u32,
    pub curated_count: usize,
    pub coverage_score: u32,
    pub center_hits: u32,
    pub sectors: [u32; NUM_RING_SECTORS],
    pub steps: Vec<StepProgressDto>,
    pub telemetry: FrameTelemetry,
    pub last_completed_session_id: Option<String>,
    pub active_session_id: Option<String>,
}

/// Sanitize a capture session ID or filename against path traversal.
pub fn is_safe_token(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && !s.contains("..")
        && !s.contains('/')
        && !s.contains('\\')
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.')
}

pub fn captures_root_dir() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join("Library/Application Support/Silicon-Face/captures")
}

pub fn new_session_id(prefix: &str) -> String {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    format!("{prefix}_{ms}")
}

/// Compute ring sector index `[0..11]` from screen-space `(yaw, pitch)`.
/// Returns `None` if pose is still near center (`hypot < 0.19`).
pub fn pose_ring_sector(yaw: f32, pitch: f32) -> Option<usize> {
    let mag = yaw.hypot(pitch);
    if mag < 0.19 {
        return None;
    }
    // Angle in radians: 0 = right (+yaw), PI/2 = down (+pitch), PI/-PI = left, -PI/2 = up.
    let mut angle = pitch.atan2(yaw);
    if angle < 0.0 {
        angle += std::f32::consts::TAU;
    }
    let sector = ((angle / std::f32::consts::TAU) * NUM_RING_SECTORS as f32).floor() as usize;
    Some(sector.min(NUM_RING_SECTORS - 1))
}

/// Compute overall pose coverage score `0..100` from center + 12 radial sectors + expression count.
pub fn compute_coverage_score(
    center_hits: u32,
    sectors: &[u32; NUM_RING_SECTORS],
    expression_frames: usize,
) -> u32 {
    let center_part = if center_hits >= 3 {
        16.0
    } else {
        (center_hits as f32 / 3.0) * 16.0
    };
    let filled_sectors = sectors.iter().filter(|&&c| c > 0).count() as f32;
    let strong_sectors = sectors.iter().filter(|&&c| c >= 2).count() as f32;
    let ring_part = (filled_sectors / NUM_RING_SECTORS as f32) * 56.0
        + (strong_sectors / NUM_RING_SECTORS as f32) * 12.0;
    let expr_part = ((expression_frames as f32 / 8.0).min(1.0)) * 16.0;
    (center_part + ring_part + expr_part).round().clamp(0.0, 100.0) as u32
}

/// Fast Laplacian variance + mean luma inside a face bounding box (stride-2 subsampled).
pub fn measure_face_sharpness_and_luma(
    rgb: &[u8],
    w: u32,
    h: u32,
    bbox: [f32; 4],
) -> (f32, f32) {
    let w_i = w as i32;
    let h_i = h as i32;
    if w_i < 8 || h_i < 8 || rgb.len() < (w as usize * h as usize * 3) {
        return (0.0, 0.0);
    }

    // Shrink bbox slightly inward (15%) to measure face skin/features instead of background.
    let bw = (bbox[2] - bbox[0]).max(4.0);
    let bh = (bbox[3] - bbox[1]).max(4.0);
    let x0 = (bbox[0] + bw * 0.15).floor() as i32;
    let y0 = (bbox[1] + bh * 0.15).floor() as i32;
    let x1 = (bbox[2] - bw * 0.15).ceil() as i32;
    let y1 = (bbox[3] - bh * 0.15).ceil() as i32;

    let x0 = x0.clamp(2, w_i - 3);
    let y0 = y0.clamp(2, h_i - 3);
    let x1 = x1.clamp(x0 + 2, w_i - 2);
    let y1 = y1.clamp(y0 + 2, h_i - 2);

    let luma_at = |x: i32, y: i32| -> f32 {
        let idx = ((y as usize) * (w as usize) + (x as usize)) * 3;
        0.299 * rgb[idx] as f32 + 0.587 * rgb[idx + 1] as f32 + 0.114 * rgb[idx + 2] as f32
    };

    let mut luma_sum = 0.0_f64;
    let mut lap_sum = 0.0_f64;
    let mut lap_sq_sum = 0.0_f64;
    let mut n = 0_u64;

    let stride = if (x1 - x0) > 160 { 2 } else { 1 };
    let mut y = y0;
    while y < y1 {
        let mut x = x0;
        while x < x1 {
            let c = luma_at(x, y);
            let lap = luma_at(x - 1, y) + luma_at(x + 1, y) + luma_at(x, y - 1) + luma_at(x, y + 1)
                - 4.0 * c;
            luma_sum += c as f64;
            lap_sum += lap as f64;
            lap_sq_sum += (lap as f64) * (lap as f64);
            n += 1;
            x += stride;
        }
        y += stride;
    }

    if n == 0 {
        return (0.0, 0.0);
    }
    let nf = n as f64;
    let mean_luma = (luma_sum / nf) as f32;
    let mean_lap = lap_sum / nf;
    let var_lap = (lap_sq_sum / nf - mean_lap * mean_lap).max(0.0) as f32;
    // Scale to an intuitive ~0..200 sharpness score (square root of variance / 2.0)
    // Wait: standard Laplacian variance on 0..255 luma is ~20..500 for sharp faces, <12 for blurry.
    (var_lap, mean_luma)
}

/// Evaluate real-time face pose, framing, lighting, and sharpness for one frame.
/// `mirror_yaw`: if true, negates raw yaw so turning YOUR head left yields negative yaw
/// matching a mirrored selfie preview.
pub fn evaluate_frame_telemetry(
    rgb: &[u8],
    w: u32,
    h: u32,
    face_opt: Option<&DetectedFace>,
    active_step: Option<CaptureStepId>,
    mirror_yaw: bool,
) -> FrameTelemetry {
    let Some(face) = face_opt else {
        return FrameTelemetry::default();
    };

    let (raw_yaw, pitch) = estimate_pose_proxy(&face.kps);
    let yaw = if mirror_yaw { -raw_yaw } else { raw_yaw };
    let yaw_deg = yaw * 62.0;
    let pitch_deg = pitch * 42.0;

    let ex = face.kps[1][0] - face.kps[0][0];
    let ey = face.kps[1][1] - face.kps[0][1];
    let roll_deg = ey.atan2(ex).to_degrees();

    let wf = (w as f32).max(1.0);
    let hf = (h as f32).max(1.0);
    let bbox_norm = [
        (face.bbox[0] / wf).clamp(0.0, 1.0),
        (face.bbox[1] / hf).clamp(0.0, 1.0),
        (face.bbox[2] / wf).clamp(0.0, 1.0),
        (face.bbox[3] / hf).clamp(0.0, 1.0),
    ];
    let face_scale = (bbox_norm[3] - bbox_norm[1]).max(0.0);
    let cx = 0.5 * (bbox_norm[0] + bbox_norm[2]);
    let cy = 0.5 * (bbox_norm[1] + bbox_norm[3]);
    let centered = (0.20..=0.80).contains(&cx) && (0.14..=0.86).contains(&cy);

    let distance_status = if face_scale < 0.20 {
        "too_far"
    } else if face_scale > 0.78 {
        "too_close"
    } else {
        "good"
    };

    let (sharpness, brightness) = measure_face_sharpness_and_luma(rgb, w, h, face.bbox);
    let lighting_status = if brightness < 48.0 {
        "too_dark"
    } else if brightness > 232.0 {
        "too_bright"
    } else {
        "good"
    };

    // Soft threshold so typical 720p webcams pass smoothly while fast motion blur is rejected.
    let sharp_ok = sharpness >= 10.0;
    let quality_ok =
        distance_status == "good" && centered && sharp_ok && brightness >= 32.0 && brightness <= 242.0;

    let hint = if distance_status == "too_far" {
        "Move closer so your face fills the guide ring".to_string()
    } else if distance_status == "too_close" {
        "Move slightly back from the camera".to_string()
    } else if !centered {
        "Center your face inside the ring".to_string()
    } else if lighting_status == "too_dark" {
        "Face is dim — face a window or turn on a soft light".to_string()
    } else if !sharp_ok {
        "Move a little slower to keep frames sharp".to_string()
    } else if let Some(step) = active_step {
        step_guidance_hint(step, yaw, pitch)
    } else {
        "Framing and lighting look great — ready to record".to_string()
    };

    FrameTelemetry {
        face_detected: true,
        yaw,
        yaw_deg,
        pitch,
        pitch_deg,
        roll_deg,
        bbox_norm,
        face_scale,
        sharpness,
        brightness,
        distance_status: distance_status.into(),
        lighting_status: lighting_status.into(),
        centered,
        sharp_ok,
        quality_ok,
        hint,
    }
}

fn step_guidance_hint(step: CaptureStepId, yaw: f32, pitch: f32) -> String {
    match step {
        CaptureStepId::Center => {
            if yaw.abs() > 0.24 {
                "Face straight ahead toward the lens".into()
            } else if pitch.abs() > 0.25 {
                "Level your chin straight ahead".into()
            } else {
                "Hold steady — capturing front neutral".into()
            }
        }
        CaptureStepId::Left => {
            if yaw > -0.22 {
                "Turn your head slowly to the left ←".into()
            } else {
                "Great — sweep smoothly through left profile".into()
            }
        }
        CaptureStepId::Right => {
            if yaw < 0.22 {
                "Turn your head slowly to the right →".into()
            } else {
                "Great — sweep smoothly through right profile".into()
            }
        }
        CaptureStepId::Up => {
            if pitch > -0.15 {
                "Tilt your chin gently upward ↑".into()
            } else {
                "Hold upward tilt briefly".into()
            }
        }
        CaptureStepId::Down => {
            if pitch < 0.17 {
                "Tilt your chin gently downward ↓".into()
            } else {
                "Hold downward tilt briefly".into()
            }
        }
        CaptureStepId::Orbit => "Roll your head smoothly in a slow circle to fill remaining ring ticks".into(),
        CaptureStepId::Expressions => "Smile, blink, and speak a few words naturally".into(),
    }
}

/// Checks whether the current frame satisfies the active guided step's pose window.
pub fn frame_matches_step(step: CaptureStepId, t: &FrameTelemetry) -> bool {
    if !t.face_detected || !t.quality_ok {
        return false;
    }
    match step {
        CaptureStepId::Center => t.yaw.abs() <= 0.24 && t.pitch.abs() <= 0.26,
        CaptureStepId::Left => t.yaw <= -0.22,
        CaptureStepId::Right => t.yaw >= 0.22,
        CaptureStepId::Up => t.pitch <= -0.15,
        CaptureStepId::Down => t.pitch >= 0.17,
        CaptureStepId::Orbit => t.yaw.hypot(t.pitch) >= 0.18,
        CaptureStepId::Expressions => true,
    }
}

/// Async non-blocking VideoToolbox MP4 writer fed from the capture thread.
pub struct CaptureVideoWriter {
    tx: Option<SyncSender<Vec<u8>>>,
    join: Option<JoinHandle<Result<()>>>,
}

impl CaptureVideoWriter {
    pub fn start(out_path: &Path, width: u32, height: u32, fps: u32) -> Result<Self> {
        let mut child = Command::new("ffmpeg")
            .args([
                "-y",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                &format!("{width}x{height}"),
                "-r",
                &format!("{fps}"),
                "-i",
                "pipe:0",
                "-c:v",
                "h264_videotoolbox",
                "-b:v",
                "8M",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
            ])
            .arg(out_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .context("Failed to spawn ffmpeg VideoToolbox capture recorder")?;

        let mut stdin: ChildStdin = child
            .stdin
            .take()
            .context("ffmpeg capture recorder missing stdin")?;

        // Bounded queue (12 frames ≈ 400ms buffer) so UI preview stays silky even if disk hiccups.
        let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(12);

        let join = std::thread::spawn(move || -> Result<()> {
            struct Guard(Option<Child>);
            impl Drop for Guard {
                fn drop(&mut self) {
                    if let Some(mut c) = self.0.take() {
                        let _ = c.kill();
                        let _ = c.wait();
                    }
                }
            }
            let mut guard = Guard(Some(child));
            for frame in rx {
                if stdin.write_all(&frame).is_err() {
                    break;
                }
            }
            drop(stdin);
            if let Some(mut c) = guard.0.take() {
                let status = c.wait()?;
                if !status.success() {
                    bail!("ffmpeg capture recorder exited with {status}");
                }
            }
            Ok(())
        });

        Ok(Self {
            tx: Some(tx),
            join: Some(join),
        })
    }

    pub fn try_push(&self, rgb: &[u8]) -> bool {
        let Some(tx) = &self.tx else {
            return false;
        };
        match tx.try_send(rgb.to_vec()) {
            Ok(()) => true,
            Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => false,
        }
    }

    pub fn finish(mut self) -> Result<()> {
        drop(self.tx.take());
        if let Some(h) = self.join.take() {
            match h.join() {
                Ok(res) => res,
                Err(_) => bail!("capture video writer thread panicked"),
            }
        } else {
            Ok(())
        }
    }
}

impl Drop for CaptureVideoWriter {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(h) = self.join.take() {
            let _ = h.join();
        }
    }
}

/// Active guided recording accumulator owned by the capture worker.
pub struct ActiveRecording {
    pub session_id: String,
    pub bundle_dir: PathBuf,
    pub frames_dir: PathBuf,
    pub video_path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub started_at: Instant,
    pub last_curate_at: Instant,
    pub current_step_idx: usize,
    pub steps: Vec<StepProgressDto>,
    pub center_hits: u32,
    pub sectors: [u32; NUM_RING_SECTORS],
    pub total_frames: u32,
    pub detected_frames: u32,
    pub sharpness_sum: f64,
    pub brightness_sum: f64,
    pub curated_frames: Vec<CuratedFrameMeta>,
    pub all_steps_done: bool,
    pub writer: Option<CaptureVideoWriter>,
}

impl ActiveRecording {
    pub fn start(width: u32, height: u32) -> Result<Self> {
        let session_id = new_session_id("cap");
        let bundle_dir = captures_root_dir().join(&session_id);
        let frames_dir = bundle_dir.join("frames");
        std::fs::create_dir_all(&frames_dir)?;
        let video_path = bundle_dir.join("raw_capture.mp4");

        let writer = CaptureVideoWriter::start(&video_path, width, height, 30).ok();

        let steps = CaptureStepId::ALL
            .iter()
            .map(|&id| StepProgressDto {
                id,
                index: id.index(),
                title: id.title().to_string(),
                instruction: id.instruction().to_string(),
                captured: 0,
                target: id.target_frames(),
                completed: false,
                skipped: false,
            })
            .collect();

        Ok(Self {
            session_id,
            bundle_dir,
            frames_dir,
            video_path,
            width,
            height,
            started_at: Instant::now(),
            last_curate_at: Instant::now() - std::time::Duration::from_secs(1),
            current_step_idx: 0,
            steps,
            center_hits: 0,
            sectors: [0; NUM_RING_SECTORS],
            total_frames: 0,
            detected_frames: 0,
            sharpness_sum: 0.0,
            brightness_sum: 0.0,
            curated_frames: Vec::new(),
            all_steps_done: false,
            writer,
        })
    }

    pub fn active_step(&self) -> Option<CaptureStepId> {
        if self.all_steps_done {
            None
        } else {
            CaptureStepId::from_index(self.current_step_idx)
        }
    }

    pub fn skip_current_step(&mut self) {
        if let Some(st) = self.steps.get_mut(self.current_step_idx) {
            st.skipped = true;
            st.completed = true;
        }
        self.advance_step();
    }

    pub fn retake_step(&mut self, step_idx: usize) {
        if let Some(step_id) = CaptureStepId::from_index(step_idx) {
            // Remove previously curated frames for this step from memory & disk
            self.curated_frames.retain(|f| {
                if f.step_id == step_id {
                    let _ = std::fs::remove_file(self.frames_dir.join(&f.filename));
                    false
                } else {
                    true
                }
            });
            if let Some(st) = self.steps.get_mut(step_idx) {
                st.captured = 0;
                st.completed = false;
                st.skipped = false;
            }
            self.current_step_idx = step_idx;
            self.all_steps_done = false;
        }
    }

    fn advance_step(&mut self) {
        if let Some(next_idx) = self.steps.iter().position(|s| !s.completed) {
            self.current_step_idx = next_idx;
        } else {
            self.all_steps_done = true;
        }
    }

    /// Ingest one live frame during recording. Returns `true` if a curated keyframe was saved.
    pub fn ingest_frame(&mut self, rgb: &[u8], w: u32, h: u32, t: &FrameTelemetry) -> bool {
        if let Some(writer) = &self.writer {
            if w == self.width && h == self.height {
                let _ = writer.try_push(rgb);
            }
        }
        self.total_frames += 1;
        if t.face_detected {
            self.detected_frames += 1;
            self.sharpness_sum += t.sharpness as f64;
            self.brightness_sum += t.brightness as f64;
        }
        if t.quality_ok {
            if let Some(sec) = pose_ring_sector(t.yaw, t.pitch) {
                self.sectors[sec] = self.sectors[sec].saturating_add(1);
            } else if t.yaw.abs() < 0.22 && t.pitch.abs() < 0.22 {
                self.center_hits = self.center_hits.saturating_add(1);
            }
        }

        let Some(step) = self.active_step() else {
            return false;
        };

        // Space curated snapshots by >= 140ms (or 240ms for Expressions so we span ~3.5-4s).
        let min_gap_ms: u128 = match step {
            CaptureStepId::Expressions => 240,
            CaptureStepId::Orbit => 160,
            _ => 140,
        };
        if self.last_curate_at.elapsed().as_millis() < min_gap_ms {
            return false;
        }
        if !frame_matches_step(step, t) {
            return false;
        }

        // Encourage pose diversity within Orbit/Left/Right if we already have near-identical poses.
        if matches!(step, CaptureStepId::Orbit) {
            let duplicate = self.curated_frames.iter().any(|f| {
                f.step_id == step
                    && (f.yaw - t.yaw).hypot(f.pitch - t.pitch) < 0.08
            });
            if duplicate && self.steps[step.index()].captured < 8 {
                return false;
            }
        }

        let step_idx = step.index();
        let next_num = self.steps[step_idx].captured + 1;
        let filename = format!("s{}_{}_{:02}.jpg", step_idx + 1, step.slug(), next_num);
        let out_path = self.frames_dir.join(&filename);
        if encode_jpeg_to_file(rgb, w, h, 94, &out_path).is_err() {
            return false;
        }

        self.last_curate_at = Instant::now();
        self.curated_frames.push(CuratedFrameMeta {
            filename,
            step_id: step,
            yaw: t.yaw,
            pitch: t.pitch,
            roll_deg: t.roll_deg,
            sharpness: t.sharpness,
            brightness: t.brightness,
            bbox_norm: t.bbox_norm,
            timestamp_s: self.started_at.elapsed().as_secs_f64(),
        });

        let st = &mut self.steps[step_idx];
        st.captured += 1;

        // Orbit can complete early once >= 8/12 radial sectors are filled & at least 8 frames saved.
        let filled_sectors = self.sectors.iter().filter(|&&c| c > 0).count();
        let orbit_early_done = step == CaptureStepId::Orbit && filled_sectors >= 8 && st.captured >= 8;
        if st.captured >= st.target || orbit_early_done {
            st.completed = true;
            self.advance_step();
        }
        true
    }

    pub fn coverage_score(&self) -> u32 {
        let expr = self.steps[CaptureStepId::Expressions.index()].captured;
        compute_coverage_score(self.center_hits, &self.sectors, expr)
    }

    pub fn finalize(mut self) -> Result<CaptureSessionManifest> {
        let mut has_video = false;
        if let Some(writer) = self.writer.take() {
            if writer.finish().is_ok() && self.video_path.exists() {
                let sz = std::fs::metadata(&self.video_path).map(|m| m.len()).unwrap_or(0);
                has_video = sz > 1024;
            }
        }
        let duration_s = self.started_at.elapsed().as_secs_f64().max(0.1);
        let fps = (self.total_frames as f64 / duration_s).clamp(1.0, 120.0);
        let avg_sharpness = if self.detected_frames > 0 {
            (self.sharpness_sum / self.detected_frames as f64) as f32
        } else {
            0.0
        };
        let avg_brightness = if self.detected_frames > 0 {
            (self.brightness_sum / self.detected_frames as f64) as f32
        } else {
            0.0
        };
        let face_detection_rate = if self.total_frames > 0 {
            self.detected_frames as f32 / self.total_frames as f32
        } else {
            0.0
        };

        let created_at_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        let manifest = CaptureSessionManifest {
            session_id: self.session_id.clone(),
            label: format!("Webcam Capture ({} frames)", self.curated_frames.len()),
            created_at_unix,
            source_kind: "webcam".into(),
            width: self.width,
            height: self.height,
            fps,
            duration_s,
            total_frames: self.total_frames,
            coverage_score: self.coverage_score(),
            center_hits: self.center_hits,
            sectors: self.sectors,
            avg_sharpness,
            avg_brightness,
            face_detection_rate,
            has_video,
            bundle_dir: self.bundle_dir.to_string_lossy().into_owned(),
            steps: self.steps,
            curated_frames: self.curated_frames,
        };

        save_manifest(&self.bundle_dir, &manifest)?;
        Ok(manifest)
    }
}

pub fn save_manifest(bundle_dir: &Path, manifest: &CaptureSessionManifest) -> Result<()> {
    let p = bundle_dir.join("manifest.json");
    let json = serde_json::to_vec_pretty(manifest)?;
    std::fs::write(&p, json)?;
    Ok(())
}

pub fn load_manifest(session_id: &str) -> Result<CaptureSessionManifest> {
    if !is_safe_token(session_id) {
        bail!("Invalid capture session ID");
    }
    let p = captures_root_dir().join(session_id).join("manifest.json");
    let bytes = std::fs::read(&p)
        .with_context(|| format!("Capture session not found: {session_id}"))?;
    let m: CaptureSessionManifest = serde_json::from_slice(&bytes)?;
    Ok(m)
}

pub fn list_sessions() -> Vec<CaptureSessionManifest> {
    let root = captures_root_dir();
    let Ok(rd) = std::fs::read_dir(&root) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in rd.flatten() {
        let mp = entry.path().join("manifest.json");
        if let Ok(bytes) = std::fs::read(&mp) {
            if let Ok(m) = serde_json::from_slice::<CaptureSessionManifest>(&bytes) {
                out.push(m);
            }
        }
    }
    out.sort_by(|a, b| b.created_at_unix.cmp(&a.created_at_unix));
    out
}

pub fn delete_session(session_id: &str) -> Result<()> {
    if !is_safe_token(session_id) {
        bail!("Invalid capture session ID");
    }
    let dir = captures_root_dir().join(session_id);
    if dir.exists() {
        std::fs::remove_dir_all(&dir)?;
    }
    Ok(())
}

fn encode_jpeg_to_file(rgb: &[u8], w: u32, h: u32, quality: u8, path: &Path) -> Result<()> {
    let mut buf = Vec::with_capacity((w as usize * h as usize) / 4);
    let mut enc = JpegEncoder::new_with_quality(&mut buf, quality);
    enc.encode(rgb, w, h, ColorType::Rgb8.into())?;
    std::fs::write(path, buf)?;
    Ok(())
}

/// Probe a video's upright display dimensions, fps, and duration using `ffprobe`.
fn probe_video_upright(path: &Path) -> Result<(u32, u32, f64, f64)> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,duration:stream_tags=rotate:stream_side_data=rotation",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .context("Failed to run ffprobe")?;
    if !out.status.success() {
        bail!("ffprobe failed on {}", path.display());
    }
    let val: serde_json::Value = serde_json::from_slice(&out.stdout)?;
    let st = val["streams"]
        .get(0)
        .context("Video has no video stream")?;
    let mut w = st["width"].as_u64().context("Missing width")? as u32;
    let mut h = st["height"].as_u64().context("Missing height")? as u32;

    // Check rotation tag / displaymatrix side_data because ffmpeg auto-rotates on decode.
    let mut rot = st["tags"]["rotate"]
        .as_str()
        .and_then(|s| s.parse::<i32>().ok())
        .unwrap_or(0);
    if rot == 0 {
        if let Some(arr) = st["side_data_list"].as_array() {
            for sd in arr {
                if let Some(r) = sd["rotation"].as_i64() {
                    rot = r as i32;
                }
            }
        }
    }
    if rot.abs() == 90 || rot.abs() == 270 {
        std::mem::swap(&mut w, &mut h);
    }

    let fps_str = st["r_frame_rate"].as_str().unwrap_or("30/1");
    let fps = if let Some((a, b)) = fps_str.split_once('/') {
        let num = a.parse::<f64>().unwrap_or(30.0);
        let den = b.parse::<f64>().unwrap_or(1.0).max(1.0);
        num / den
    } else {
        fps_str.parse::<f64>().unwrap_or(30.0)
    };
    let duration_s = st["duration"]
        .as_str()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(0.0);
    Ok((w, h, fps.clamp(1.0, 120.0), duration_s))
}

/// Import & analyze an existing video file (`.mp4`/`.mov`) into a complete Capture Session Bundle.
/// Runs SCRFD + quality + 12-sector pose coverage analysis and curates the sharpest angle-diverse frames.
pub fn import_and_analyze_video(
    pipe: &mut FaceSwapPipeline,
    src_video_path: &Path,
    display_label: &str,
) -> Result<CaptureSessionManifest> {
    let (w, h, fps, probed_dur) = probe_video_upright(src_video_path)?;
    let session_id = new_session_id("imp");
    let bundle_dir = captures_root_dir().join(&session_id);
    let frames_dir = bundle_dir.join("frames");
    std::fs::create_dir_all(&frames_dir)?;

    // Copy original video into the bundle as raw_capture.mp4 (fast local copy, zero re-encode loss).
    let video_path = bundle_dir.join("raw_capture.mp4");
    std::fs::copy(src_video_path, &video_path)?;

    // Sample up to ~12 fps (or native fps if lower) for fast, thorough pose extraction.
    let sample_fps = fps.min(10.0);
    let mut child = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(src_video_path)
        .args([
            "-vf",
            &format!("fps={sample_fps:.2}"),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .context("Failed to spawn ffmpeg reader for video import")?;

    let mut stdout = child.stdout.take().context("ffmpeg stdout missing")?;
    let frame_bytes = (w as usize)
        .checked_mul(h as usize)
        .and_then(|n| n.checked_mul(3))
        .context("Video frame dimensions overflow")?;
    let mut buf = vec![0_u8; frame_bytes];

    struct AnalyzedCandidate {
        step_id: CaptureStepId,
        sector: Option<usize>,
        telemetry: FrameTelemetry,
        timestamp_s: f64,
        rgb: Vec<u8>,
    }

    let mut total_sampled = 0_u32;
    let mut detected = 0_u32;
    let mut sharp_sum = 0.0_f64;
    let mut bright_sum = 0.0_f64;
    let mut center_hits = 0_u32;
    let mut sectors = [0_u32; NUM_RING_SECTORS];
    let mut candidates: Vec<AnalyzedCandidate> = Vec::new();

    // Limit to 240 sampled frames (~24s at 10fps) so import completes in ~1.5-2s.
    while total_sampled < 240 {
        if stdout.read_exact(&mut buf).is_err() {
            break;
        }
        let ts = total_sampled as f64 / sample_fps;
        total_sampled += 1;

        let face = pipe.models.detect_primary_face(&buf, w, h)?;
        let t = evaluate_frame_telemetry(&buf, w, h, face.as_ref(), None, false);
        if t.face_detected {
            detected += 1;
            sharp_sum += t.sharpness as f64;
            bright_sum += t.brightness as f64;

            let sec = pose_ring_sector(t.yaw, t.pitch);
            if let Some(s) = sec {
                sectors[s] = sectors[s].saturating_add(1);
            } else if t.yaw.abs() < 0.22 && t.pitch.abs() < 0.22 {
                center_hits = center_hits.saturating_add(1);
            }

            let step_id = classify_pose_step(&t);
            if t.sharp_ok {
                candidates.push(AnalyzedCandidate {
                    step_id,
                    sector: sec,
                    telemetry: t,
                    timestamp_s: ts,
                    rgb: buf.clone(),
                });
            }
        }
    }
    let _ = child.kill();
    let _ = child.wait();

    if total_sampled == 0 {
        bail!("Could not decode any frames from the imported video");
    }

    // Select up to 32 sharpest, pose-diverse frames (preferring best per sector + top center/expression frames).
    candidates.sort_by(|a, b| {
        b.telemetry
            .sharpness
            .partial_cmp(&a.telemetry.sharpness)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut chosen_indices: Vec<usize> = Vec::new();
    let mut sector_taken = [0_usize; NUM_RING_SECTORS];
    let mut center_taken = 0_usize;

    // Pass 1: top 2 sharpest frames per radial sector + top 6 center frames.
    for (idx, c) in candidates.iter().enumerate() {
        if chosen_indices.len() >= 32 {
            break;
        }
        match c.sector {
            Some(sec) if sector_taken[sec] < 2 => {
                sector_taken[sec] += 1;
                chosen_indices.push(idx);
            }
            None if center_taken < 6 => {
                center_taken += 1;
                chosen_indices.push(idx);
            }
            _ => {}
        }
    }
    // Pass 2: fill up to 24 frames evenly spaced in time for expressions/diversity.
    for (idx, c) in candidates.iter().enumerate() {
        if chosen_indices.len() >= 24 {
            break;
        }
        if chosen_indices.contains(&idx) {
            continue;
        }
        let too_close_t = chosen_indices
            .iter()
            .any(|&j| (candidates[j].timestamp_s - c.timestamp_s).abs() < 0.25);
        if !too_close_t {
            chosen_indices.push(idx);
        }
    }

    // Sort chosen chronologically for clean gallery viewing
    chosen_indices.sort_by(|&a, &b| {
        candidates[a]
            .timestamp_s
            .partial_cmp(&candidates[b].timestamp_s)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut steps: Vec<StepProgressDto> = CaptureStepId::ALL
        .iter()
        .map(|&id| StepProgressDto {
            id,
            index: id.index(),
            title: id.title().to_string(),
            instruction: id.instruction().to_string(),
            captured: 0,
            target: id.target_frames(),
            completed: false,
            skipped: false,
        })
        .collect();

    let mut curated_frames = Vec::with_capacity(chosen_indices.len());
    for (i, &c_idx) in chosen_indices.iter().enumerate() {
        let c = &candidates[c_idx];
        let filename = format!("imp_{:02}_{}.jpg", i + 1, c.step_id.slug());
        encode_jpeg_to_file(&c.rgb, w, h, 94, &frames_dir.join(&filename))?;
        steps[c.step_id.index()].captured += 1;
        curated_frames.push(CuratedFrameMeta {
            filename,
            step_id: c.step_id,
            yaw: c.telemetry.yaw,
            pitch: c.telemetry.pitch,
            roll_deg: c.telemetry.roll_deg,
            sharpness: c.telemetry.sharpness,
            brightness: c.telemetry.brightness,
            bbox_norm: c.telemetry.bbox_norm,
            timestamp_s: c.timestamp_s,
        });
    }
    for st in &mut steps {
        st.completed = st.captured >= 2;
    }

    let duration_s = if probed_dur > 0.05 {
        probed_dur
    } else {
        total_sampled as f64 / sample_fps
    };
    let created_at_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let expr_count = curated_frames.len().min(8);

    let manifest = CaptureSessionManifest {
        session_id,
        label: format!("{display_label} ({} frames)", curated_frames.len()),
        created_at_unix,
        source_kind: "imported_video".into(),
        width: w,
        height: h,
        fps,
        duration_s,
        total_frames: total_sampled,
        coverage_score: compute_coverage_score(center_hits, &sectors, expr_count),
        center_hits,
        sectors,
        avg_sharpness: if detected > 0 {
            (sharp_sum / detected as f64) as f32
        } else {
            0.0
        },
        avg_brightness: if detected > 0 {
            (bright_sum / detected as f64) as f32
        } else {
            0.0
        },
        face_detection_rate: detected as f32 / total_sampled.max(1) as f32,
        has_video: true,
        bundle_dir: bundle_dir.to_string_lossy().into_owned(),
        steps,
        curated_frames,
    };

    save_manifest(&bundle_dir, &manifest)?;
    Ok(manifest)
}

fn classify_pose_step(t: &FrameTelemetry) -> CaptureStepId {
    if t.yaw.abs() <= 0.22 && t.pitch.abs() <= 0.22 {
        CaptureStepId::Center
    } else if t.yaw <= -0.26 && t.pitch.abs() <= 0.28 {
        CaptureStepId::Left
    } else if t.yaw >= 0.26 && t.pitch.abs() <= 0.28 {
        CaptureStepId::Right
    } else if t.pitch <= -0.18 && t.yaw.abs() <= 0.30 {
        CaptureStepId::Up
    } else if t.pitch >= 0.20 && t.yaw.abs() <= 0.30 {
        CaptureStepId::Down
    } else {
        CaptureStepId::Orbit
    }
}

/// Helper to create a small square thumbnail JPEG from a saved curated frame path.
#[allow(dead_code)]
pub fn read_frame_thumb(session_id: &str, filename: &str, size: u32) -> Result<Vec<u8>> {
    if !is_safe_token(session_id) || !is_safe_token(filename) {
        bail!("Invalid path token");
    }
    let p = captures_root_dir()
        .join(session_id)
        .join("frames")
        .join(filename);
    let img: ImageBuffer<Rgb<u8>, Vec<u8>> = image::open(&p)?.to_rgb8();
    let thumb = image::DynamicImage::ImageRgb8(img)
        .resize_to_fill(size, size, image::imageops::FilterType::Triangle)
        .to_rgb8();
    let mut out = Vec::new();
    let mut enc = JpegEncoder::new_with_quality(&mut out, 86);
    enc.encode(thumb.as_raw(), thumb.width(), thumb.height(), ColorType::Rgb8.into())?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sharpness_distinguishes_flat_vs_textured_face() {
        let w = 64_u32;
        let h = 64_u32;
        let flat = vec![128_u8; (w * h * 3) as usize];
        let (s_flat, l_flat) = measure_face_sharpness_and_luma(&flat, w, h, [8.0, 8.0, 56.0, 56.0]);
        assert!(s_flat < 0.01);
        assert!((l_flat - 128.0).abs() < 1.0);

        let mut checker = vec![0_u8; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let v = if ((x + y) & 1) == 0 { 200 } else { 60 };
                let idx = ((y * w + x) * 3) as usize;
                checker[idx] = v;
                checker[idx + 1] = v;
                checker[idx + 2] = v;
            }
        }
        let (s_sharp, l_sharp) =
            measure_face_sharpness_and_luma(&checker, w, h, [8.0, 8.0, 56.0, 56.0]);
        assert!(s_sharp > 100.0, "expected high sharpness, got {s_sharp}");
        assert!((l_sharp - 130.0).abs() < 15.0);
    }

    #[test]
    fn ring_sector_and_coverage_work() {
        assert_eq!(pose_ring_sector(0.0, 0.0), None);
        assert_eq!(pose_ring_sector(0.5, 0.0), Some(0)); // right
        assert_eq!(pose_ring_sector(0.0, 0.5), Some(3)); // down
        assert_eq!(pose_ring_sector(-0.5, 0.0), Some(6)); // left
        assert_eq!(pose_ring_sector(0.0, -0.5), Some(9)); // up

        let full_sectors = [3_u32; NUM_RING_SECTORS];
        assert_eq!(compute_coverage_score(5, &full_sectors, 10), 100);
        let empty = [0_u32; NUM_RING_SECTORS];
        assert_eq!(compute_coverage_score(0, &empty, 0), 0);
    }

    #[test]
    fn safe_token_blocks_traversal() {
        assert!(is_safe_token("cap_1796406107796"));
        assert!(is_safe_token("s1_center_01.jpg"));
        assert!(!is_safe_token("../etc/passwd"));
        assert!(!is_safe_token("foo/bar"));
        assert!(!is_safe_token(""));
    }
}
