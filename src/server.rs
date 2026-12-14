//! Embedded local HTTP + MJPEG Live Studio Server (`silicon-face serve`).
//! Serves the Astryx React+StyleX UI (`ui/dist/`) and exposes real-time Metal+CoreML
//! face-swap APIs, PoseBank management, streaming VideoToolbox video swap, and
//! live AVFoundation MJPEG webcam streaming.

use crate::capture::{
    self, ActiveRecording, CaptureStateDto, CaptureStepId, FrameTelemetry, StepProgressDto,
};
use crate::config::PipelineConfig;
use crate::head_swap::{
    self, HeadSwapSmoother, estimate_similarity_5pt, scale_target_kps,
};
use crate::live_portrait::{
    LivePortraitEngine, LpDeviceInfo, ReenactFraming, ReenactSettings, ReenactTimings,
    SourceViewInput, compute_lp_crop_matrices, discover_liveportrait_models_root,
};
use crate::metal::{MacCamera, MacVirtualCamera, is_virtual_camera_available, list_cameras};
use crate::ort_engine::{
    BiSeNetHeadMap, DfmModelInfo, EnhancerModelInfo, SwapperModelInfo, discover_dfm_models,
    discover_enhancer_models, discover_swapper_models,
};
use crate::pipeline::{FaceSwapPipeline, LivePoseTelemetry, StageTimings};
use crate::pose_bank::{CranioShape, PoseBank, PoseEntry, estimate_pose_proxy};
use anyhow::{Context, Result};
use image::codecs::jpeg::JpegEncoder;
use image::{ColorType, ImageBuffer, Rgb};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

#[derive(Clone)]
pub(crate) struct StoredSourceView {
    pub(crate) name: String,
    pub(crate) entry: PoseEntry,
    pub(crate) shape: Option<CranioShape>,
    pub(crate) thumb_jpeg: Vec<u8>,
    pub(crate) full_jpeg: Vec<u8>,
}

struct KycSession {
    dir: PathBuf,
    color_sequence: Vec<[u8; 3]>,
    neutral_paths: Vec<String>,
    pose_paths: HashMap<String, String>,
    pose_jpegs: HashMap<String, Vec<u8>>,
    flash_paths: Vec<String>,
    timestamps_ms: Vec<f64>,
    flash_timestamps_ms: Vec<f64>,
    started_at: Instant,
    preview_jpeg: Option<Vec<u8>>,
}

struct KycWorker {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl KycWorker {
    fn spawn() -> Result<Self> {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let worker_py = root.join("verify_suite").join("kyc_worker.py");
        anyhow::ensure!(
            worker_py.exists(),
            "Anti-Deepfake worker script missing at {}",
            worker_py.display()
        );
        let mut py_candidates: Vec<PathBuf> = Vec::new();
        if let Ok(env_py) = std::env::var("SILICON_FACE_PYTHON") {
            if !env_py.trim().is_empty() {
                py_candidates.push(PathBuf::from(env_py));
            }
        }
        py_candidates.push(root.join("venv/bin/python"));
        py_candidates.push(root.join("../repo/venv/bin/python"));
        py_candidates.push(root.join("../deep-live-cam/repo/venv/bin/python"));
        py_candidates.push(PathBuf::from("python3"));
        let py_bin = py_candidates
            .iter()
            .find(|p| p.exists())
            .cloned()
            .unwrap_or_else(|| PathBuf::from("python3"));

        let mut child = Command::new(&py_bin)
            .arg(&worker_py)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .with_context(|| format!("Failed to launch Anti-Deepfake worker with {}", py_bin.display()))?;

        let stdin = child.stdin.take().context("Missing Anti-Deepfake worker stdin")?;
        let stdout_raw = child.stdout.take().context("Missing Anti-Deepfake worker stdout")?;
        let mut stdout = BufReader::new(stdout_raw);
        let mut ready_line = String::new();
        stdout
            .read_line(&mut ready_line)
            .context("Anti-Deepfake worker closed before signaling ready")?;
        if !ready_line.contains("\"ready\"") {
            let _ = child.kill();
            anyhow::bail!("Unexpected Anti-Deepfake worker startup response: {}", ready_line.trim());
        }
        Ok(Self {
            child,
            stdin,
            stdout,
        })
    }

    fn evaluate(&mut self, req_json: &serde_json::Value) -> Result<serde_json::Value> {
        let line = serde_json::to_string(req_json)?;
        writeln!(self.stdin, "{line}")?;
        self.stdin.flush()?;
        let mut resp_line = String::new();
        let n = self.stdout.read_line(&mut resp_line)?;
        if n == 0 {
            anyhow::bail!("Anti-Deepfake worker exited unexpectedly");
        }
        let val: serde_json::Value = serde_json::from_str(resp_line.trim())
            .context("Failed to parse Anti-Deepfake worker JSON output")?;
        Ok(val)
    }
}

impl Drop for KycWorker {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "{{\"cmd\":\"quit\"}}");
        let _ = self.stdin.flush();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Deserialize)]
struct KycEvalReq {
    session_id: String,
    mode: Option<String>,
    client_signals: Option<serde_json::Value>,
}

#[derive(Serialize, Clone)]
pub(crate) struct SourceViewDto {
    pub(crate) idx: usize,
    pub(crate) name: String,
    pub(crate) yaw: f32,
    pub(crate) pitch: f32,
}

#[derive(Clone)]
pub(crate) struct BootProgress {
    pub(crate) state: String,
    pub(crate) stage: String,
    pub(crate) progress: u8,
    pub(crate) error: Option<String>,
}

impl BootProgress {
    fn ready() -> Self {
        Self {
            state: "ready".into(),
            stage: "Engine ready".into(),
            progress: 100,
            error: None,
        }
    }

    fn loading(stage: &str, progress: u8) -> Self {
        Self {
            state: "loading".into(),
            stage: stage.into(),
            progress,
            error: None,
        }
    }
}

#[derive(Serialize, Clone)]
pub(crate) struct StatusDto {
    pub(crate) boot_state: String,
    pub(crate) boot_stage: String,
    pub(crate) boot_progress: u8,
    pub(crate) boot_error: Option<String>,
    pub(crate) device: String,
    pub(crate) model: String,
    pub(crate) has_bisenet: bool,
    pub(crate) cameras: Vec<String>,
    pub(crate) active_camera: Option<i32>,
    pub(crate) live_running: bool,
    pub(crate) fps: f64,
    pub(crate) virtual_cam_available: bool,
    pub(crate) virtual_cam_active: bool,
    pub(crate) last_timings: Option<StageTimings>,
    pub(crate) source_views: Vec<SourceViewDto>,
    pub(crate) swapper_models: Vec<SwapperModelInfo>,
    pub(crate) enhancer_models: Vec<EnhancerModelInfo>,
    pub(crate) dfm_models: Vec<DfmModelInfo>,
    pub(crate) active_dfm_id: Option<String>,
    pub(crate) config: PipelineConfig,
}

#[derive(Deserialize)]
struct DfmSelectReq {
    id: Option<String>,
}

#[derive(Deserialize)]
struct ModelSelectReq {
    id: String,
}

#[derive(Deserialize, Default, Clone)]
pub(crate) struct ConfigPatch {
    pub(crate) id_weight: Option<f32>,
    pub(crate) color_strength: Option<f32>,
    pub(crate) skin_tone_preserve: Option<f32>,
    pub(crate) face_shape_strength: Option<f32>,
    pub(crate) sharpen_strength: Option<f32>,
    pub(crate) pore_transfer: Option<f32>,
    pub(crate) enhancer_blend: Option<f32>,
    pub(crate) mask_low: Option<f32>,
    pub(crate) mask_high: Option<f32>,
    pub(crate) mask_blur_sigma: Option<f32>,
    pub(crate) use_laplacian: Option<bool>,
    pub(crate) use_semantic_mask: Option<bool>,
    pub(crate) protect_mouth: Option<bool>,
    pub(crate) protect_glasses: Option<bool>,
    pub(crate) use_one_euro: Option<bool>,
    pub(crate) split_screen: Option<bool>,
}

#[derive(Deserialize)]
struct LiveStartReq {
    camera_idx: Option<i32>,
    width: Option<u32>,
    height: Option<u32>,
    virtual_cam: Option<bool>,
}

#[derive(Deserialize)]
struct VirtualCamReq {
    enabled: bool,
}

struct LiveFrameBus {
    latest: Mutex<(u64, Vec<u8>)>,
    cv: Condvar,
    /// Monotonic viewer generation counter.
    stream_gen: AtomicU64,
    /// Count of active HTTP MJPEG stream viewers (0 in native GPUI desktop mode -> zero JPEG encode!).
    active_viewers: AtomicUsize,
}

impl LiveFrameBus {
    fn new() -> Self {
        Self {
            latest: Mutex::new((0, Vec::new())),
            cv: Condvar::new(),
            stream_gen: AtomicU64::new(0),
            active_viewers: AtomicUsize::new(0),
        }
    }
    fn has_viewers(&self) -> bool {
        self.active_viewers.load(Ordering::Relaxed) > 0
    }
    fn claim_viewer(&self) -> u64 {
        let g = self.stream_gen.fetch_add(1, Ordering::AcqRel) + 1;
        self.active_viewers.fetch_add(1, Ordering::Relaxed);
        self.cv.notify_all();
        g
    }
    fn close_viewers(&self) {
        self.stream_gen.fetch_add(1, Ordering::AcqRel);
        self.cv.notify_all();
    }
    fn viewer_gen(&self) -> u64 {
        self.stream_gen.load(Ordering::Acquire)
    }
    fn publish(&self, jpeg: Vec<u8>) {
        let mut g = self.latest.lock().unwrap();
        g.0 += 1;
        g.1 = jpeg;
        self.cv.notify_all();
    }
    fn wait_next(&self, last_seq: u64, timeout: Duration) -> Option<(u64, Vec<u8>)> {
        let g = self.latest.lock().unwrap();
        let (g, _) = self
            .cv
            .wait_timeout_while(g, timeout, |st| st.0 == last_seq)
            .unwrap();
        if g.0 != last_seq && !g.1.is_empty() {
            Some((g.0, g.1.clone()))
        } else {
            None
        }
    }
    fn wait_next_for_gen(&self, last_seq: u64, expected_gen: u64, timeout: Duration) -> Option<(u64, Vec<u8>)> {
        let g = self.latest.lock().unwrap();
        let (g, _) = self
            .cv
            .wait_timeout_while(g, timeout, |st| {
                st.0 == last_seq && self.stream_gen.load(Ordering::Acquire) == expected_gen
            })
            .unwrap();
        if self.stream_gen.load(Ordering::Acquire) != expected_gen {
            return None;
        }
        if g.0 != last_seq && !g.1.is_empty() {
            Some((g.0, g.1.clone()))
        } else {
            None
        }
    }
    fn current_seq(&self) -> u64 {
        self.latest.lock().unwrap().0
    }
    fn latest_snapshot(&self) -> Option<Vec<u8>> {
        let g = self.latest.lock().unwrap();
        if g.1.is_empty() {
            None
        } else {
            Some(g.1.clone())
        }
    }
}

struct MjpegReader {
    bus: Arc<LiveFrameBus>,
    stop: Arc<AtomicBool>,
    my_gen: u64,
    last_seq: u64,
    pending: Vec<u8>,
    pos: usize,
}

impl Read for MjpegReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        while self.pos >= self.pending.len() {
            if self.stop.load(Ordering::Relaxed) || self.bus.viewer_gen() != self.my_gen {
                return Ok(0);
            }
            if let Some((seq, jpeg)) =
                self.bus
                    .wait_next_for_gen(self.last_seq, self.my_gen, Duration::from_millis(250))
            {
                self.last_seq = seq;
                let header = format!(
                    "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n",
                    jpeg.len()
                );
                self.pending.clear();
                self.pending.extend_from_slice(header.as_bytes());
                self.pending.extend_from_slice(&jpeg);
                self.pending.extend_from_slice(b"\r\n");
                self.pos = 0;
            }
        }
        let n = (self.pending.len() - self.pos).min(buf.len());
        buf[..n].copy_from_slice(&self.pending[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

impl Drop for MjpegReader {
    fn drop(&mut self) {
        self.bus.active_viewers.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Zero-copy latest live/capture frame for direct native Rust GPUI Metal rendering.
/// Converts RGB24 -> BGRA8888 via Accelerate `vImage` SIMD (~0.08 ms), bypassing JPEG encode/decode.
pub(crate) struct DirectFrameSlot {
    pub(crate) seq: u64,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) render_image: Option<Arc<gpui_kit::RenderImage>>,
    pub(crate) latest_rgb: Vec<u8>,
}

impl DirectFrameSlot {
    fn new() -> Self {
        Self {
            seq: 0,
            width: 0,
            height: 0,
            render_image: None,
            latest_rgb: Vec::new(),
        }
    }

    pub(crate) fn publish_rgb(&mut self, rgb: &[u8], w: u32, h: u32, mirror_x: bool) {
        let px = (w as usize).saturating_mul(h as usize);
        if px == 0 || rgb.len() < px * 3 {
            return;
        }
        let mut bgra = vec![0_u8; px * 4];
        crate::metal::rgb_to_bgra(rgb, &mut bgra, w, h);
        if mirror_x {
            let row_bytes = (w as usize) * 4;
            for y in 0..(h as usize) {
                let row = &mut bgra[y * row_bytes..(y + 1) * row_bytes];
                let mut l = 0_usize;
                let mut r = (w as usize).saturating_sub(1);
                while l < r {
                    let lo = l * 4;
                    let ro = r * 4;
                    for c in 0..4 {
                        row.swap(lo + c, ro + c);
                    }
                    l += 1;
                    r -= 1;
                }
            }
        }
        if let Some(rgba_buf) = image::RgbaImage::from_raw(w, h, bgra) {
            let frame = image::Frame::new(rgba_buf);
            let ri = Arc::new(gpui_kit::RenderImage::new(smallvec::smallvec![frame]));
            self.render_image = Some(ri);
            self.width = w;
            self.height = h;
            self.latest_rgb.clear();
            self.latest_rgb.extend_from_slice(&rgb[..px * 3]);
            self.seq = self.seq.wrapping_add(1);
        }
    }

    pub(crate) fn clear(&mut self) {
        self.render_image = None;
        self.width = 0;
        self.height = 0;
        self.seq = self.seq.wrapping_add(1);
    }
}

#[derive(Clone)]
pub(crate) struct SampleAsset {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) kind: &'static str, // "source" | "target" | "video"
    pub(crate) path: PathBuf,
}

pub(crate) struct CaptureRuntime {
    pub(crate) preview_running: Arc<AtomicBool>,
    preview_stop: Mutex<Option<Arc<AtomicBool>>>,
    active_camera: Mutex<Option<i32>>,
    preview_fps: Mutex<f64>,
    bus: Arc<LiveFrameBus>,
    telemetry: Mutex<FrameTelemetry>,
    recording: Mutex<Option<ActiveRecording>>,
    last_completed_session_id: Mutex<Option<String>>,
    frame_dims: Mutex<(u32, u32)>,
}

impl CaptureRuntime {
    fn new() -> Self {
        Self {
            preview_running: Arc::new(AtomicBool::new(false)),
            preview_stop: Mutex::new(None),
            active_camera: Mutex::new(None),
            preview_fps: Mutex::new(0.0),
            bus: Arc::new(LiveFrameBus::new()),
            telemetry: Mutex::new(FrameTelemetry::default()),
            recording: Mutex::new(None),
            last_completed_session_id: Mutex::new(None),
            frame_dims: Mutex::new((1280, 720)),
        }
    }

    pub(crate) fn snapshot_state(&self) -> CaptureStateDto {
        let preview_running = self.preview_running.load(Ordering::Relaxed);
        let active_camera = *self.active_camera.lock().unwrap();
        let preview_fps = *self.preview_fps.lock().unwrap();
        let telemetry = self.telemetry.lock().unwrap().clone();
        let last_completed_session_id = self.last_completed_session_id.lock().unwrap().clone();

        let rec_guard = self.recording.lock().unwrap();
        if let Some(rec) = rec_guard.as_ref() {
            CaptureStateDto {
                preview_running,
                recording: true,
                active_camera,
                preview_fps,
                current_step_idx: rec.current_step_idx,
                all_steps_done: rec.all_steps_done,
                elapsed_s: rec.started_at.elapsed().as_secs_f64(),
                recorded_frames: rec.total_frames,
                curated_count: rec.curated_frames.len(),
                coverage_score: rec.coverage_score(),
                center_hits: rec.center_hits,
                sectors: rec.sectors,
                steps: rec.steps.clone(),
                telemetry,
                last_completed_session_id,
                active_session_id: Some(rec.session_id.clone()),
            }
        } else {
            let steps: Vec<StepProgressDto> = CaptureStepId::ALL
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
            CaptureStateDto {
                preview_running,
                recording: false,
                active_camera,
                preview_fps,
                current_step_idx: 0,
                all_steps_done: false,
                elapsed_s: 0.0,
                recorded_frames: 0,
                curated_count: 0,
                coverage_score: 0,
                center_hits: 0,
                sectors: [0; capture::NUM_RING_SECTORS],
                steps,
                telemetry,
                last_completed_session_id,
                active_session_id: None,
            }
        }
    }
}

#[derive(Clone)]
pub(crate) struct CachedPipeMeta {
    pub(crate) device: String,
    pub(crate) model: String,
    pub(crate) has_bisenet: bool,
    pub(crate) swapper_models: Vec<SwapperModelInfo>,
    pub(crate) enhancer_models: Vec<EnhancerModelInfo>,
    pub(crate) dfm_models: Vec<DfmModelInfo>,
    pub(crate) active_dfm_id: Option<String>,
    pub(crate) config: PipelineConfig,
}

impl CachedPipeMeta {
    fn loading(cfg: &PipelineConfig) -> Self {
        let swap_list = discover_swapper_models(cfg);
        let enh_list = discover_enhancer_models(cfg);
        let dfm_list = discover_dfm_models(cfg);
        let swap_pretty = swap_list
            .iter()
            .find(|m| m.id == cfg.swapper_model)
            .map(|m| m.name.clone())
            .unwrap_or_else(|| cfg.swapper_model.clone());
        let enh_suffix = if cfg.enhancer_model.contains("gfpgan") {
            " + GFPGAN 512"
        } else if cfg.enhancer_model.contains("gpen") {
            " + GPEN 256"
        } else {
            ""
        };
        Self {
            device: "Apple Silicon".into(),
            model: format!("{swap_pretty}{enh_suffix}"),
            has_bisenet: cfg.bisenet_model_path().exists(),
            swapper_models: swap_list,
            enhancer_models: enh_list,
            dfm_models: dfm_list,
            active_dfm_id: None,
            config: cfg.clone(),
        }
    }

    fn from_pipeline(p: &FaceSwapPipeline) -> Self {
        let swap_list = discover_swapper_models(&p.cfg);
        let enh_list = discover_enhancer_models(&p.cfg);
        let dfm_list = discover_dfm_models(&p.cfg);
        let active_dfm = p.models.active_dfm_info();
        let enh_suffix = match p.models.active_enhancer_info() {
            Some((id, sz)) if id.contains("gpen") => format!(" + GPEN {sz}"),
            Some((id, sz)) if id.contains("gfpgan") => format!(" + GFPGAN {sz}"),
            _ => String::new(),
        };
        let swap_pretty = swap_list
            .iter()
            .find(|m| m.id == p.cfg.swapper_model)
            .map(|m| m.name.clone())
            .unwrap_or_else(|| p.cfg.swapper_model.clone());
        let model_label = active_dfm
            .as_ref()
            .map(|(_, name, _, _)| format!("DFM · {name}"))
            .unwrap_or_else(|| format!("{swap_pretty}{enh_suffix}"));
        let active_id = active_dfm.map(|(id, _, _, _)| id);
        Self {
            device: p.metal.device_name(),
            model: model_label,
            has_bisenet: p.models.has_bisenet(),
            swapper_models: swap_list,
            enhancer_models: enh_list,
            dfm_models: dfm_list,
            active_dfm_id: active_id,
            config: p.cfg.clone(),
        }
    }
}

pub(crate) struct AppState {
    pub(crate) pipe: Mutex<Option<FaceSwapPipeline>>,
    pub(crate) boot: Mutex<BootProgress>,
    /// Lock-free status snapshot updated only when model/config changes so
    /// status polling NEVER contends with the live Metal/CoreML mutex
    /// or calls Objective-C AVCaptureDeviceDiscoverySession while camera is active.
    pub(crate) cached_meta: Mutex<CachedPipeMeta>,
    pub(crate) cameras: Vec<String>,
    pub(crate) sources: Mutex<Vec<StoredSourceView>>,
    pub(crate) last_timings: Mutex<Option<StageTimings>>,
    pub(crate) live_pose: Mutex<LivePoseTelemetry>,
    pub(crate) live_running: Arc<AtomicBool>,
    pub(crate) live_stop: Mutex<Option<Arc<AtomicBool>>>,
    pub(crate) active_camera: Mutex<Option<i32>>,
    pub(crate) live_fps: Mutex<f64>,
    pub(crate) live_mirror: Arc<AtomicBool>,
    pub(crate) virtual_cam_want: Arc<AtomicBool>,
    pub(crate) virtual_cam_active: Arc<AtomicBool>,
    /// Cached CMIO OBS Virtual Camera availability (refreshed every 10s or on toggle)
    /// so status polling never stalls on macOS CMIO XPC device scans.
    pub(crate) vcam_avail_cache: Mutex<(Instant, bool)>,
    pub(crate) direct_frame: Arc<Mutex<DirectFrameSlot>>,
    pub(crate) capture_direct_frame: Arc<Mutex<DirectFrameSlot>>,
    pub(crate) reenact_direct_frame: Arc<Mutex<DirectFrameSlot>>,
    pub(crate) lp_engine: Mutex<Option<LivePortraitEngine>>,
    pub(crate) reenact_settings: Mutex<ReenactSettings>,
    pub(crate) reenact_running: Arc<AtomicBool>,
    pub(crate) reenact_stop: Mutex<Option<Arc<AtomicBool>>>,
    pub(crate) reenact_fps: Mutex<f64>,
    pub(crate) reenact_last_timings: Mutex<Option<ReenactTimings>>,
    pub(crate) reenact_info: Mutex<Option<LpDeviceInfo>>,
    pub(crate) reenact_source_sig: Mutex<Option<String>>,
    pub(crate) reenact_view_count: AtomicUsize,
    pub(crate) reenact_room_plate: Mutex<Option<(Vec<u8>, u32, u32)>>,
    pub(crate) reenact_capture_plate_req: Arc<AtomicBool>,
    pub(crate) reenact_has_room_plate: Arc<AtomicBool>,
    bus: Arc<LiveFrameBus>,
    pub(crate) capture: Arc<CaptureRuntime>,
    pub(crate) samples: Vec<SampleAsset>,
    videos: Mutex<HashMap<String, PathBuf>>,
    next_vid_id: AtomicU64,
    kyc_worker: Mutex<Option<KycWorker>>,
    kyc_sessions: Mutex<HashMap<String, KycSession>>,
    next_kyc_id: AtomicU64,
    ui_dist_dir: PathBuf,
    pub(crate) temp_dir: PathBuf,
}

pub(crate) fn encode_rgb_jpeg(rgb: &[u8], w: u32, h: u32, quality: u8) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity((w as usize * h as usize) / 4);
    let mut enc = JpegEncoder::new_with_quality(&mut out, quality);
    enc.encode(rgb, w, h, ColorType::Rgb8.into())?;
    Ok(out)
}

fn make_thumb_jpeg(img: &ImageBuffer<Rgb<u8>, Vec<u8>>, size: u32) -> Result<Vec<u8>> {
    let dyn_im = image::DynamicImage::ImageRgb8(img.clone());
    let thumb = dyn_im.resize_to_fill(size, size, image::imageops::FilterType::Triangle).to_rgb8();
    encode_rgb_jpeg(thumb.as_raw(), thumb.width(), thumb.height(), 86)
}

fn make_kyc_preview_thumb(jpeg: &[u8]) -> Vec<u8> {
    if let Ok(im) = image::load_from_memory(jpeg) {
        let rgb = im.to_rgb8();
        if let Ok(t) = make_thumb_jpeg(&rgb, 360) {
            return t;
        }
    }
    jpeg.to_vec()
}

fn build_pose_bank(sources: &[StoredSourceView]) -> Option<PoseBank> {
    if sources.is_empty() {
        return None;
    }
    let entries: Vec<PoseEntry> = sources.iter().map(|s| s.entry.clone()).collect();
    let shape = sources.iter().find_map(|s| s.shape);
    Some(PoseBank::from_entries(entries, 0.35).with_shape(shape))
}

fn discover_samples() -> Vec<SampleAsset> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let parent_test = root.join("../test/in");
    let local_samples = root.join("samples");
    let mut out = Vec::new();

    let candidates: Vec<(&str, &str, &'static str, PathBuf)> = vec![
        ("src_custom", "Custom FT (v10.4 · 5-View)", "source", local_samples.join("custom_ft.jpg")),
        ("src_user", "Sample A (5-View Bank)", "source", local_samples.join("sample_a.jpg")),
        ("src_target2", "Sample B (1-Shot)", "source", local_samples.join("sample_b.jpg")),
        ("src_target3", "Sample C (1-Shot)", "source", local_samples.join("sample_c.jpg")),
        ("src_synth", "Synthetic Portrait", "source", parent_test.join("source_synthetic.jpg")),
        ("tgt_user", "Demo Target (Frontal)", "target", local_samples.join("target_demo.jpg")),
        ("tgt_user_3q", "Demo Target (3/4 Pose)", "target", local_samples.join("target_demo_3q.jpg")),
        ("tgt_synth", "Synthetic Target", "target", parent_test.join("target_synthetic.jpg")),
        ("vid_synth", "Synthetic Test Video (3s)", "video", parent_test.join("target_video.mp4")),
    ];
    for (id, name, kind, path) in candidates {
        if path.exists() {
            out.push(SampleAsset {
                id: id.to_string(),
                name: name.to_string(),
                kind,
                path,
            });
        }
    }
    out
}

fn parse_query(url: &str) -> (&str, HashMap<String, String>) {
    let mut map = HashMap::new();
    let Some((path, qs)) = url.split_once('?') else {
        return (url, map);
    };
    for pair in qs.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            map.insert(k.to_string(), url_decode(v));
        }
    }
    (path, map)
}

fn url_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(v) = u8::from_str_radix(hex, 16) {
                    out.push(v);
                    i += 3;
                    continue;
                }
            }
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn json_resp<T: Serialize>(code: u16, val: &T) -> Response<Cursor<Vec<u8>>> {
    let body = serde_json::to_vec(val).unwrap_or_else(|_| b"{}".to_vec());
    let mut r = Response::from_data(body).with_status_code(StatusCode(code));
    r.add_header(Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).unwrap());
    r.add_header(Header::from_bytes(&b"Access-Control-Allow-Origin"[..], &b"*"[..]).unwrap());
    r
}

fn err_resp(code: u16, msg: &str) -> Response<Cursor<Vec<u8>>> {
    json_resp(code, &serde_json::json!({ "error": msg }))
}

fn read_body_limit(req: &mut Request, max_bytes: usize) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    req.as_reader().take((max_bytes + 1) as u64).read_to_end(&mut buf)?;
    if buf.len() > max_bytes {
        anyhow::bail!("Request body exceeds {} MB limit", max_bytes / (1024 * 1024));
    }
    Ok(buf)
}

fn run_kyc_eval(state: &AppState, req_json: &serde_json::Value) -> Result<serde_json::Value> {
    let mut guard = state.kyc_worker.lock().unwrap();
    if guard.is_none() {
        *guard = Some(KycWorker::spawn()?);
    }
    match guard.as_mut().unwrap().evaluate(req_json) {
        Ok(val) => Ok(val),
        Err(_) => {
            // Auto-recover once if Python worker crashed or timed out
            *guard = Some(KycWorker::spawn()?);
            guard.as_mut().unwrap().evaluate(req_json)
        }
    }
}

fn set_boot_progress(state: &AppState, status: &str, stage: &str, progress: u8, error: Option<String>) {
    *state.boot.lock().unwrap() = BootProgress {
        state: status.into(),
        stage: stage.into(),
        progress,
        error,
    };
}

fn load_source_with_pipe(
    state: &AppState,
    p: &mut FaceSwapPipeline,
    bytes: &[u8],
    name: String,
    append: bool,
) -> Result<Vec<SourceViewDto>> {
    let img = image::load_from_memory(bytes)
        .context("Invalid image file")?
        .to_rgb8();
    let (w, h) = img.dimensions();
    let thumb_jpeg = make_thumb_jpeg(&img, 192)?;
    let full_jpeg = encode_rgb_jpeg(img.as_raw(), w, h, 92)?;

    let face = p
        .models
        .detect_primary_face(img.as_raw(), w, h)?
        .context("No face detected in uploaded source image")?;
    let emb = p
        .models
        .extract_embedding(&mut p.metal, img.as_raw(), w, h, &face)?;
    let shape = p.extract_shape_from_rgb(img.as_raw(), w, h, &face).ok().flatten();
    let (yaw, pitch) = estimate_pose_proxy(&face.kps);
    let entry = PoseEntry {
        yaw,
        pitch,
        embedding: emb,
    };

    let mut srcs = state.sources.lock().unwrap();
    if !append {
        srcs.clear();
    }
    srcs.push(StoredSourceView {
        name,
        entry,
        shape,
        thumb_jpeg,
        full_jpeg,
    });
    Ok(srcs
        .iter()
        .enumerate()
        .map(|(idx, s)| SourceViewDto {
            idx,
            name: s.name.clone(),
            yaw: s.entry.yaw,
            pitch: s.entry.pitch,
        })
        .collect())
}

fn append_sample_posebank_with_pipe(
    state: &AppState,
    p: &mut FaceSwapPipeline,
    sample_id: &str,
) -> Option<Vec<SourceViewDto>> {
    let (subdir, prefix) = match sample_id {
        "src_custom" => ("custom_ft_posebank", "Custom FT"),
        "src_user" => ("sample_a_posebank", "Sample A"),
        _ => return None,
    };
    let pb_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("samples")
        .join(subdir);
    let canonical = [
        ("left.jpg", "Left 3/4"),
        ("right.jpg", "Right 3/4"),
        ("up.jpg", "Tilt Up"),
        ("down.jpg", "Tilt Down"),
    ];
    let mut loaded_files = std::collections::HashSet::new();
    let mut to_load: Vec<(PathBuf, String)> = Vec::new();
    for (fname, nice) in canonical {
        let pth = pb_dir.join(fname);
        if pth.exists() {
            loaded_files.insert(fname.to_ascii_lowercase());
            to_load.push((pth, format!("{prefix} · {nice}")));
        }
    }
    if let Ok(rd) = std::fs::read_dir(&pb_dir) {
        let mut extra_paths: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|pth| {
                let Some(ext) = pth.extension().and_then(|e| e.to_str()) else {
                    return false;
                };
                if !matches!(ext.to_ascii_lowercase().as_str(), "jpg" | "jpeg" | "png") {
                    return false;
                }
                let fname = pth
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                !loaded_files.contains(&fname)
            })
            .collect();
        extra_paths.sort();
        for pth in extra_paths.into_iter().take(11) {
            let stem = pth
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("view")
                .replace('_', " ");
            to_load.push((pth, format!("{prefix} · {stem}")));
        }
    }
    let mut last_views = None;
    for (pth, label) in to_load {
        if let Ok(bytes) = std::fs::read(&pth) {
            if let Ok(views) = load_source_with_pipe(state, p, &bytes, label, true) {
                last_views = Some(views);
            }
        }
    }
    last_views
}

fn append_sample_posebank(state: &Arc<AppState>, sample_id: &str) -> Option<Vec<SourceViewDto>> {
    let mut guard = state.pipe.lock().unwrap();
    let p = guard.as_mut()?;
    append_sample_posebank_with_pipe(state, p, sample_id)
}

fn load_source_from_bytes(
    state: &AppState,
    bytes: &[u8],
    name: String,
    append: bool,
) -> Result<Vec<SourceViewDto>> {
    let mut guard = state.pipe.lock().unwrap();
    let p = guard
        .as_mut()
        .context("Engine is still warming up — please wait a moment.")?;
    load_source_with_pipe(state, p, bytes, name, append)
}

fn swap_image_bytes(state: &AppState, bytes: &[u8]) -> Result<(Vec<u8>, StageTimings)> {
    let img = image::load_from_memory(bytes)
        .context("Invalid target image")?
        .to_rgb8();
    let (w, h) = img.dimensions();
    let mut raw = img.into_raw();

    let timings = {
        let mut guard = state.pipe.lock().unwrap();
        let p = guard
            .as_mut()
            .context("Engine is still warming up — please wait a moment.")?;
        if let Some((_, _, dfm_mode, crop_size)) = p.models.active_dfm_info() {
            p.process_frame_dfm_inplace(dfm_mode, crop_size, &mut raw, w, h, None)?
                .context("No face detected in target image")?
        } else {
            let bank = {
                let srcs = state.sources.lock().unwrap();
                build_pose_bank(&srcs).context("No source identity loaded yet")?
            };
            let tgt_emb = if (p.cfg.id_weight - 0.5).abs() > 1e-3 {
                if let Some(tf) = p.models.detect_primary_face(&raw, w, h)? {
                    Some(p.models.extract_embedding(&mut p.metal, &raw, w, h, &tf)?)
                } else {
                    None
                }
            } else {
                None
            };
            p.process_frame_inplace(&bank, tgt_emb.as_ref(), &mut raw, w, h, None)?
                .context("No face detected in target image")?
        }
    };

    *state.last_timings.lock().unwrap() = Some(timings);
    let jpeg = encode_rgb_jpeg(&raw, w, h, 93)?;
    Ok((jpeg, timings))
}

fn cached_vcam_available(state: &AppState, force_refresh: bool) -> bool {
    let mut g = state.vcam_avail_cache.lock().unwrap();
    if force_refresh || g.0.elapsed() >= Duration::from_secs(10) {
        let avail = is_virtual_camera_available();
        *g = (Instant::now(), avail);
    }
    g.1
}

fn start_live_thread(state: Arc<AppState>, cam_idx: i32, req_w: u32, req_h: u32) -> Result<()> {
    if state.pipe.lock().unwrap().is_none() {
        anyhow::bail!("Engine is still warming up — please wait a moment.");
    }
    stop_capture_preview_thread(&state);
    stop_reenact_live_thread(&state);
    stop_live_thread(&state);
    let stop_flag = Arc::new(AtomicBool::new(false));
    *state.live_stop.lock().unwrap() = Some(stop_flag.clone());

    let cam = MacCamera::open(cam_idx, req_w, req_h, 60)?;

    state.live_running.store(true, Ordering::SeqCst);
    state.virtual_cam_active.store(false, Ordering::SeqCst);
    *state.active_camera.lock().unwrap() = Some(cam_idx);

    // Dedicated 1-slot latest-frame JPEG encoder thread with recycled buffer (zero per-frame heap alloc).
    let jpeg_slot: Arc<(Mutex<(Option<(Vec<u8>, u32, u32)>, Vec<u8>)>, Condvar)> =
        Arc::new((Mutex::new((None, Vec::new())), Condvar::new()));
    let enc_slot = jpeg_slot.clone();
    let enc_stop = stop_flag.clone();
    let enc_bus = state.bus.clone();
    std::thread::spawn(move || {
        let (lock, cv) = &*enc_slot;
        loop {
            let item = {
                let mut g = lock.lock().unwrap();
                while g.0.is_none() && !enc_stop.load(Ordering::Relaxed) {
                    let (ng, _) = cv.wait_timeout(g, Duration::from_millis(80)).unwrap();
                    g = ng;
                }
                if enc_stop.load(Ordering::Relaxed) {
                    break;
                }
                g.0.take()
            };
            if let Some((rgb, w, h)) = item {
                if let Ok(jpeg) = encode_rgb_jpeg(&rgb, w, h, 82) {
                    enc_bus.publish(jpeg);
                }
                // Return buffer to slot so producer reuses capacity without re-allocating
                let mut g = lock.lock().unwrap();
                if g.1.capacity() < rgb.capacity() {
                    g.1 = rgb;
                }
            }
        }
    });

    // Dedicated 1-slot latest-frame Virtual Camera thread: moves CMIO open/close,
    // RGB->UYVY conversion, IOSurface locking, and CMSimpleQueueEnqueue completely off
    // the live CoreML/Metal inference thread so Virtual Cam adds 0.0 ms latency to Studio FPS.
    let vcam_slot: Arc<(Mutex<(Option<(Vec<u8>, u32, u32)>, Vec<u8>)>, Condvar)> =
        Arc::new((Mutex::new((None, Vec::new())), Condvar::new()));
    let vc_slot = vcam_slot.clone();
    let vc_stop = stop_flag.clone();
    let vc_state = state.clone();
    std::thread::spawn(move || {
        let (lock, cv) = &*vc_slot;
        let mut vcam: Option<MacVirtualCamera> = None;
        loop {
            let item = {
                let mut g = lock.lock().unwrap();
                while g.0.is_none() && !vc_stop.load(Ordering::Relaxed) {
                    if !vc_state.virtual_cam_want.load(Ordering::Relaxed) && vcam.is_some() {
                        break;
                    }
                    let (ng, _) = cv.wait_timeout(g, Duration::from_millis(80)).unwrap();
                    g = ng;
                }
                if vc_stop.load(Ordering::Relaxed) {
                    break;
                }
                g.0.take()
            };

            let want = vc_state.virtual_cam_want.load(Ordering::Relaxed);
            if !want {
                if vcam.is_some() {
                    vcam = None;
                    vc_state.virtual_cam_active.store(false, Ordering::SeqCst);
                }
                if let Some((rgb, _, _)) = item {
                    let mut g = lock.lock().unwrap();
                    if g.1.capacity() < rgb.capacity() {
                        g.1 = rgb;
                    }
                }
                continue;
            }

            if let Some((rgb, w, h)) = item {
                if vcam.is_none() {
                    match MacVirtualCamera::open(w, h) {
                        Ok(vc) => {
                            vcam = Some(vc);
                            vc_state.virtual_cam_active.store(true, Ordering::SeqCst);
                        }
                        Err(e) => {
                            eprintln!("[silicon-face] Virtual camera open failed: {e}");
                            vc_state.virtual_cam_want.store(false, Ordering::SeqCst);
                            vc_state.virtual_cam_active.store(false, Ordering::SeqCst);
                        }
                    }
                }
                if let Some(vc) = vcam.as_mut() {
                    vc.send_rgb(&rgb, w, h);
                }
                let mut g = lock.lock().unwrap();
                if g.1.capacity() < rgb.capacity() {
                    g.1 = rgb;
                }
            }
        }
        drop(vcam);
        vc_state.virtual_cam_active.store(false, Ordering::SeqCst);
    });

    std::thread::spawn(move || {
        let mut cam = cam;
        let mut frame_buf = vec![0_u8; 1920 * 1080 * 3];
        let mut tgt_emb: Option<[f32; 512]> = None;
        let mut last_t = Instant::now();
        let mut fps_t: Option<Instant> = None;
        let mut fps_frames = 0_u32;

        while !stop_flag.load(Ordering::Relaxed) {
            let Some((w, h)) = cam.grab_rgb(&mut frame_buf, 60) else {
                continue;
            };

            let now = Instant::now();
            let dt = (now - last_t).as_secs_f32().clamp(1.0 / 120.0, 0.2);
            last_t = now;

            let slice = &mut frame_buf[..(w as usize * h as usize * 3)];

            let bank_opt = {
                let srcs = state.sources.lock().unwrap();
                build_pose_bank(&srcs)
            };

            if let Ok(mut guard) = state.pipe.lock() {
                if let Some(p) = guard.as_mut() {
                    if let Some((_, _, dfm_mode, crop_size)) = p.models.active_dfm_info() {
                        match p.process_frame_dfm_inplace(dfm_mode, crop_size, slice, w, h, Some(dt)) {
                            Ok(Some(t)) => {
                                *state.last_timings.lock().unwrap() = Some(t);
                            }
                            Ok(None) => {}
                            Err(e) => {
                                eprintln!("[silicon-face] DFM frame error: {e}");
                            }
                        }
                    } else if let Some(bank) = bank_opt {
                        if tgt_emb.is_none() && (p.cfg.id_weight - 0.5).abs() > 1e-3 {
                            if let Ok(Some(tf)) = p.models.detect_primary_face(slice, w, h) {
                                if let Ok(e) = p.models.extract_embedding(&mut p.metal, slice, w, h, &tf) {
                                    tgt_emb = Some(e);
                                }
                            }
                        }
                        if let Ok(Some(t)) = p.process_frame_inplace(&bank, tgt_emb.as_ref(), slice, w, h, Some(dt)) {
                            *state.last_timings.lock().unwrap() = Some(t);
                        }
                        *state.live_pose.lock().unwrap() = p.last_pose;
                    } else {
                        if let Ok(Some(face)) = p.models.detect_primary_face(slice, w, h) {
                            let (yaw, pitch) = estimate_pose_proxy(&face.kps);
                            let fw = (face.bbox[2] - face.bbox[0]).max(1.0);
                            let fh = (face.bbox[3] - face.bbox[1]).max(1.0);
                            *state.live_pose.lock().unwrap() = LivePoseTelemetry {
                                face_detected: true,
                                yaw,
                                pitch,
                                yaw_deg: yaw * 62.0,
                                pitch_deg: pitch * 42.0,
                                cx: (face.bbox[0] + 0.5 * fw) / (w.max(1) as f32),
                                cy: (face.bbox[1] + 0.5 * fh) / (h.max(1) as f32),
                                face_scale: fh / (h.max(1) as f32),
                            };
                        } else {
                            *state.live_pose.lock().unwrap() = LivePoseTelemetry::default();
                        }
                    }
                }
            }

            // Non-blocking handoff to Virtual Camera worker thread when active
            if state.virtual_cam_want.load(Ordering::Relaxed) {
                let (lock, cv) = &*vcam_slot;
                let mut g = lock.lock().unwrap();
                let mut buf = if let Some((prev, _, _)) = g.0.take() {
                    prev
                } else {
                    std::mem::take(&mut g.1)
                };
                buf.clear();
                buf.extend_from_slice(slice);
                g.0 = Some((buf, w, h));
                cv.notify_one();
            }

            // Publish zero-copy BGRA RenderImage directly for native GPUI Metal rendering (~0.08 ms SIMD)
            {
                let mirror = state.live_mirror.load(Ordering::Relaxed);
                state.direct_frame.lock().unwrap().publish_rgb(slice, w, h, mirror);
            }

            // Non-blocking handoff to parallel JPEG encoder thread ONLY when HTTP MJPEG viewers exist
            if state.bus.has_viewers() {
                let (lock, cv) = &*jpeg_slot;
                let mut g = lock.lock().unwrap();
                let mut buf = if let Some((prev, _, _)) = g.0.take() {
                    prev
                } else {
                    std::mem::take(&mut g.1)
                };
                buf.clear();
                buf.extend_from_slice(slice);
                g.0 = Some((buf, w, h));
                cv.notify_one();
            }

            match fps_t {
                None => {
                    // Start FPS timer only after the first camera frame arrives so
                    // AVFoundation sensor spin-up never biases the initial FPS low.
                    fps_t = Some(Instant::now());
                    fps_frames = 0;
                }
                Some(t0) => {
                    fps_frames += 1;
                    let el = t0.elapsed().as_secs_f64();
                    if el >= 0.5 {
                        *state.live_fps.lock().unwrap() = fps_frames as f64 / el;
                        fps_t = Some(Instant::now());
                        fps_frames = 0;
                    }
                }
            }
        }
        // Wake worker threads so they exit promptly
        jpeg_slot.1.notify_all();
        vcam_slot.1.notify_all();
        let is_current = state
            .live_stop
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|cur| Arc::ptr_eq(cur, &stop_flag));
        if is_current {
            state.virtual_cam_active.store(false, Ordering::SeqCst);
            state.live_running.store(false, Ordering::SeqCst);
            *state.active_camera.lock().unwrap() = None;
            *state.live_fps.lock().unwrap() = 0.0;
        }
    });
    Ok(())
}

fn stop_live_thread(state: &AppState) {
    if let Some(flag) = state.live_stop.lock().unwrap().take() {
        flag.store(true, Ordering::SeqCst);
    }
    state.live_running.store(false, Ordering::SeqCst);
}

fn stop_reenact_live_thread(state: &AppState) {
    if let Some(flag) = state.reenact_stop.lock().unwrap().take() {
        flag.store(true, Ordering::SeqCst);
    }
    state.reenact_running.store(false, Ordering::SeqCst);
}

fn stop_capture_preview_thread(state: &AppState) {
    if let Some(flag) = state.capture.preview_stop.lock().unwrap().take() {
        flag.store(true, Ordering::SeqCst);
    }
    state.capture.preview_running.store(false, Ordering::SeqCst);
    // Finalize or drop any active recording so ffmpeg closes cleanly.
    if let Some(rec) = state.capture.recording.lock().unwrap().take() {
        if let Ok(manifest) = rec.finalize() {
            *state.capture.last_completed_session_id.lock().unwrap() = Some(manifest.session_id);
        }
    }
}

fn start_capture_preview_thread(
    state: Arc<AppState>,
    cam_idx: i32,
    req_w: u32,
    req_h: u32,
) -> Result<()> {
    stop_live_thread(&state);
    stop_reenact_live_thread(&state);
    stop_capture_preview_thread(&state);

    let stop_flag = Arc::new(AtomicBool::new(false));
    *state.capture.preview_stop.lock().unwrap() = Some(stop_flag.clone());
    state.capture.preview_running.store(true, Ordering::SeqCst);
    *state.capture.active_camera.lock().unwrap() = Some(cam_idx);

    let cam = MacCamera::open(cam_idx, req_w, req_h, 30)?;

    std::thread::spawn(move || {
        let mut cam = cam;
        let mut frame_buf = vec![0_u8; 1920 * 1080 * 3];
        let mut fps_t = Instant::now();
        let mut fps_frames = 0_u32;

        while !stop_flag.load(Ordering::Relaxed) {
            let Some((w, h)) = cam.grab_rgb(&mut frame_buf, 60) else {
                continue;
            };
            *state.capture.frame_dims.lock().unwrap() = (w, h);
            let slice = &frame_buf[..(w as usize * h as usize * 3)];

            // Fast SCRFD detection (~5ms) on raw unswapped camera frame
            let face_opt = {
                if let Ok(guard) = state.pipe.lock() {
                    guard
                        .as_ref()
                        .and_then(|pipe| pipe.models.detect_primary_face(slice, w, h).ok().flatten())
                } else {
                    None
                }
            };

            let active_step = {
                state
                    .capture
                    .recording
                    .lock()
                    .unwrap()
                    .as_ref()
                    .and_then(|r| r.active_step())
            };

            let telemetry = capture::evaluate_frame_telemetry(
                slice,
                w,
                h,
                face_opt.as_ref(),
                active_step,
                true, // mirror-intuitive screen yaw matching CSS scaleX(-1) preview
            );
            *state.capture.telemetry.lock().unwrap() = telemetry.clone();

            // If recording is active, feed frame into MP4 recorder + keyframe curator
            let mut auto_finished_rec: Option<ActiveRecording> = None;
            {
                let mut rec_guard = state.capture.recording.lock().unwrap();
                if let Some(rec) = rec_guard.as_mut() {
                    rec.ingest_frame(slice, w, h, &telemetry);
                    if rec.all_steps_done {
                        auto_finished_rec = rec_guard.take();
                    }
                }
            }
            if let Some(rec) = auto_finished_rec {
                if let Ok(manifest) = rec.finalize() {
                    *state.capture.last_completed_session_id.lock().unwrap() =
                        Some(manifest.session_id);
                }
            }

            state.capture_direct_frame.lock().unwrap().publish_rgb(slice, w, h, true);
            if state.capture.bus.has_viewers() {
                if let Ok(jpeg) = encode_rgb_jpeg(slice, w, h, 82) {
                    state.capture.bus.publish(jpeg);
                }
            }

            fps_frames += 1;
            let el = fps_t.elapsed().as_secs_f64();
            if el >= 0.5 {
                *state.capture.preview_fps.lock().unwrap() = fps_frames as f64 / el;
                fps_t = Instant::now();
                fps_frames = 0;
            }
        }

        state.capture.preview_running.store(false, Ordering::SeqCst);
        *state.capture.active_camera.lock().unwrap() = None;
        *state.capture.preview_fps.lock().unwrap() = 0.0;
    });
    Ok(())
}

fn content_type_for_path(p: &Path) -> &'static str {
    match p.extension().and_then(|s| s.to_str()).unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "application/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "mp4" => "video/mp4",
        "woff2" => "font/woff2",
        "json" => "application/json",
        _ => "application/octet-stream",
    }
}

fn serve_mp4_with_range(req: Request, bytes: Vec<u8>) {
    let total = bytes.len();
    let range_hdr = req
        .headers()
        .iter()
        .find(|h| h.field.as_str().as_str().eq_ignore_ascii_case("range"))
        .map(|h| h.value.as_str().to_string());

    if let Some(rh) = range_hdr {
        if let Some(spec) = rh.strip_prefix("bytes=") {
            let first = spec.split(',').next().unwrap_or("").trim();
            if let Some((s_str, e_str)) = first.split_once('-') {
                let start = if s_str.is_empty() {
                    let suffix = e_str.parse::<usize>().unwrap_or(0);
                    total.saturating_sub(suffix)
                } else {
                    s_str.parse::<usize>().unwrap_or(0)
                };
                let end = if e_str.is_empty() {
                    total.saturating_sub(1)
                } else {
                    e_str.parse::<usize>().unwrap_or(total.saturating_sub(1)).min(total.saturating_sub(1))
                };
                if start <= end && start < total {
                    let slice = bytes[start..=end].to_vec();
                    let mut r = Response::from_data(slice).with_status_code(StatusCode(206));
                    r.add_header(Header::from_bytes(&b"Content-Type"[..], &b"video/mp4"[..]).unwrap());
                    r.add_header(Header::from_bytes(&b"Accept-Ranges"[..], &b"bytes"[..]).unwrap());
                    r.add_header(
                        Header::from_bytes(
                            &b"Content-Range"[..],
                            format!("bytes {start}-{end}/{total}").as_bytes(),
                        )
                        .unwrap(),
                    );
                    r.add_header(Header::from_bytes(&b"Access-Control-Allow-Origin"[..], &b"*"[..]).unwrap());
                    let _ = req.respond(r);
                    return;
                }
            }
        }
    }

    let mut r = Response::from_data(bytes);
    r.add_header(Header::from_bytes(&b"Content-Type"[..], &b"video/mp4"[..]).unwrap());
    r.add_header(Header::from_bytes(&b"Accept-Ranges"[..], &b"bytes"[..]).unwrap());
    r.add_header(Header::from_bytes(&b"Access-Control-Allow-Origin"[..], &b"*"[..]).unwrap());
    let _ = req.respond(r);
}

fn serve_static(req: Request, dist_dir: &Path, path_str: &str) {
    let rel = path_str.trim_start_matches('/');
    let rel = if rel.is_empty() { "index.html" } else { rel };
    // Block path traversal
    if rel.contains("..") {
        let _ = req.respond(err_resp(400, "Invalid path"));
        return;
    }
    let candidate = dist_dir.join(rel);
    let target = if candidate.is_file() {
        candidate
    } else {
        dist_dir.join("index.html")
    };
    if let Ok(bytes) = std::fs::read(&target) {
        let ct = content_type_for_path(&target);
        let mut r = Response::from_data(bytes);
        r.add_header(Header::from_bytes(&b"Content-Type"[..], ct.as_bytes()).unwrap());
        let _ = req.respond(r);
    } else {
        let _ = req.respond(err_resp(
            404,
            "UI bundle not built yet. Run `cd ui && bun run build`.",
        ));
    }
}

fn handle_request(mut req: Request, state: Arc<AppState>) {
    let method = req.method().clone();
    let url = req.url().to_string();
    let (path, qs) = parse_query(&url);

    // CORS preflight for local dev
    if method == Method::Options {
        let mut r = Response::empty(204);
        r.add_header(Header::from_bytes(&b"Access-Control-Allow-Origin"[..], &b"*"[..]).unwrap());
        r.add_header(Header::from_bytes(&b"Access-Control-Allow-Methods"[..], &b"GET,POST,PATCH,DELETE,OPTIONS"[..]).unwrap());
        r.add_header(Header::from_bytes(&b"Access-Control-Allow-Headers"[..], &b"Content-Type"[..]).unwrap());
        let _ = req.respond(r);
        return;
    }

    match (&method, path) {
        (Method::Get, "/api/status") => {
            let meta = state.cached_meta.lock().unwrap().clone();
            let boot = state.boot.lock().unwrap().clone();
            let source_views = state
                .sources
                .lock()
                .unwrap()
                .iter()
                .enumerate()
                .map(|(idx, s)| SourceViewDto {
                    idx,
                    name: s.name.clone(),
                    yaw: s.entry.yaw,
                    pitch: s.entry.pitch,
                })
                .collect();
            let dto = StatusDto {
                boot_state: boot.state,
                boot_stage: boot.stage,
                boot_progress: boot.progress,
                boot_error: boot.error,
                device: meta.device,
                model: meta.model,
                has_bisenet: meta.has_bisenet,
                cameras: state.cameras.clone(),
                active_camera: *state.active_camera.lock().unwrap(),
                live_running: state.live_running.load(Ordering::Relaxed),
                fps: *state.live_fps.lock().unwrap(),
                virtual_cam_available: cached_vcam_available(&state, false),
                virtual_cam_active: state.virtual_cam_active.load(Ordering::Relaxed),
                last_timings: *state.last_timings.lock().unwrap(),
                source_views,
                swapper_models: meta.swapper_models,
                enhancer_models: meta.enhancer_models,
                dfm_models: meta.dfm_models,
                active_dfm_id: meta.active_dfm_id,
                config: meta.config,
            };
            let _ = req.respond(json_resp(200, &dto));
        }

        (Method::Post, "/api/swapper/select") => {
            let parsed = read_body_limit(&mut req, 64 * 1024)
                .and_then(|b| Ok(serde_json::from_slice::<ModelSelectReq>(&b)?));
            match parsed {
                Ok(body) => {
                    let t0 = Instant::now();
                    let res: Result<(String, String)> = (|| {
                        let mut guard = state.pipe.lock().unwrap();
                        let p = guard
                            .as_mut()
                            .context("Engine is still warming up — please wait a moment.")?;
                        p.models.clear_dfm_model();
                        let info = p.models.switch_swapper(&p.cfg, &body.id)?;
                        p.cfg.swapper_model = info.id.clone();
                        p.warmup();
                        *state.cached_meta.lock().unwrap() = CachedPipeMeta::from_pipeline(p);
                        Ok((info.id, info.name))
                    })();
                    match res {
                        Ok((swapper_model, name)) => {
                            let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
                            let _ = req.respond(json_resp(
                                200,
                                &serde_json::json!({
                                    "swapper_model": swapper_model,
                                    "model": name,
                                    "load_ms": (load_ms * 10.0).round() / 10.0,
                                }),
                            ));
                        }
                        Err(e) => {
                            let _ = req.respond(err_resp(400, &format!("{e}")));
                        }
                    }
                }
                Err(e) => {
                    let _ = req.respond(err_resp(400, &format!("{e}")));
                }
            }
        }

        (Method::Post, "/api/enhancer/select") => {
            let parsed = read_body_limit(&mut req, 64 * 1024)
                .and_then(|b| Ok(serde_json::from_slice::<ModelSelectReq>(&b)?));
            match parsed {
                Ok(body) => {
                    let t0 = Instant::now();
                    let res: Result<(String, String)> = (|| {
                        let mut guard = state.pipe.lock().unwrap();
                        let p = guard
                            .as_mut()
                            .context("Engine is still warming up — please wait a moment.")?;
                        let loaded = p.models.load_enhancer(&p.cfg, &body.id)?;
                        let (id, name) = match loaded {
                            Some(info) => (info.id, info.name),
                            None => ("none".to_string(), "Off".to_string()),
                        };
                        p.cfg.enhancer_model = id.clone();
                        *state.cached_meta.lock().unwrap() = CachedPipeMeta::from_pipeline(p);
                        Ok((id, name))
                    })();
                    match res {
                        Ok((enhancer_model, name)) => {
                            let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
                            let _ = req.respond(json_resp(
                                200,
                                &serde_json::json!({
                                    "enhancer_model": enhancer_model,
                                    "name": name,
                                    "load_ms": (load_ms * 10.0).round() / 10.0,
                                }),
                            ));
                        }
                        Err(e) => {
                            let _ = req.respond(err_resp(400, &format!("{e}")));
                        }
                    }
                }
                Err(e) => {
                    let _ = req.respond(err_resp(400, &format!("{e}")));
                }
            }
        }

        (Method::Post, "/api/dfm/select") => {
            let parsed = read_body_limit(&mut req, 64 * 1024)
                .and_then(|b| Ok(serde_json::from_slice::<DfmSelectReq>(&b)?));
            match parsed {
                Ok(body) => {
                    let t0 = Instant::now();
                    let res: Result<(Option<String>, String)> = (|| {
                        let guard = state.pipe.lock().unwrap();
                        let p = guard
                            .as_ref()
                            .context("Engine is still warming up — please wait a moment.")?;
                        let out = if let Some(id) = body.id.filter(|s| !s.is_empty()) {
                            let list = discover_dfm_models(&p.cfg);
                            if let Some(info) = list.into_iter().find(|m| m.id == id) {
                                p.models.load_dfm_model(&info)?;
                                (Some(info.id), format!("DFM · {}", info.name))
                            } else {
                                anyhow::bail!("Fine-tuned model not found: {id}");
                            }
                        } else {
                            p.models.clear_dfm_model();
                            (None, p.cfg.swapper_model.clone())
                        };
                        *state.cached_meta.lock().unwrap() = CachedPipeMeta::from_pipeline(p);
                        Ok(out)
                    })();
                    match res {
                        Ok((active_dfm_id, model)) => {
                            let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
                            let _ = req.respond(json_resp(
                                200,
                                &serde_json::json!({
                                    "active_dfm_id": active_dfm_id,
                                    "model": model,
                                    "load_ms": (load_ms * 10.0).round() / 10.0,
                                }),
                            ));
                        }
                        Err(e) => {
                            let _ = req.respond(err_resp(400, &format!("{e}")));
                        }
                    }
                }
                Err(e) => {
                    let _ = req.respond(err_resp(400, &format!("{e}")));
                }
            }
        }

        (Method::Get, "/api/config") => {
            let cfg = state.cached_meta.lock().unwrap().config.clone();
            let _ = req.respond(json_resp(200, &cfg));
        }

        (Method::Patch, "/api/config") => {
            match read_body_limit(&mut req, 256 * 1024)
                .and_then(|b| Ok(serde_json::from_slice::<ConfigPatch>(&b)?))
            {
                Ok(patch) => {
                    let mut guard = state.pipe.lock().unwrap();
                    let Some(p) = guard.as_mut() else {
                        let _ = req.respond(err_resp(503, "Engine is still warming up."));
                        return;
                    };
                    if let Some(v) = patch.id_weight { p.cfg.id_weight = v.clamp(0.0, 1.0); }
                    if let Some(v) = patch.color_strength { p.cfg.color_strength = v.clamp(0.0, 1.0); }
                    if let Some(v) = patch.skin_tone_preserve { p.cfg.skin_tone_preserve = v.clamp(0.0, 1.0); }
                    if let Some(v) = patch.face_shape_strength { p.cfg.face_shape_strength = v.clamp(0.0, 1.0); }
                    if let Some(v) = patch.sharpen_strength { p.cfg.sharpen_strength = v.clamp(0.0, 1.5); }
                    if let Some(v) = patch.pore_transfer { p.cfg.pore_transfer = v.clamp(0.0, 0.8); }
                    if let Some(v) = patch.enhancer_blend { p.cfg.enhancer_blend = v.clamp(0.0, 1.0); }
                    if let Some(v) = patch.mask_low { p.cfg.mask_low = v.clamp(0.0, 0.9); }
                    if let Some(v) = patch.mask_high { p.cfg.mask_high = v.clamp(0.05, 1.0); }
                    if let Some(v) = patch.mask_blur_sigma { p.cfg.mask_blur_sigma = v.clamp(0.0, 15.0); }
                    if let Some(v) = patch.use_laplacian { p.cfg.use_laplacian = v; }
                    if let Some(v) = patch.use_semantic_mask { p.cfg.use_semantic_mask = v; }
                    if let Some(v) = patch.protect_mouth { p.cfg.protect_mouth = v; }
                    if let Some(v) = patch.protect_glasses { p.cfg.protect_glasses = v; }
                    if let Some(v) = patch.use_one_euro {
                        p.cfg.use_one_euro = v;
                        p.stabilizer.reset();
                    }
                    if let Some(v) = patch.split_screen {
                        p.cfg.split_screen = v;
                    }
                    let cfg = p.cfg.clone();
                    state.cached_meta.lock().unwrap().config = cfg.clone();
                    let _ = req.respond(json_resp(200, &cfg));
                }
                Err(e) => {
                    let _ = req.respond(err_resp(400, &format!("{e}")));
                }
            }
        }

        (Method::Post, "/api/source") => {
            let name = qs.get("name").cloned().unwrap_or_else(|| "source.jpg".into());
            let append = qs.get("append").map(|v| v == "1" || v == "true").unwrap_or(false);
            match read_body_limit(&mut req, 32 * 1024 * 1024)
                .and_then(|b| load_source_from_bytes(&state, &b, name, append))
            {
                Ok(views) => {
                    let _ = req.respond(json_resp(200, &serde_json::json!({ "source_views": views })));
                }
                Err(e) => {
                    let _ = req.respond(err_resp(400, &format!("{e}")));
                }
            }
        }

        (Method::Post, "/api/source/sample") => {
            let id = qs.get("id").map(|s| s.as_str()).unwrap_or("");
            let append = qs.get("append").map(|v| v == "1" || v == "true").unwrap_or(false);
            if let Some(sample) = state.samples.iter().find(|s| s.id == id && s.kind == "source") {
                let sample_id = sample.id.clone();
                let sample_name = sample.name.clone();
                let sample_path = sample.path.clone();
                match std::fs::read(&sample_path)
                    .map_err(anyhow::Error::from)
                    .and_then(|b| load_source_from_bytes(&state, &b, sample_name, append))
                {
                    Ok(views) => {
                        let final_views = if !append {
                            append_sample_posebank(&state, &sample_id).unwrap_or(views)
                        } else {
                            views
                        };
                        // Automatically pair built-in personas (Target 1 / Target 3) with their
                        // dedicated fine-tuned CoreML checkpoint and warm it up cleanly.
                        let switched: Option<(String, String)> = if !append {
                            let mut guard = state.pipe.lock().unwrap();
                            if let Some(p) = guard.as_mut() {
                                if let Some(desired) = p.cfg.preferred_swapper_for_sample(&sample_id) {
                                    if p.cfg.swapper_model != desired {
                                        p.models.clear_dfm_model();
                                        if let Ok(info) = p.models.switch_swapper(&p.cfg, desired) {
                                            p.cfg.swapper_model = info.id.clone();
                                            p.warmup();
                                            *state.cached_meta.lock().unwrap() = CachedPipeMeta::from_pipeline(p);
                                            Some((info.id, info.name))
                                        } else {
                                            None
                                        }
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        let meta = state.cached_meta.lock().unwrap().clone();
                        let _ = req.respond(json_resp(
                            200,
                            &serde_json::json!({
                                "source_views": final_views,
                                "swapper_model": switched.as_ref().map(|s| s.0.clone()).unwrap_or(meta.config.swapper_model),
                                "model": switched.as_ref().map(|s| s.1.clone()).unwrap_or(meta.model),
                            }),
                        ));
                    }
                    Err(e) => {
                        let _ = req.respond(err_resp(400, &format!("{e}")));
                    }
                }
            } else {
                let _ = req.respond(err_resp(404, "Sample source not found"));
            }
        }

        (Method::Post, "/api/swap/image") => {
            match read_body_limit(&mut req, 32 * 1024 * 1024)
                .and_then(|b| swap_image_bytes(&state, &b))
            {
                Ok((jpeg, t)) => {
                    let mut r = Response::from_data(jpeg);
                    r.add_header(Header::from_bytes(&b"Content-Type"[..], &b"image/jpeg"[..]).unwrap());
                    r.add_header(Header::from_bytes(&b"X-SF-Total-Ms"[..], format!("{:.2}", t.total_ms).as_bytes()).unwrap());
                    r.add_header(Header::from_bytes(&b"X-SF-Det-Ms"[..], format!("{:.2}", t.det_ms).as_bytes()).unwrap());
                    r.add_header(Header::from_bytes(&b"X-SF-Warp-Ms"[..], format!("{:.2}", t.warp_ms).as_bytes()).unwrap());
                    r.add_header(Header::from_bytes(&b"X-SF-Infer-Ms"[..], format!("{:.2}", t.infer_ms).as_bytes()).unwrap());
                    r.add_header(Header::from_bytes(&b"X-SF-Mask-Ms"[..], format!("{:.2}", t.mask_lab_ms).as_bytes()).unwrap());
                    r.add_header(Header::from_bytes(&b"X-SF-Metal-Ms"[..], format!("{:.2}", t.metal_blend_ms).as_bytes()).unwrap());
                    let _ = req.respond(r);
                }
                Err(e) => {
                    let _ = req.respond(err_resp(400, &format!("{e}")));
                }
            }
        }

        (Method::Post, "/api/swap/image/sample") => {
            let id = qs.get("id").map(|s| s.as_str()).unwrap_or("");
            if let Some(sample) = state.samples.iter().find(|s| s.id == id && s.kind == "target") {
                match std::fs::read(&sample.path)
                    .map_err(anyhow::Error::from)
                    .and_then(|b| swap_image_bytes(&state, &b))
                {
                    Ok((jpeg, t)) => {
                        let mut r = Response::from_data(jpeg);
                        r.add_header(Header::from_bytes(&b"Content-Type"[..], &b"image/jpeg"[..]).unwrap());
                        r.add_header(Header::from_bytes(&b"X-SF-Total-Ms"[..], format!("{:.2}", t.total_ms).as_bytes()).unwrap());
                        r.add_header(Header::from_bytes(&b"X-SF-Det-Ms"[..], format!("{:.2}", t.det_ms).as_bytes()).unwrap());
                        r.add_header(Header::from_bytes(&b"X-SF-Infer-Ms"[..], format!("{:.2}", t.infer_ms).as_bytes()).unwrap());
                        r.add_header(Header::from_bytes(&b"X-SF-Metal-Ms"[..], format!("{:.2}", t.metal_blend_ms).as_bytes()).unwrap());
                        let _ = req.respond(r);
                    }
                    Err(e) => {
                        let _ = req.respond(err_resp(400, &format!("{e}")));
                    }
                }
            } else {
                let _ = req.respond(err_resp(404, "Sample target not found"));
            }
        }

        (Method::Post, "/api/swap/video") => {
            let use_sample = qs.get("sample").map(|v| v == "1" || v == "true").unwrap_or(false);
            let vid_id = state.next_vid_id.fetch_add(1, Ordering::Relaxed);
            let in_path = if use_sample {
                match state.samples.iter().find(|s| s.kind == "video") {
                    Some(s) => s.path.clone(),
                    None => {
                        let _ = req.respond(err_resp(404, "Sample video not found"));
                        return;
                    }
                }
            } else {
                let p = state.temp_dir.join(format!("in_{vid_id}.mp4"));
                match read_body_limit(&mut req, 150 * 1024 * 1024)
                    .and_then(|b| Ok(std::fs::write(&p, b)?))
                {
                    Ok(()) => p,
                    Err(e) => {
                        let _ = req.respond(err_resp(400, &format!("{e}")));
                        return;
                    }
                }
            };

            let bank = match build_pose_bank(&state.sources.lock().unwrap()) {
                Some(b) => b,
                None => {
                    let _ = req.respond(err_resp(400, "No source identity loaded"));
                    return;
                }
            };
            let out_path = state.temp_dir.join(format!("out_{vid_id}.mp4"));
            let t0 = Instant::now();
            let res = {
                let mut guard = state.pipe.lock().unwrap();
                match guard.as_mut() {
                    Some(pipe) => pipe.swap_video_with_bank(&bank, &in_path, &out_path),
                    None => Err(anyhow::anyhow!("Engine is still warming up.")),
                }
            };
            if !use_sample {
                let _ = std::fs::remove_file(&in_path);
            }
            match res {
                Ok(frames) => {
                    let elapsed = t0.elapsed().as_secs_f64();
                    let key = format!("vid_{vid_id}.mp4");
                    state.videos.lock().unwrap().insert(key.clone(), out_path);
                    let _ = req.respond(json_resp(
                        200,
                        &serde_json::json!({
                            "url": format!("/api/video/{key}"),
                            "frames": frames,
                            "fps": (frames as f64 / elapsed.max(1e-6)),
                            "elapsed_s": elapsed,
                        }),
                    ));
                }
                Err(e) => {
                    let _ = req.respond(err_resp(500, &format!("{e}")));
                }
            }
        }

        (Method::Post, "/api/live/start") => {
            let parsed: LiveStartReq = read_body_limit(&mut req, 64 * 1024)
                .ok()
                .and_then(|b| serde_json::from_slice(&b).ok())
                .unwrap_or(LiveStartReq {
                    camera_idx: Some(0),
                    width: Some(1280),
                    height: Some(720),
                    virtual_cam: None,
                });
            if let Some(vc) = parsed.virtual_cam {
                state.virtual_cam_want.store(vc, Ordering::SeqCst);
            }
            match start_live_thread(
                state.clone(),
                parsed.camera_idx.unwrap_or(0),
                parsed.width.unwrap_or(1280),
                parsed.height.unwrap_or(720),
            ) {
                Ok(()) => {
                    let _ = req.respond(json_resp(200, &serde_json::json!({
                        "ok": true,
                        "virtual_cam_active": state.virtual_cam_active.load(Ordering::Relaxed),
                    })));
                }
                Err(e) => {
                    let _ = req.respond(err_resp(400, &format!("{e}")));
                }
            }
        }

        (Method::Post, "/api/live/virtual-cam") => {
            let parsed = read_body_limit(&mut req, 16 * 1024)
                .and_then(|b| Ok(serde_json::from_slice::<VirtualCamReq>(&b)?));
            match parsed {
                Ok(body) => {
                    let avail = cached_vcam_available(&state, true);
                    if body.enabled && !avail {
                        let _ = req.respond(err_resp(
                            400,
                            "OBS Virtual Camera CMIOExtension is not active. Open OBS once and enable Camera Extensions in System Settings.",
                        ));
                    } else {
                        state.virtual_cam_want.store(body.enabled, Ordering::SeqCst);
                        let _ = req.respond(json_resp(200, &serde_json::json!({
                            "ok": true,
                            "enabled": body.enabled,
                            "virtual_cam_available": avail,
                        })));
                    }
                }
                Err(e) => {
                    let _ = req.respond(err_resp(400, &format!("Invalid JSON: {e}")));
                }
            }
        }

        (Method::Post, "/api/live/stop") => {
            stop_live_thread(&state);
            let _ = req.respond(json_resp(200, &serde_json::json!({ "ok": true })));
        }

        (Method::Get, "/api/live/stream") => {
            let stop_flag = state
                .live_stop
                .lock()
                .unwrap()
                .clone()
                .unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
            let my_gen = state.bus.claim_viewer();
            let reader = MjpegReader {
                bus: state.bus.clone(),
                stop: stop_flag,
                my_gen,
                last_seq: 0,
                pending: Vec::new(),
                pos: 0,
            };
            let mut r = Response::new(
                StatusCode(200),
                vec![
                    Header::from_bytes(
                        &b"Content-Type"[..],
                        &b"multipart/x-mixed-replace; boundary=frame"[..],
                    )
                    .unwrap(),
                    Header::from_bytes(&b"Cache-Control"[..], &b"no-store"[..]).unwrap(),
                    Header::from_bytes(&b"Connection"[..], &b"close"[..]).unwrap(),
                ],
                reader,
                None,
                None,
            );
            r.add_header(Header::from_bytes(&b"Access-Control-Allow-Origin"[..], &b"*"[..]).unwrap());
            let _ = req.respond(r);
        }

        (Method::Post, "/api/live/stream/close") => {
            state.bus.close_viewers();
            let _ = req.respond(json_resp(200, &serde_json::json!({ "ok": true })));
        }

        (Method::Get, "/api/kyc/telemetry") => {
            let pose = *state.live_pose.lock().unwrap();
            let running = state.live_running.load(Ordering::Relaxed);
            let _ = req.respond(json_resp(
                200,
                &serde_json::json!({
                    "live_running": running,
                    "pose": pose,
                }),
            ));
        }

        (Method::Post, "/api/kyc/session") => {
            let epoch = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let sid = format!(
                "kyc_{epoch}_{}",
                state.next_kyc_id.fetch_add(1, Ordering::Relaxed)
            );
            // Persist KYC multi-angle capture sessions directly under eval/kyc_sessions/ so they double as reusable eval datasets!
            let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("eval")
                .join("kyc_sessions")
                .join(&sid);
            let _ = std::fs::create_dir_all(&dir);
            let palette: [[u8; 3]; 6] = [
                [255, 10, 10],
                [10, 255, 30],
                [15, 65, 255],
                [0, 245, 255],
                [255, 15, 235],
                [255, 240, 10],
            ];
            let seed = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.subsec_nanos() as usize)
                .unwrap_or(7);
            let mut color_sequence = Vec::with_capacity(5);
            for i in 0..5 {
                color_sequence.push(palette[(seed + i * 2 + (seed % 3)) % palette.len()]);
            }
            {
                let mut map = state.kyc_sessions.lock().unwrap();
                // Keep at most 8 recent sessions in memory
                if map.len() >= 8 {
                    if let Some(oldest) = map.keys().next().cloned() {
                        map.remove(&oldest);
                    }
                }
                map.insert(
                    sid.clone(),
                    KycSession {
                        dir,
                        color_sequence: color_sequence.clone(),
                        neutral_paths: Vec::new(),
                        pose_paths: HashMap::new(),
                        pose_jpegs: HashMap::new(),
                        flash_paths: Vec::new(),
                        timestamps_ms: Vec::new(),
                        flash_timestamps_ms: Vec::new(),
                        started_at: Instant::now(),
                        preview_jpeg: None,
                    },
                );
            }
            let _ = req.respond(json_resp(
                200,
                &serde_json::json!({
                    "session_id": sid,
                    "color_sequence": color_sequence,
                }),
            ));
        }

        (Method::Post, "/api/kyc/capture") => {
            let sid = qs.get("sid").cloned().unwrap_or_default();
            let kind = qs.get("kind").cloned().unwrap_or_else(|| "neutral".into());
            if !state.live_running.load(Ordering::Relaxed) {
                let _ = req.respond(err_resp(409, "Start Live camera first before capturing detection frames."));
                return;
            }
            let seq_before = state.bus.current_seq();
            let jpeg = state
                .bus
                .wait_next(seq_before, Duration::from_millis(700))
                .map(|(_, b)| b)
                .or_else(|| state.bus.latest_snapshot());
            let Some(jpeg) = jpeg else {
                let _ = req.respond(err_resp(503, "No live frame available yet. Wait a moment and retry."));
                return;
            };
            let mut map = state.kyc_sessions.lock().unwrap();
            let Some(sess) = map.get_mut(&sid) else {
                let _ = req.respond(err_resp(404, "Anti-Deepfake session not found or expired"));
                return;
            };
            let ts_ms = sess.started_at.elapsed().as_secs_f64() * 1000.0;
            let idx = if kind == "flash" {
                sess.flash_paths.len()
            } else {
                sess.neutral_paths.len()
            };
            let fname = format!("{kind}_{idx:02}.jpg");
            let fpath = sess.dir.join(&fname);
            if let Err(e) = std::fs::write(&fpath, &jpeg) {
                let _ = req.respond(err_resp(500, &format!("Failed writing detection frame: {e}")));
                return;
            }
            if kind == "flash" {
                sess.flash_paths.push(fpath.to_string_lossy().to_string());
                sess.flash_timestamps_ms.push(ts_ms);
            } else if matches!(kind.as_str(), "center" | "left" | "right" | "up" | "down") {
                let thumb = make_kyc_preview_thumb(&jpeg);
                if kind == "center" || sess.preview_jpeg.is_none() {
                    sess.preview_jpeg = Some(thumb.clone());
                }
                sess.pose_jpegs.insert(kind.clone(), thumb);
                let pstr = fpath.to_string_lossy().to_string();
                sess.pose_paths.insert(kind.clone(), pstr.clone());
                sess.neutral_paths.push(pstr);
            } else {
                if sess.preview_jpeg.is_none() || idx == 1 {
                    sess.preview_jpeg = Some(make_kyc_preview_thumb(&jpeg));
                }
                sess.neutral_paths.push(fpath.to_string_lossy().to_string());
            }
            sess.timestamps_ms.push(ts_ms);
            let count = sess.neutral_paths.len() + sess.flash_paths.len();
            let _ = req.respond(json_resp(
                200,
                &serde_json::json!({
                    "ok": true,
                    "kind": kind,
                    "count": count,
                    "timestamp_ms": ts_ms,
                }),
            ));
        }

        (Method::Post, "/api/kyc/evaluate") => {
            let body = match read_body_limit(&mut req, 2 * 1024 * 1024) {
                Ok(b) => b,
                Err(e) => {
                    let _ = req.respond(err_resp(400, &format!("{e}")));
                    return;
                }
            };
            let eval_req: KycEvalReq = match serde_json::from_slice(&body) {
                Ok(v) => v,
                Err(e) => {
                    let _ = req.respond(err_resp(400, &format!("Invalid JSON: {e}")));
                    return;
                }
            };
            let ref_jpeg = {
                let srcs = state.sources.lock().unwrap();
                srcs.first().map(|s| s.full_jpeg.clone())
            };
            let Some(ref_jpeg) = ref_jpeg else {
                let _ = req.respond(err_resp(400, "Load an Active Identity first."));
                return;
            };
            let (dir, neutral_paths, pose_paths, flash_paths, color_seq, timestamps_ms, flash_timestamps_ms) = {
                let map = state.kyc_sessions.lock().unwrap();
                let Some(sess) = map.get(&eval_req.session_id) else {
                    let _ = req.respond(err_resp(404, "Anti-Deepfake session not found"));
                    return;
                };
                (
                    sess.dir.clone(),
                    sess.neutral_paths.clone(),
                    sess.pose_paths.clone(),
                    sess.flash_paths.clone(),
                    sess.color_sequence.clone(),
                    sess.timestamps_ms.clone(),
                    sess.flash_timestamps_ms.clone(),
                )
            };
            let ref_path = dir.join("ref.jpg");
            if let Err(e) = std::fs::write(&ref_path, &ref_jpeg) {
                let _ = req.respond(err_resp(500, &format!("Failed writing ref image: {e}")));
                return;
            }
            let mode = eval_req.mode.unwrap_or_else(|| {
                if flash_paths.len() >= 3 { "full".into() } else { "quick".into() }
            });
            let worker_req = serde_json::json!({
                "mode": mode,
                "ref_path": ref_path.to_string_lossy(),
                "neutral_paths": neutral_paths,
                "pose_paths": pose_paths,
                "flash_paths": flash_paths,
                "color_sequence": color_seq,
                "timestamps_ms": timestamps_ms,
                "flash_timestamps_ms": flash_timestamps_ms,
                "client_signals": eval_req.client_signals.unwrap_or_else(|| serde_json::json!({})),
            });
            // Close any active MJPEG stream viewer before heavy KYC evaluation so
            // WKWebView never retains an orphaned multipart socket while on the Verdict screen.
            state.bus.close_viewers();
            match run_kyc_eval(&state, &worker_req) {
                Ok(mut val) => {
                    if let Some(obj) = val.as_object_mut() {
                        obj.insert(
                            "preview_url".into(),
                            serde_json::json!(format!("/api/kyc/preview/{}", eval_req.session_id)),
                        );
                        let mut pose_urls = serde_json::Map::new();
                        for pk in pose_paths.keys() {
                            pose_urls.insert(
                                pk.clone(),
                                serde_json::json!(format!("/api/kyc/preview/{}/{pk}", eval_req.session_id)),
                            );
                        }
                        if !pose_urls.is_empty() {
                            obj.insert("pose_preview_urls".into(), serde_json::Value::Object(pose_urls));
                        }
                    }
                    let _ = req.respond(json_resp(200, &val));
                }
                Err(e) => {
                    let _ = req.respond(err_resp(500, &format!("{e}")));
                }
            }
        }

        (Method::Post, "/api/kyc/quick") => {
            if !state.live_running.load(Ordering::Relaxed) {
                let _ = req.respond(err_resp(409, "Start Live camera first before running Quick Detection Check."));
                return;
            }
            let ref_jpeg = {
                let srcs = state.sources.lock().unwrap();
                srcs.first().map(|s| s.full_jpeg.clone())
            };
            let Some(ref_jpeg) = ref_jpeg else {
                let _ = req.respond(err_resp(400, "Load an Active Identity first."));
                return;
            };
            let sid = format!("kyc_{}", state.next_kyc_id.fetch_add(1, Ordering::Relaxed));
            let dir = state.temp_dir.join("kyc").join(&sid);
            let _ = std::fs::create_dir_all(&dir);
            let ref_path = dir.join("ref.jpg");
            let _ = std::fs::write(&ref_path, &ref_jpeg);

            let t0 = Instant::now();
            let mut neutral_paths = Vec::new();
            let mut timestamps_ms = Vec::new();
            let mut preview_jpeg: Option<Vec<u8>> = None;
            for i in 0..3 {
                if i > 0 {
                    std::thread::sleep(Duration::from_millis(140));
                }
                let seq = state.bus.current_seq();
                let frame = state
                    .bus
                    .wait_next(seq, Duration::from_millis(700))
                    .map(|(_, b)| b)
                    .or_else(|| state.bus.latest_snapshot())
                    .or_else(|| state.grab_live_jpeg());
                if let Some(jpeg) = frame {
                    let fp = dir.join(format!("quick_{i:02}.jpg"));
                    if std::fs::write(&fp, &jpeg).is_ok() {
                        if i == 1 || preview_jpeg.is_none() {
                            preview_jpeg = Some(jpeg);
                        }
                        neutral_paths.push(fp.to_string_lossy().to_string());
                        timestamps_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                    }
                }
            }
            if neutral_paths.is_empty() {
                let _ = req.respond(err_resp(503, "No live frames captured from active stream."));
                return;
            }
            {
                let mut map = state.kyc_sessions.lock().unwrap();
                map.insert(
                    sid.clone(),
                    KycSession {
                        dir: dir.clone(),
                        color_sequence: Vec::new(),
                        neutral_paths: neutral_paths.clone(),
                        pose_paths: HashMap::new(),
                        pose_jpegs: HashMap::new(),
                        flash_paths: Vec::new(),
                        timestamps_ms: timestamps_ms.clone(),
                        flash_timestamps_ms: Vec::new(),
                        started_at: t0,
                        preview_jpeg,
                    },
                );
            }
            let worker_req = serde_json::json!({
                "mode": "quick",
                "ref_path": ref_path.to_string_lossy(),
                "neutral_paths": neutral_paths,
                "flash_paths": [],
                "color_sequence": [],
                "timestamps_ms": timestamps_ms,
                "client_signals": {
                    "device_label": "Silicon-Face Native AVFoundation",
                    "fps": *state.live_fps.lock().unwrap(),
                    "get_user_media_hooked": false,
                    "webdriver_detected": false,
                },
            });
            // Close any active MJPEG stream viewer before heavy KYC evaluation so
            // WKWebView never retains an orphaned multipart socket while on the Verdict screen.
            state.bus.close_viewers();
            match run_kyc_eval(&state, &worker_req) {
                Ok(mut val) => {
                    if let Some(obj) = val.as_object_mut() {
                        obj.insert(
                            "preview_url".into(),
                            serde_json::json!(format!("/api/kyc/preview/{sid}")),
                        );
                    }
                    let _ = req.respond(json_resp(200, &val));
                }
                Err(e) => {
                    let _ = req.respond(err_resp(500, &format!("{e}")));
                }
            }
        }

        (Method::Post, "/api/kyc/photo") => {
            let bytes = match read_body_limit(&mut req, 30 * 1024 * 1024) {
                Ok(b) => b,
                Err(e) => {
                    let _ = req.respond(err_resp(400, &format!("{e}")));
                    return;
                }
            };
            let ref_jpeg = {
                let srcs = state.sources.lock().unwrap();
                srcs.first().map(|s| s.full_jpeg.clone())
            };
            let Some(ref_jpeg) = ref_jpeg else {
                let _ = req.respond(err_resp(400, "Load an Active Identity first."));
                return;
            };
            let sid = format!("kyc_{}", state.next_kyc_id.fetch_add(1, Ordering::Relaxed));
            let dir = state.temp_dir.join("kyc").join(&sid);
            let _ = std::fs::create_dir_all(&dir);
            let ref_path = dir.join("ref.jpg");
            let selfie_path = dir.join("photo.jpg");
            let _ = std::fs::write(&ref_path, &ref_jpeg);
            // Re-encode uploaded photo to clean JPEG for preview + OpenCV safety
            let selfie_jpeg = match image::load_from_memory(&bytes) {
                Ok(im) => {
                    let rgb = im.to_rgb8();
                    encode_rgb_jpeg(rgb.as_raw(), rgb.width(), rgb.height(), 92).unwrap_or(bytes)
                }
                Err(_) => bytes,
            };
            let _ = std::fs::write(&selfie_path, &selfie_jpeg);
            {
                let mut map = state.kyc_sessions.lock().unwrap();
                map.insert(
                    sid.clone(),
                    KycSession {
                        dir: dir.clone(),
                        color_sequence: Vec::new(),
                        neutral_paths: vec![selfie_path.to_string_lossy().to_string()],
                        pose_paths: HashMap::new(),
                        pose_jpegs: HashMap::new(),
                        flash_paths: Vec::new(),
                        timestamps_ms: vec![0.0],
                        flash_timestamps_ms: Vec::new(),
                        started_at: Instant::now(),
                        preview_jpeg: Some(selfie_jpeg),
                    },
                );
            }
            let worker_req = serde_json::json!({
                "mode": "photo",
                "ref_path": ref_path.to_string_lossy(),
                "neutral_paths": [selfie_path.to_string_lossy()],
                "flash_paths": [],
                "color_sequence": [],
                "timestamps_ms": [0.0],
                "client_signals": {},
            });
            // Close any active MJPEG stream viewer before heavy KYC evaluation so
            // WKWebView never retains an orphaned multipart socket while on the Verdict screen.
            state.bus.close_viewers();
            match run_kyc_eval(&state, &worker_req) {
                Ok(mut val) => {
                    if let Some(obj) = val.as_object_mut() {
                        obj.insert(
                            "preview_url".into(),
                            serde_json::json!(format!("/api/kyc/preview/{sid}")),
                        );
                    }
                    let _ = req.respond(json_resp(200, &val));
                }
                Err(e) => {
                    let _ = req.respond(err_resp(500, &format!("{e}")));
                }
            }
        }

        (Method::Get, "/api/samples") => {
            let sources: Vec<_> = state
                .samples
                .iter()
                .filter(|s| s.kind == "source")
                .map(|s| serde_json::json!({ "id": s.id, "name": s.name, "url": format!("/api/samples/{}", s.id) }))
                .collect();
            let targets: Vec<_> = state
                .samples
                .iter()
                .filter(|s| s.kind == "target")
                .map(|s| serde_json::json!({ "id": s.id, "name": s.name, "url": format!("/api/samples/{}", s.id) }))
                .collect();
            let video = state
                .samples
                .iter()
                .find(|s| s.kind == "video")
                .map(|s| serde_json::json!({ "id": s.id, "name": s.name, "url": format!("/api/samples/{}", s.id) }));
            let _ = req.respond(json_resp(
                200,
                &serde_json::json!({ "sources": sources, "targets": targets, "video": video }),
            ));
        }

        // ---- Guided Face Capture Studio APIs ----
        (Method::Get, "/api/capture/state") => {
            let dto = state.capture.snapshot_state();
            let _ = req.respond(json_resp(200, &dto));
        }

        (Method::Post, "/api/capture/preview/start") => {
            let parsed: LiveStartReq = read_body_limit(&mut req, 64 * 1024)
                .ok()
                .and_then(|b| serde_json::from_slice(&b).ok())
                .unwrap_or(LiveStartReq {
                    camera_idx: Some(0),
                    width: Some(1280),
                    height: Some(720),
                    virtual_cam: None,
                });
            match start_capture_preview_thread(
                state.clone(),
                parsed.camera_idx.unwrap_or(0),
                parsed.width.unwrap_or(1280),
                parsed.height.unwrap_or(720),
            ) {
                Ok(()) => {
                    let _ = req.respond(json_resp(200, &state.capture.snapshot_state()));
                }
                Err(e) => {
                    let _ = req.respond(err_resp(400, &format!("{e}")));
                }
            }
        }

        (Method::Post, "/api/capture/preview/stop") => {
            stop_capture_preview_thread(&state);
            let _ = req.respond(json_resp(200, &state.capture.snapshot_state()));
        }

        (Method::Get, "/api/capture/stream") => {
            let stop_flag = state
                .capture
                .preview_stop
                .lock()
                .unwrap()
                .clone()
                .unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
            let my_gen = state.capture.bus.claim_viewer();
            let reader = MjpegReader {
                bus: state.capture.bus.clone(),
                stop: stop_flag,
                my_gen,
                last_seq: 0,
                pending: Vec::new(),
                pos: 0,
            };
            let mut r = Response::new(
                StatusCode(200),
                vec![
                    Header::from_bytes(
                        &b"Content-Type"[..],
                        &b"multipart/x-mixed-replace; boundary=frame"[..],
                    )
                    .unwrap(),
                    Header::from_bytes(&b"Cache-Control"[..], &b"no-store"[..]).unwrap(),
                    Header::from_bytes(&b"Connection"[..], &b"close"[..]).unwrap(),
                ],
                reader,
                None,
                None,
            );
            r.add_header(Header::from_bytes(&b"Access-Control-Allow-Origin"[..], &b"*"[..]).unwrap());
            let _ = req.respond(r);
        }

        (Method::Post, "/api/capture/record/start") => {
            if !state.capture.preview_running.load(Ordering::Relaxed) {
                let _ = req.respond(err_resp(400, "Start camera preview before recording"));
                return;
            }
            let (w, h) = *state.capture.frame_dims.lock().unwrap();
            match ActiveRecording::start(w, h) {
                Ok(rec) => {
                    *state.capture.last_completed_session_id.lock().unwrap() = None;
                    *state.capture.recording.lock().unwrap() = Some(rec);
                    let _ = req.respond(json_resp(200, &state.capture.snapshot_state()));
                }
                Err(e) => {
                    let _ = req.respond(err_resp(500, &format!("{e}")));
                }
            }
        }

        (Method::Post, "/api/capture/record/skip") => {
            let mut auto_finished: Option<ActiveRecording> = None;
            {
                let mut g = state.capture.recording.lock().unwrap();
                if let Some(rec) = g.as_mut() {
                    rec.skip_current_step();
                    if rec.all_steps_done {
                        auto_finished = g.take();
                    }
                }
            }
            if let Some(rec) = auto_finished {
                if let Ok(m) = rec.finalize() {
                    *state.capture.last_completed_session_id.lock().unwrap() = Some(m.session_id);
                }
            }
            let _ = req.respond(json_resp(200, &state.capture.snapshot_state()));
        }

        (Method::Post, "/api/capture/record/retake") => {
            let step_param = qs.get("step").and_then(|s| s.parse::<usize>().ok());
            {
                let mut g = state.capture.recording.lock().unwrap();
                if let Some(rec) = g.as_mut() {
                    let target_idx = step_param.unwrap_or(rec.current_step_idx);
                    rec.retake_step(target_idx);
                }
            }
            let _ = req.respond(json_resp(200, &state.capture.snapshot_state()));
        }

        (Method::Post, "/api/capture/record/stop") => {
            let taken = state.capture.recording.lock().unwrap().take();
            match taken {
                Some(rec) => match rec.finalize() {
                    Ok(manifest) => {
                        *state.capture.last_completed_session_id.lock().unwrap() =
                            Some(manifest.session_id.clone());
                        let _ = req.respond(json_resp(200, &manifest));
                    }
                    Err(e) => {
                        let _ = req.respond(err_resp(500, &format!("{e}")));
                    }
                },
                None => {
                    let _ = req.respond(err_resp(400, "No active recording to stop"));
                }
            }
        }

        (Method::Post, "/api/capture/import-video") => {
            let use_sample = qs.get("sample").map(|v| v == "1" || v == "true").unwrap_or(false);
            let label = qs
                .get("name")
                .cloned()
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| if use_sample { "Sample Face Video".into() } else { "Imported Video".into() });

            let vid_id = state.next_vid_id.fetch_add(1, Ordering::Relaxed);
            let (in_path, cleanup) = if use_sample {
                match state.samples.iter().find(|s| s.kind == "video") {
                    Some(s) => (s.path.clone(), false),
                    None => {
                        let _ = req.respond(err_resp(404, "Sample video not found"));
                        return;
                    }
                }
            } else {
                let p = state.temp_dir.join(format!("cap_imp_{vid_id}.mp4"));
                match read_body_limit(&mut req, 200 * 1024 * 1024)
                    .and_then(|b| Ok(std::fs::write(&p, b)?))
                {
                    Ok(()) => (p, true),
                    Err(e) => {
                        let _ = req.respond(err_resp(400, &format!("{e}")));
                        return;
                    }
                }
            };

            let res = {
                let mut guard = state.pipe.lock().unwrap();
                match guard.as_mut() {
                    Some(pipe) => capture::import_and_analyze_video(pipe, &in_path, &label),
                    None => Err(anyhow::anyhow!("Engine is still warming up.")),
                }
            };
            if cleanup {
                let _ = std::fs::remove_file(&in_path);
            }
            match res {
                Ok(manifest) => {
                    *state.capture.last_completed_session_id.lock().unwrap() =
                        Some(manifest.session_id.clone());
                    let _ = req.respond(json_resp(200, &manifest));
                }
                Err(e) => {
                    let _ = req.respond(err_resp(400, &format!("{e}")));
                }
            }
        }

        (Method::Get, "/api/capture/sessions") => {
            let sessions = capture::list_sessions();
            let _ = req.respond(json_resp(200, &serde_json::json!({ "sessions": sessions })));
        }

        _ => {
            // Dynamic routes: /api/source/<idx>/thumb, DELETE /api/source/<idx>, /api/samples/<id>, /api/video/<key>
            if method == Method::Get && path.starts_with("/api/source/") && path.ends_with("/thumb") {
                let mid = &path["/api/source/".len()..path.len() - "/thumb".len()];
                if let Ok(idx) = mid.parse::<usize>() {
                    if let Some(s) = state.sources.lock().unwrap().get(idx) {
                        let mut r = Response::from_data(s.thumb_jpeg.clone());
                        r.add_header(Header::from_bytes(&b"Content-Type"[..], &b"image/jpeg"[..]).unwrap());
                        let _ = req.respond(r);
                        return;
                    }
                }
                let _ = req.respond(err_resp(404, "Source thumb not found"));
                return;
            }

            if method == Method::Delete && path.starts_with("/api/source/") {
                let id_str = &path["/api/source/".len()..];
                if let Ok(idx) = id_str.parse::<usize>() {
                    let mut srcs = state.sources.lock().unwrap();
                    if idx < srcs.len() {
                        srcs.remove(idx);
                        let views: Vec<_> = srcs
                            .iter()
                            .enumerate()
                            .map(|(i, s)| SourceViewDto {
                                idx: i,
                                name: s.name.clone(),
                                yaw: s.entry.yaw,
                                pitch: s.entry.pitch,
                            })
                            .collect();
                        let _ = req.respond(json_resp(200, &serde_json::json!({ "source_views": views })));
                        return;
                    }
                }
                let _ = req.respond(err_resp(404, "Source index not found"));
                return;
            }

            if method == Method::Get && path.starts_with("/api/samples/") {
                let id = &path["/api/samples/".len()..];
                if let Some(sample) = state.samples.iter().find(|s| s.id == id) {
                    if let Ok(bytes) = std::fs::read(&sample.path) {
                        let ct = content_type_for_path(&sample.path);
                        let mut r = Response::from_data(bytes);
                        r.add_header(Header::from_bytes(&b"Content-Type"[..], ct.as_bytes()).unwrap());
                        let _ = req.respond(r);
                        return;
                    }
                }
                let _ = req.respond(err_resp(404, "Sample not found"));
                return;
            }

            if method == Method::Get && path.starts_with("/api/kyc/preview/") {
                let rest = &path["/api/kyc/preview/".len()..];
                let parts: Vec<&str> = rest.split('/').collect();
                let preview = if parts.len() == 2 {
                    state
                        .kyc_sessions
                        .lock()
                        .unwrap()
                        .get(parts[0])
                        .and_then(|s| s.pose_jpegs.get(parts[1]).cloned())
                } else {
                    state
                        .kyc_sessions
                        .lock()
                        .unwrap()
                        .get(rest)
                        .and_then(|s| s.preview_jpeg.clone())
                };
                if let Some(jpeg) = preview {
                    let mut r = Response::from_data(jpeg);
                    r.add_header(Header::from_bytes(&b"Content-Type"[..], &b"image/jpeg"[..]).unwrap());
                    r.add_header(Header::from_bytes(&b"Cache-Control"[..], &b"no-store"[..]).unwrap());
                    let _ = req.respond(r);
                    return;
                }
                let _ = req.respond(err_resp(404, "Anti-Deepfake preview not found"));
                return;
            }

            if method == Method::Get && path.starts_with("/api/video/") {
                let key = &path["/api/video/".len()..];
                if let Some(p) = state.videos.lock().unwrap().get(key).cloned() {
                    if let Ok(bytes) = std::fs::read(&p) {
                        serve_mp4_with_range(req, bytes);
                        return;
                    }
                }
                let _ = req.respond(err_resp(404, "Video not found"));
                return;
            }

            if path.starts_with("/api/capture/sessions/") {
                let rest = &path["/api/capture/sessions/".len()..];
                let parts: Vec<&str> = rest.split('/').collect();
                if parts.len() == 1 && capture::is_safe_token(parts[0]) {
                    if method == Method::Get {
                        match capture::load_manifest(parts[0]) {
                            Ok(m) => {
                                let _ = req.respond(json_resp(200, &m));
                            }
                            Err(e) => {
                                let _ = req.respond(err_resp(404, &format!("{e}")));
                            }
                        }
                        return;
                    }
                    if method == Method::Delete {
                        match capture::delete_session(parts[0]) {
                            Ok(()) => {
                                let _ = req.respond(json_resp(200, &serde_json::json!({ "ok": true })));
                            }
                            Err(e) => {
                                let _ = req.respond(err_resp(400, &format!("{e}")));
                            }
                        }
                        return;
                    }
                } else if parts.len() == 2 && parts[1] == "video" && method == Method::Get && capture::is_safe_token(parts[0]) {
                    let vp = capture::captures_root_dir().join(parts[0]).join("raw_capture.mp4");
                    if let Ok(bytes) = std::fs::read(&vp) {
                        serve_mp4_with_range(req, bytes);
                        return;
                    }
                    let _ = req.respond(err_resp(404, "Capture video not found"));
                    return;
                } else if parts.len() == 2 && parts[1] == "load-posebank" && method == Method::Post && capture::is_safe_token(parts[0]) {
                    match capture::load_manifest(parts[0]) {
                        Ok(manifest) => {
                            let frames_dir = capture::captures_root_dir().join(parts[0]).join("frames");
                            let mut loaded = 0_usize;
                            let mut first = true;
                            // Load up to 12 diverse sharpest frames into PoseBank
                            let step = (manifest.curated_frames.len() / 12).max(1);
                            for meta in manifest.curated_frames.iter().step_by(step).take(12) {
                                let fp = frames_dir.join(&meta.filename);
                                if let Ok(bytes) = std::fs::read(&fp) {
                                    if load_source_from_bytes(&state, &bytes, meta.filename.clone(), !first).is_ok() {
                                        first = false;
                                        loaded += 1;
                                    }
                                }
                            }
                            if loaded == 0 {
                                let _ = req.respond(err_resp(400, "No usable face frames found in capture session"));
                            } else {
                                let views: Vec<_> = state
                                    .sources
                                    .lock()
                                    .unwrap()
                                    .iter()
                                    .enumerate()
                                    .map(|(idx, s)| SourceViewDto {
                                        idx,
                                        name: s.name.clone(),
                                        yaw: s.entry.yaw,
                                        pitch: s.entry.pitch,
                                    })
                                    .collect();
                                let _ = req.respond(json_resp(200, &serde_json::json!({ "loaded": loaded, "source_views": views })));
                            }
                        }
                        Err(e) => {
                            let _ = req.respond(err_resp(404, &format!("{e}")));
                        }
                    }
                    return;
                } else if parts.len() == 3 && parts[1] == "frame" && method == Method::Get && capture::is_safe_token(parts[0]) && capture::is_safe_token(parts[2]) {
                    let fp = capture::captures_root_dir()
                        .join(parts[0])
                        .join("frames")
                        .join(parts[2]);
                    if let Ok(bytes) = std::fs::read(&fp) {
                        let mut r = Response::from_data(bytes);
                        r.add_header(Header::from_bytes(&b"Content-Type"[..], &b"image/jpeg"[..]).unwrap());
                        let _ = req.respond(r);
                        return;
                    }
                    let _ = req.respond(err_resp(404, "Curated frame not found"));
                    return;
                }
            }

            serve_static(req, &state.ui_dist_dir, path);
        }
    }
}

fn init_app_state(mut pipe: FaceSwapPipeline, initial_source: Option<&Path>) -> Result<Arc<AppState>> {
    let ui_dist_dir = PipelineConfig::resolve_ui_dist_dir();
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let temp_dir = PathBuf::from(&home).join(".cache/silicon-face/server_tmp");
    std::fs::create_dir_all(&temp_dir)?;

    pipe.warmup();
    let samples = discover_samples();
    let cached_meta = CachedPipeMeta::from_pipeline(&pipe);
    let cameras = list_cameras();
    let state = Arc::new(AppState {
        pipe: Mutex::new(Some(pipe)),
        boot: Mutex::new(BootProgress::ready()),
        cached_meta: Mutex::new(cached_meta),
        cameras,
        sources: Mutex::new(Vec::new()),
        last_timings: Mutex::new(None),
        live_pose: Mutex::new(LivePoseTelemetry::default()),
        live_running: Arc::new(AtomicBool::new(false)),
        live_stop: Mutex::new(None),
        active_camera: Mutex::new(None),
        live_fps: Mutex::new(0.0),
        live_mirror: Arc::new(AtomicBool::new(true)),
        virtual_cam_want: Arc::new(AtomicBool::new(false)),
        virtual_cam_active: Arc::new(AtomicBool::new(false)),
        vcam_avail_cache: Mutex::new((Instant::now(), is_virtual_camera_available())),
        direct_frame: Arc::new(Mutex::new(DirectFrameSlot::new())),
        capture_direct_frame: Arc::new(Mutex::new(DirectFrameSlot::new())),
        reenact_direct_frame: Arc::new(Mutex::new(DirectFrameSlot::new())),
        lp_engine: Mutex::new(None),
        reenact_settings: Mutex::new(ReenactSettings::default()),
        reenact_running: Arc::new(AtomicBool::new(false)),
        reenact_stop: Mutex::new(None),
        reenact_fps: Mutex::new(0.0),
        reenact_last_timings: Mutex::new(None),
        reenact_info: Mutex::new(None),
        reenact_source_sig: Mutex::new(None),
        reenact_view_count: AtomicUsize::new(0),
        reenact_room_plate: Mutex::new(None),
        reenact_capture_plate_req: Arc::new(AtomicBool::new(false)),
        reenact_has_room_plate: Arc::new(AtomicBool::new(false)),
        bus: Arc::new(LiveFrameBus::new()),
        capture: Arc::new(CaptureRuntime::new()),
        samples,
        videos: Mutex::new(HashMap::new()),
        next_vid_id: AtomicU64::new(1),
        kyc_worker: Mutex::new(None),
        kyc_sessions: Mutex::new(HashMap::new()),
        next_kyc_id: AtomicU64::new(1),
        ui_dist_dir,
        temp_dir,
    });

    if let Some(src_p) = initial_source {
        if let Ok(bytes) = std::fs::read(src_p) {
            let name = src_p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("source.jpg")
                .to_string();
            let _ = load_source_from_bytes(&state, &bytes, name, false);
        }
    } else if let Some(first_src) = state.samples.iter().find(|s| s.kind == "source").map(|s| (s.id.clone(), s.name.clone(), s.path.clone())) {
        if let Ok(bytes) = std::fs::read(&first_src.2) {
            if load_source_from_bytes(&state, &bytes, first_src.1, false).is_ok() {
                let _ = append_sample_posebank(&state, &first_src.0);
            }
        }
    }
    Ok(state)
}

fn init_loading_app_state(cfg: &PipelineConfig) -> Result<Arc<AppState>> {
    let ui_dist_dir = PipelineConfig::resolve_ui_dist_dir();
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let temp_dir = PathBuf::from(&home).join(".cache/silicon-face/server_tmp");
    std::fs::create_dir_all(&temp_dir)?;

    let samples = discover_samples();
    let cached_meta = CachedPipeMeta::loading(cfg);
    let cameras = list_cameras();
    Ok(Arc::new(AppState {
        pipe: Mutex::new(None),
        boot: Mutex::new(BootProgress::loading("Initializing Apple Silicon Metal & CoreML…", 12)),
        cached_meta: Mutex::new(cached_meta),
        cameras,
        sources: Mutex::new(Vec::new()),
        last_timings: Mutex::new(None),
        live_pose: Mutex::new(LivePoseTelemetry::default()),
        live_running: Arc::new(AtomicBool::new(false)),
        live_stop: Mutex::new(None),
        active_camera: Mutex::new(None),
        live_fps: Mutex::new(0.0),
        live_mirror: Arc::new(AtomicBool::new(true)),
        virtual_cam_want: Arc::new(AtomicBool::new(false)),
        virtual_cam_active: Arc::new(AtomicBool::new(false)),
        vcam_avail_cache: Mutex::new((Instant::now(), is_virtual_camera_available())),
        direct_frame: Arc::new(Mutex::new(DirectFrameSlot::new())),
        capture_direct_frame: Arc::new(Mutex::new(DirectFrameSlot::new())),
        reenact_direct_frame: Arc::new(Mutex::new(DirectFrameSlot::new())),
        lp_engine: Mutex::new(None),
        reenact_settings: Mutex::new(ReenactSettings::default()),
        reenact_running: Arc::new(AtomicBool::new(false)),
        reenact_stop: Mutex::new(None),
        reenact_fps: Mutex::new(0.0),
        reenact_last_timings: Mutex::new(None),
        reenact_info: Mutex::new(None),
        reenact_source_sig: Mutex::new(None),
        reenact_view_count: AtomicUsize::new(0),
        reenact_room_plate: Mutex::new(None),
        reenact_capture_plate_req: Arc::new(AtomicBool::new(false)),
        reenact_has_room_plate: Arc::new(AtomicBool::new(false)),
        bus: Arc::new(LiveFrameBus::new()),
        capture: Arc::new(CaptureRuntime::new()),
        samples,
        videos: Mutex::new(HashMap::new()),
        next_vid_id: AtomicU64::new(1),
        kyc_worker: Mutex::new(None),
        kyc_sessions: Mutex::new(HashMap::new()),
        next_kyc_id: AtomicU64::new(1),
        ui_dist_dir,
        temp_dir,
    }))
}

pub fn run_server(pipe: FaceSwapPipeline, host: &str, port: u16, initial_source: Option<&Path>) -> Result<()> {
    let state = init_app_state(pipe, initial_source)?;
    let addr = format!("{host}:{port}");
    let server = Server::http(&addr)
        .map_err(|e| anyhow::anyhow!("Failed to bind HTTP server on {addr}: {e}"))?;
    println!("[silicon-face] Studio UI server listening on http://{addr}");

    for req in server.incoming_requests() {
        let st = state.clone();
        std::thread::spawn(move || handle_request(req, st));
    }
    Ok(())
}

/// Launch the legacy WKWebView desktop app (superseded by native Rust GPUI in `src/gui/`).
#[allow(dead_code)]
pub fn run_desktop_app(cfg: PipelineConfig, port: u16, initial_source: Option<&Path>) -> Result<()> {
    let state = init_loading_app_state(&cfg)?;
    let addr = format!("127.0.0.1:{port}");
    let server = Server::http(&addr)
        .map_err(|e| anyhow::anyhow!("Failed to bind local desktop server on {addr}: {e}"))?;
    let actual_port = server
        .server_addr()
        .to_ip()
        .map(|a| a.port())
        .unwrap_or(port);

    let bg_state = state.clone();
    std::thread::spawn(move || {
        for req in server.incoming_requests() {
            let st = bg_state.clone();
            std::thread::spawn(move || handle_request(req, st));
        }
    });

    // Background engine boot + 5-angle Pose Bank + 1-frame CoreML JIT warmup
    let boot_state = state.clone();
    let initial_source_owned = initial_source.map(|p| p.to_path_buf());
    std::thread::spawn(move || {
        set_boot_progress(&boot_state, "loading", "Compiling Metal shaders & CoreML models…", 28, None);
        match FaceSwapPipeline::new(cfg) {
            Ok(mut pipe) => {
                set_boot_progress(&boot_state, "loading", "Warming up Apple Silicon GPU & Neural Engine…", 68, None);
                pipe.warmup();

                set_boot_progress(&boot_state, "loading", "Loading 5-angle Pose Bank…", 86, None);
                if let Some(src_p) = initial_source_owned.as_deref() {
                    if let Ok(bytes) = std::fs::read(src_p) {
                        let name = src_p
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("source.jpg")
                            .to_string();
                        let _ = load_source_with_pipe(&boot_state, &mut pipe, &bytes, name, false);
                    }
                } else if let Some(first_src) = boot_state
                    .samples
                    .iter()
                    .find(|s| s.kind == "source")
                    .map(|s| (s.id.clone(), s.name.clone(), s.path.clone()))
                {
                    if let Ok(bytes) = std::fs::read(&first_src.2) {
                        if load_source_with_pipe(&boot_state, &mut pipe, &bytes, first_src.1, false).is_ok() {
                            let _ = append_sample_posebank_with_pipe(&boot_state, &mut pipe, &first_src.0);
                        }
                    }
                }

                let meta = CachedPipeMeta::from_pipeline(&pipe);
                *boot_state.cached_meta.lock().unwrap() = meta;
                *boot_state.pipe.lock().unwrap() = Some(pipe);
                set_boot_progress(&boot_state, "ready", "Engine ready", 100, None);
            }
            Err(e) => {
                eprintln!("[silicon-face] Async engine boot failed: {e:#}");
                set_boot_progress(
                    &boot_state,
                    "error",
                    "Engine failed to initialize",
                    100,
                    Some(format!("{e:#}")),
                );
            }
        }
    });

    let url = format!("http://127.0.0.1:{actual_port}/");
    eprintln!("[silicon-face] Launching native macOS desktop app -> {url}");
    let res = crate::metal::run_webview_app(&url, "Silicon-Face Studio", 1360, 860);
    stop_capture_preview_thread(&state);
    stop_reenact_live_thread(&state);
    stop_live_thread(&state);
    res
}

// ============================================================================
// Direct In-Process Facade for Native Rust GPUI Desktop Studio (Zero HTTP/WebKit)
// ============================================================================

impl AppState {
    /// Boot the Rust + Metal + CoreML engine asynchronously in the background so the native
    /// GPUI desktop window appears in <150ms with live boot progress telemetry.
    pub(crate) fn spawn_desktop_engine(
        cfg: PipelineConfig,
        initial_source: Option<&Path>,
    ) -> Result<Arc<AppState>> {
        let state = init_loading_app_state(&cfg)?;
        let boot_state = state.clone();
        let initial_source_owned = initial_source.map(|p| p.to_path_buf());
        std::thread::spawn(move || {
            set_boot_progress(
                &boot_state,
                "loading",
                "Compiling Metal shaders & CoreML models…",
                28,
                None,
            );
            match FaceSwapPipeline::new(cfg) {
                Ok(mut pipe) => {
                    set_boot_progress(
                        &boot_state,
                        "loading",
                        "Warming up Apple Silicon GPU & Neural Engine…",
                        68,
                        None,
                    );
                    pipe.warmup();

                    set_boot_progress(&boot_state, "loading", "Loading 5-angle Pose Bank…", 86, None);
                    if let Some(src_p) = initial_source_owned.as_deref() {
                        if let Ok(bytes) = std::fs::read(src_p) {
                            let name = src_p
                                .file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or("source.jpg")
                                .to_string();
                            let _ = load_source_with_pipe(&boot_state, &mut pipe, &bytes, name, false);
                        }
                    } else if let Some(first_src) = boot_state
                        .samples
                        .iter()
                        .find(|s| s.kind == "source")
                        .map(|s| (s.id.clone(), s.name.clone(), s.path.clone()))
                    {
                        if let Ok(bytes) = std::fs::read(&first_src.2) {
                            if load_source_with_pipe(&boot_state, &mut pipe, &bytes, first_src.1, false)
                                .is_ok()
                            {
                                let _ = append_sample_posebank_with_pipe(
                                    &boot_state,
                                    &mut pipe,
                                    &first_src.0,
                                );
                            }
                        }
                    }

                    let meta = CachedPipeMeta::from_pipeline(&pipe);
                    *boot_state.cached_meta.lock().unwrap() = meta;
                    *boot_state.pipe.lock().unwrap() = Some(pipe);
                    set_boot_progress(&boot_state, "ready", "Engine ready", 100, None);
                }
                Err(e) => {
                    eprintln!("[silicon-face] Async engine boot failed: {e:#}");
                    set_boot_progress(
                        &boot_state,
                        "error",
                        "Engine failed to initialize",
                        100,
                        Some(format!("{e:#}")),
                    );
                }
            }
        });
        Ok(state)
    }

    /// Lock-free status snapshot (<0.05 ms, never contends with live Metal/CoreML mutex).
    pub(crate) fn snapshot_status(&self) -> StatusDto {
        let boot = self.boot.lock().unwrap().clone();
        let meta = self.cached_meta.lock().unwrap().clone();
        let source_views: Vec<SourceViewDto> = self
            .sources
            .lock()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(idx, s)| SourceViewDto {
                idx,
                name: s.name.clone(),
                yaw: s.entry.yaw,
                pitch: s.entry.pitch,
            })
            .collect();
        StatusDto {
            boot_state: boot.state,
            boot_stage: boot.stage,
            boot_progress: boot.progress,
            boot_error: boot.error,
            device: meta.device,
            model: meta.model,
            has_bisenet: meta.has_bisenet,
            cameras: self.cameras.clone(),
            active_camera: *self.active_camera.lock().unwrap(),
            live_running: self.live_running.load(Ordering::Relaxed),
            fps: *self.live_fps.lock().unwrap(),
            virtual_cam_available: cached_vcam_available(self, false),
            virtual_cam_active: self.virtual_cam_active.load(Ordering::Relaxed),
            last_timings: *self.last_timings.lock().unwrap(),
            source_views,
            swapper_models: meta.swapper_models,
            enhancer_models: meta.enhancer_models,
            dfm_models: meta.dfm_models,
            active_dfm_id: meta.active_dfm_id,
            config: meta.config,
        }
    }

    pub(crate) fn source_thumb_jpegs(&self) -> Vec<(usize, String, f32, f32, Vec<u8>)> {
        self.sources
            .lock()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(idx, s)| (idx, s.name.clone(), s.entry.yaw, s.entry.pitch, s.thumb_jpeg.clone()))
            .collect()
    }

    pub(crate) fn select_sample_source(self: &Arc<Self>, sample_id: &str, append: bool) -> Result<()> {
        let sample = self
            .samples
            .iter()
            .find(|s| s.id == sample_id && s.kind == "source")
            .cloned()
            .context("Sample source not found")?;
        let bytes = std::fs::read(&sample.path)?;
        load_source_from_bytes(self, &bytes, sample.name.clone(), append)?;
        if !append {
            let _ = append_sample_posebank(self, &sample.id);
            let mut guard = self.pipe.lock().unwrap();
            if let Some(p) = guard.as_mut() {
                if let Some(desired) = p.cfg.preferred_swapper_for_sample(&sample.id) {
                    if p.cfg.swapper_model != desired {
                        p.models.clear_dfm_model();
                        if let Ok(info) = p.models.switch_swapper(&p.cfg, desired) {
                            p.cfg.swapper_model = info.id.clone();
                            p.warmup();
                            *self.cached_meta.lock().unwrap() = CachedPipeMeta::from_pipeline(p);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub(crate) fn upload_source_file(self: &Arc<Self>, path: &Path, append: bool) -> Result<()> {
        let bytes = std::fs::read(path)?;
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("custom.jpg")
            .to_string();
        load_source_from_bytes(self, &bytes, name, append)?;
        Ok(())
    }

    pub(crate) fn remove_source_view(&self, idx: usize) {
        let mut srcs = self.sources.lock().unwrap();
        if idx < srcs.len() {
            srcs.remove(idx);
        }
    }

    pub(crate) fn select_swapper(&self, model_id: &str) -> Result<()> {
        let mut guard = self.pipe.lock().unwrap();
        let p = guard.as_mut().context("Engine is still warming up.")?;
        p.models.clear_dfm_model();
        let info = p.models.switch_swapper(&p.cfg, model_id)?;
        p.cfg.swapper_model = info.id.clone();
        p.warmup();
        *self.cached_meta.lock().unwrap() = CachedPipeMeta::from_pipeline(p);
        Ok(())
    }

    pub(crate) fn select_enhancer(&self, model_id: &str) -> Result<()> {
        let mut guard = self.pipe.lock().unwrap();
        let p = guard.as_mut().context("Engine is still warming up.")?;
        let loaded = p.models.load_enhancer(&p.cfg, model_id)?;
        p.cfg.enhancer_model = loaded.map(|m| m.id).unwrap_or_else(|| "none".into());
        *self.cached_meta.lock().unwrap() = CachedPipeMeta::from_pipeline(p);
        Ok(())
    }

    pub(crate) fn select_dfm(&self, model_id: Option<&str>) -> Result<()> {
        let mut guard = self.pipe.lock().unwrap();
        let p = guard.as_mut().context("Engine is still warming up.")?;
        match model_id {
            None | Some("") | Some("none") => {
                p.models.clear_dfm_model();
            }
            Some(id) => {
                let list = discover_dfm_models(&p.cfg);
                let info = list
                    .into_iter()
                    .find(|m| m.id == id)
                    .context("DFM model not found")?;
                p.models.load_dfm_model(&info)?;
            }
        }
        *self.cached_meta.lock().unwrap() = CachedPipeMeta::from_pipeline(p);
        Ok(())
    }

    pub(crate) fn apply_config_patch(&self, patch: ConfigPatch) {
        if let Ok(mut guard) = self.pipe.lock() {
            if let Some(p) = guard.as_mut() {
                if let Some(v) = patch.id_weight { p.cfg.id_weight = v.clamp(0.0, 1.0); }
                if let Some(v) = patch.color_strength { p.cfg.color_strength = v.clamp(0.0, 1.0); }
                if let Some(v) = patch.skin_tone_preserve { p.cfg.skin_tone_preserve = v.clamp(0.0, 1.0); }
                if let Some(v) = patch.face_shape_strength { p.cfg.face_shape_strength = v.clamp(0.0, 1.0); }
                if let Some(v) = patch.sharpen_strength { p.cfg.sharpen_strength = v.clamp(0.0, 1.0); }
                if let Some(v) = patch.pore_transfer { p.cfg.pore_transfer = v.clamp(0.0, 0.5); }
                if let Some(v) = patch.enhancer_blend { p.cfg.enhancer_blend = v.clamp(0.0, 1.0); }
                if let Some(v) = patch.mask_low { p.cfg.mask_low = v.clamp(0.0, 0.9); }
                if let Some(v) = patch.mask_high { p.cfg.mask_high = v.clamp(0.1, 1.0); }
                if let Some(v) = patch.mask_blur_sigma { p.cfg.mask_blur_sigma = v.clamp(0.0, 12.0); }
                if let Some(v) = patch.use_laplacian { p.cfg.use_laplacian = v; }
                if let Some(v) = patch.use_semantic_mask { p.cfg.use_semantic_mask = v; }
                if let Some(v) = patch.protect_mouth { p.cfg.protect_mouth = v; }
                if let Some(v) = patch.protect_glasses { p.cfg.protect_glasses = v; }
                if let Some(v) = patch.use_one_euro { p.cfg.use_one_euro = v; }
                if let Some(v) = patch.split_screen { p.cfg.split_screen = v; }
                self.cached_meta.lock().unwrap().config = p.cfg.clone();
            }
        }
    }

    pub(crate) fn start_live(self: &Arc<Self>, cam_idx: i32) -> Result<()> {
        start_live_thread(self.clone(), cam_idx, 1280, 720)
    }

    pub(crate) fn stop_live(&self) {
        stop_live_thread(self);
        self.direct_frame.lock().unwrap().clear();
    }

    pub(crate) fn set_virtual_cam(&self, enable: bool) -> Result<bool> {
        if enable && !cached_vcam_available(self, true) {
            anyhow::bail!("OBS Virtual Camera extension not found. Open OBS once and enable Camera Extensions in System Settings.");
        }
        self.virtual_cam_want.store(enable, Ordering::SeqCst);
        Ok(enable)
    }

    pub(crate) fn save_live_snapshot(&self, dest: &Path) -> Result<()> {
        let (rgb, w, h) = {
            let slot = self.direct_frame.lock().unwrap();
            if slot.latest_rgb.is_empty() || slot.width == 0 || slot.height == 0 {
                anyhow::bail!("No live frame available yet — start the camera first.");
            }
            (slot.latest_rgb.clone(), slot.width, slot.height)
        };
        let img = ImageBuffer::<Rgb<u8>, Vec<u8>>::from_raw(w, h, rgb)
            .context("Failed constructing snapshot image")?;
        img.save(dest)?;
        Ok(())
    }

    pub(crate) fn swap_photo_bytes(
        &self,
        bytes: &[u8],
    ) -> Result<(Vec<u8>, u32, u32, Vec<u8>, u32, u32, StageTimings)> {
        let orig = image::load_from_memory(bytes)
            .context("Failed to decode target image")?
            .to_rgb8();
        let (w, h) = orig.dimensions();
        let before_rgb = orig.as_raw().clone();
        let mut after_rgb = before_rgb.clone();

        let bank = build_pose_bank(&self.sources.lock().unwrap());
        let timings = {
            let mut guard = self.pipe.lock().unwrap();
            let p = guard.as_mut().context("Engine is still warming up.")?;
            if let Some((_, _, dfm_mode, crop_size)) = p.models.active_dfm_info() {
                p.process_frame_dfm_inplace(dfm_mode, crop_size, &mut after_rgb, w, h, None)?
                    .context("No face detected in target image")?
            } else {
                let bank = bank.context("No source identity loaded")?;
                let tgt_emb = if (p.cfg.id_weight - 0.5).abs() > 1e-3 {
                    p.models
                        .detect_primary_face(&after_rgb, w, h)
                        .ok()
                        .flatten()
                        .and_then(|tf| p.models.extract_embedding(&mut p.metal, &after_rgb, w, h, &tf).ok())
                } else {
                    None
                };
                p.process_frame_inplace(&bank, tgt_emb.as_ref(), &mut after_rgb, w, h, None)?
                    .context("No face detected in target image")?
            }
        };
        *self.last_timings.lock().unwrap() = Some(timings);
        Ok((before_rgb, w, h, after_rgb, w, h, timings))
    }

    pub(crate) fn swap_video_file(&self, input: &Path, output: &Path) -> Result<usize> {
        let bank = build_pose_bank(&self.sources.lock().unwrap())
            .context("No source identity loaded")?;
        let mut guard = self.pipe.lock().unwrap();
        let p = guard.as_mut().context("Engine is still warming up.")?;
        p.swap_video_with_bank(&bank, input, output)
    }

    pub(crate) fn start_capture_preview(self: &Arc<Self>, cam_idx: i32) -> Result<()> {
        start_capture_preview_thread(self.clone(), cam_idx, 1280, 720)
    }

    pub(crate) fn stop_capture_preview(&self) {
        stop_capture_preview_thread(self);
        self.capture_direct_frame.lock().unwrap().clear();
    }

    pub(crate) fn start_capture_recording(&self, _persona_name: &str) -> Result<String> {
        let (w, h) = *self.capture.frame_dims.lock().unwrap();
        let rec = ActiveRecording::start(w.max(640), h.max(360))?;
        let sid = rec.session_id.clone();
        *self.capture.recording.lock().unwrap() = Some(rec);
        Ok(sid)
    }

    pub(crate) fn stop_capture_recording(&self) -> Result<Option<capture::CaptureSessionManifest>> {
        if let Some(rec) = self.capture.recording.lock().unwrap().take() {
            let manifest = rec.finalize()?;
            *self.capture.last_completed_session_id.lock().unwrap() =
                Some(manifest.session_id.clone());
            Ok(Some(manifest))
        } else {
            Ok(None)
        }
    }

    pub(crate) fn skip_capture_step(&self) {
        if let Some(rec) = self.capture.recording.lock().unwrap().as_mut() {
            rec.skip_current_step();
        }
    }

    pub(crate) fn load_capture_to_posebank(self: &Arc<Self>, session_id: &str) -> Result<usize> {
        let manifest = capture::load_manifest(session_id)?;
        let dir = capture::captures_root_dir().join(session_id);
        let mut count = 0_usize;
        for (i, frame) in manifest.curated_frames.iter().enumerate() {
            let p = dir.join("frames").join(&frame.filename);
            if let Ok(bytes) = std::fs::read(&p) {
                let label = format!("{} · {}", manifest.label, frame.step_id.title());
                if load_source_from_bytes(self, &bytes, label, i > 0).is_ok() {
                    count += 1;
                }
            }
        }
        anyhow::ensure!(count > 0, "No valid faces found in capture bundle {session_id}");
        Ok(count)
    }

    pub(crate) fn import_capture_video(
        &self,
        path: &Path,
        persona_name: &str,
    ) -> Result<capture::CaptureSessionManifest> {
        let mut guard = self.pipe.lock().unwrap();
        let pipe = guard.as_mut().context("Engine is still warming up.")?;
        let manifest = capture::import_and_analyze_video(pipe, path, persona_name)?;
        *self.capture.last_completed_session_id.lock().unwrap() = Some(manifest.session_id.clone());
        Ok(manifest)
    }

    pub(crate) fn primary_source_thumb_jpeg(&self) -> Option<Vec<u8>> {
        self.sources
            .lock()
            .unwrap()
            .first()
            .map(|s| s.thumb_jpeg.clone())
    }

    pub(crate) fn grab_live_jpeg(&self) -> Option<Vec<u8>> {
        let slot = self.direct_frame.lock().unwrap();
        if slot.latest_rgb.is_empty() || slot.width == 0 || slot.height == 0 {
            return None;
        }
        encode_rgb_jpeg(&slot.latest_rgb, slot.width, slot.height, 90).ok()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_kyc_eval_direct(
        &self,
        mode: &str,
        neutral_jpegs: &[Vec<u8>],
        pose_jpegs: &[(String, Vec<u8>)],
        zoom_jpegs: &[Vec<u8>],
        flash_jpegs: &[Vec<u8>],
        color_sequence: &[[u8; 3]],
        timestamps_ms: &[f64],
        flash_timestamps_ms: &[f64],
        challenge_order: &[String],
        pose_timestamps_ms: &HashMap<String, f64>,
    ) -> Result<serde_json::Value> {
        let ref_jpeg = self
            .sources
            .lock()
            .unwrap()
            .first()
            .map(|s| s.full_jpeg.clone())
            .context("Load an Active Identity first.")?;
        let epoch = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let sid = format!(
            "kyc_{epoch}_{}",
            self.next_kyc_id.fetch_add(1, Ordering::Relaxed)
        );
        let eval_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("eval")
            .join("kyc_sessions")
            .join(&sid);
        let dir = if mode == "full" && std::fs::create_dir_all(&eval_dir).is_ok() {
            eval_dir
        } else {
            let tmp_dir = self.temp_dir.join("kyc").join(&sid);
            std::fs::create_dir_all(&tmp_dir)?;
            tmp_dir
        };
        let ref_path = dir.join("ref.jpg");
        std::fs::write(&ref_path, &ref_jpeg)?;

        let mut neutral_paths = Vec::new();
        for (i, b) in neutral_jpegs.iter().enumerate() {
            let fp = dir.join(format!("neutral_{i:02}.jpg"));
            std::fs::write(&fp, b)?;
            neutral_paths.push(fp.to_string_lossy().into_owned());
        }
        let mut pose_paths = HashMap::new();
        for (k, b) in pose_jpegs {
            let fp = dir.join(format!("pose_{k}.jpg"));
            std::fs::write(&fp, b)?;
            pose_paths.insert(k.clone(), fp.to_string_lossy().into_owned());
        }
        let mut zoom_paths = Vec::new();
        for (i, b) in zoom_jpegs.iter().enumerate() {
            let fp = dir.join(format!("zoom_{i:02}.jpg"));
            std::fs::write(&fp, b)?;
            zoom_paths.push(fp.to_string_lossy().into_owned());
        }
        let mut flash_paths = Vec::new();
        for (i, b) in flash_jpegs.iter().enumerate() {
            let fp = dir.join(format!("flash_{i:02}.jpg"));
            std::fs::write(&fp, b)?;
            flash_paths.push(fp.to_string_lossy().into_owned());
        }

        let client_signals = if mode == "photo" {
            serde_json::json!({})
        } else {
            let raw_fps = *self.live_fps.lock().unwrap();
            serde_json::json!({
                "device_label": "Silicon-Face Native AVFoundation",
                "fps": 30.0,
                "pipeline_fps": raw_fps,
                "get_user_media_hooked": false,
                "webdriver_detected": false,
                "camera_metadata": {
                    "probed": true,
                    "has_exposure": true,
                    "has_iso": true,
                    "has_white_balance": true,
                },
            })
        };

        let worker_req = serde_json::json!({
            "mode": mode,
            "ref_path": ref_path.to_string_lossy(),
            "neutral_paths": neutral_paths,
            "pose_paths": pose_paths,
            "zoom_paths": zoom_paths,
            "flash_paths": flash_paths,
            "color_sequence": color_sequence,
            "timestamps_ms": timestamps_ms,
            "flash_timestamps_ms": flash_timestamps_ms,
            "challenge_order": challenge_order,
            "pose_timestamps_ms": pose_timestamps_ms,
            "client_signals": client_signals,
        });
        run_kyc_eval(self, &worker_req)
    }

    pub(crate) fn run_static_photo_kyc(&self, target_bytes: &[u8]) -> Result<(Vec<u8>, serde_json::Value)> {
        let (swapped_jpeg, _t) = swap_image_bytes(self, target_bytes)?;
        let val = self.run_prebuilt_photo_kyc(&swapped_jpeg)?;
        Ok((swapped_jpeg, val))
    }

    /// Evaluate an already-swapped JPEG directly through the 9-gate defensive Anti-Deepfake worker
    /// without running the face swapper a second time (used by 1-Shot Photo -> "Audit in Anti-Deepfake").
    pub(crate) fn run_prebuilt_photo_kyc(&self, jpeg_bytes: &[u8]) -> Result<serde_json::Value> {
        let empty_ts = HashMap::new();
        self.run_kyc_eval_direct(
            "photo",
            &[jpeg_bytes.to_vec()],
            &[],
            &[],
            &[],
            &[],
            &[0.0],
            &[],
            &[],
            &empty_ts,
        )
    }

    pub(crate) fn ensure_lp_engine(&self) -> Result<LpDeviceInfo> {
        {
            let guard = self.lp_engine.lock().unwrap();
            if let Some(eng) = guard.as_ref() {
                return Ok(eng.info);
            }
        }
        let models_dir = self.cached_meta.lock().unwrap().config.models_dir.clone();
        let root = discover_liveportrait_models_root(&models_dir)
            .context("LivePortrait CoreML models not found under models/liveportrait/")?;
        let eng = LivePortraitEngine::new(&root)?;
        let info = eng.info;
        *self.reenact_info.lock().unwrap() = Some(info);
        *self.lp_engine.lock().unwrap() = Some(eng);
        Ok(info)
    }

    fn detect_face_and_lmk106(&self, rgb: &[u8], w: u32, h: u32, want_lmk106: bool) -> (Option<crate::align::DetectedFace>, Option<Vec<[f32; 2]>>) {
        let mut guard = self.pipe.lock().unwrap();
        let Some(p) = guard.as_mut() else {
            return (None, None);
        };
        let face = p.models.detect_primary_face(rgb, w, h).ok().flatten();
        if !want_lmk106 {
            return (face, None);
        }
        let lmk106 = face.as_ref().and_then(|f| {
            // Warp a 256px ArcFace crop to extract 106-pt landmarks, then project back to frame coords
            let tmpl = crate::align::scale_template(&crate::align::ARCFACE_128, 256);
            let m_256 = crate::align::estimate_similarity_2d(&f.kps, &tmpl);
            let inv_m = crate::align::invert_affine_2x3(&m_256);
            let mut nchw = vec![0.0f32; 3 * 256 * 256];
            let mut hwc = vec![0.0f32; 3 * 256 * 256];
            p.metal
                .warp_align_nchw(rgb, w, h, &inv_m, 256, [0.0; 3], [1.0; 3], &mut nchw, Some(&mut hwc))
                .ok()?;
            let pts_crop = p.models.extract_landmarks_106(&hwc).ok().flatten()?;
            let pts_frame: Vec<[f32; 2]> = pts_crop
                .iter()
                .map(|&[u, v]| [inv_m[0] * u + inv_m[1] * v + inv_m[2], inv_m[3] * u + inv_m[4] * v + inv_m[5]])
                .collect();
            Some(pts_frame)
        });
        (face, lmk106)
    }

    /// Syncs ALL loaded source views (frontal primary + Dreamina multi-view PoseBank views)
    /// from `self.sources` into the LivePortrait 3D volume cache (~6.3 ms/view once at load).
    pub(crate) fn sync_lp_source(&self) -> Result<(String, Vec<u8>, u32, u32)> {
        self.ensure_lp_engine()?;
        let raw_views: Vec<(String, Vec<u8>)> = {
            let srcs = self.sources.lock().unwrap();
            if !srcs.is_empty() {
                srcs.iter()
                    .take(16)
                    .map(|v| (v.name.clone(), v.full_jpeg.clone()))
                    .collect()
            } else if let Some(sample) = self.samples.iter().find(|s| s.kind == "source") {
                let b = std::fs::read(&sample.path)?;
                vec![(sample.name.clone(), b)]
            } else {
                anyhow::bail!("Load a Source Identity in the left dock first.");
            }
        };

        let mut sig = format!("v{}:", raw_views.len());
        for (n, b) in &raw_views {
            sig.push_str(&format!("{n}:{};", b.len()));
        }

        let already_synced = {
            let cur_sig = self.reenact_source_sig.lock().unwrap();
            let guard = self.lp_engine.lock().unwrap();
            cur_sig.as_deref() == Some(sig.as_str())
                && guard.as_ref().and_then(|e| e.source.as_ref()).is_some()
        };
        if already_synced {
            let guard = self.lp_engine.lock().unwrap();
            let src = guard.as_ref().unwrap().source.as_ref().unwrap();
            return Ok((src.name.clone(), src.orig_rgb.clone(), src.orig_w, src.orig_h));
        }

        let mut decoded: Vec<(String, Vec<u8>, u32, u32, Option<crate::align::DetectedFace>, Option<Vec<[f32; 2]>>)> =
            Vec::with_capacity(raw_views.len());
        for (idx, (vname, bytes)) in raw_views.into_iter().enumerate() {
            let img = match image::load_from_memory(&bytes) {
                Ok(im) => im.to_rgb8(),
                Err(_) if idx > 0 => continue,
                Err(e) => return Err(e).context("Failed decoding primary source portrait"),
            };
            let (w, h) = img.dimensions();
            let rgb = img.into_raw();
            let (face_opt, lmk_opt) = self.detect_face_and_lmk106(&rgb, w, h, idx == 0);
            decoded.push((vname, rgb, w, h, face_opt, lmk_opt));
        }
        anyhow::ensure!(!decoded.is_empty(), "No valid source portrait views decoded");

        let primary_name = decoded[0].0.clone();
        let primary_rgb = decoded[0].1.clone();
        let (pw, ph) = (decoded[0].2, decoded[0].3);
        let inputs: Vec<SourceViewInput<'_>> = decoded
            .iter()
            .map(|(n, rgb, w, h, f, l)| SourceViewInput {
                label: n.clone(),
                rgb: rgb.as_slice(),
                w: *w,
                h: *h,
                face_opt: f.as_ref(),
                lmk106_opt: l.as_deref(),
            })
            .collect();
        let loaded_views = {
            let mut guard = self.lp_engine.lock().unwrap();
            let eng = guard.as_mut().context("LP engine not initialized")?;
            eng.set_source_views_rgb(primary_name.clone(), &inputs)?;
            eng.view_count()
        };
        self.reenact_view_count.store(loaded_views, Ordering::Relaxed);
        *self.reenact_source_sig.lock().unwrap() = Some(sig);
        Ok((primary_name, primary_rgb, pw, ph))
    }

    pub(crate) fn request_capture_room_plate(&self) {
        self.reenact_capture_plate_req.store(true, Ordering::SeqCst);
    }

    pub(crate) fn clear_room_plate(&self) {
        self.reenact_capture_plate_req.store(false, Ordering::SeqCst);
        *self.reenact_room_plate.lock().unwrap() = None;
        self.reenact_has_room_plate.store(false, Ordering::SeqCst);
    }

    /// Composite a 512x512 pose-matched Full-Head render seamlessly onto `live_rgb` (real room + lighting + shirt).
    #[allow(clippy::too_many_arguments)]
    fn composite_live_bg_frame(
        &self,
        head_512_rgb: &[u8],
        live_rgb: &[u8],
        live_w: u32,
        live_h: u32,
        live_face_opt: Option<&crate::align::DetectedFace>,
        cached_head_face: Option<&crate::align::DetectedFace>,
        cached_live_map: Option<&BiSeNetHeadMap>,
        cfg: &ReenactSettings,
        smoother: Option<&mut HeadSwapSmoother>,
        dt_s: f32,
    ) -> Result<(Vec<u8>, u32, u32, Option<crate::align::DetectedFace>, Option<BiSeNetHeadMap>, f32)> {
        let t0 = Instant::now();
        let (fresh_head_face, src_map, fresh_live_map) = {
            let guard = self.pipe.lock().unwrap();
            let Some(p) = guard.as_ref() else {
                return Ok((head_512_rgb.to_vec(), 512, 512, None, None, 0.0));
            };
            let hf = if cached_head_face.is_none() {
                p.models.detect_primary_face(head_512_rgb, 512, 512).ok().flatten()
            } else {
                None
            };
            let sm = p.models.run_bisenet_head_map(head_512_rgb, 512, 512).ok().flatten();
            let lm = if cached_live_map.is_none() {
                p.models.run_bisenet_head_map(live_rgb, live_w, live_h).ok().flatten()
            } else {
                None
            };
            (hf, sm, lm)
        };
        let head_face_ref = cached_head_face.or(fresh_head_face.as_ref());
        let live_map_ref = cached_live_map.or(fresh_live_map.as_ref());
        let (Some(sm), Some(lm)) = (src_map, live_map_ref) else {
            return Ok((head_512_rgb.to_vec(), 512, 512, fresh_head_face, fresh_live_map, 0.0));
        };

        let raw_m = if let (Some(hf), Some(df)) = (head_face_ref, live_face_opt) {
            let dst_kps = scale_target_kps(&df.kps, cfg.head_scale);
            estimate_similarity_5pt(&hf.kps, &dst_kps)
        } else {
            compute_lp_crop_matrices(live_w, live_h, 512, live_face_opt, None, true).1
        };
        let m_s2t = if let Some(sm_f) = smoother {
            sm_f.filter(raw_m, dt_s)
        } else {
            raw_m
        };

        let plate_guard = self.reenact_room_plate.lock().unwrap();
        let plate_ref = plate_guard.as_ref().map(|(b, pw, ph)| (b.as_slice(), *pw, *ph));

        let out_rgb = {
            let mut lp_g = self.lp_engine.lock().unwrap();
            let eng = lp_g.as_mut().context("LP engine not initialized")?;
            let (metal, rvm) = eng.run_rvm_matting_and_metal(head_512_rgb);
            head_swap::composite_live_bg_headswap(
                metal,
                head_512_rgb,
                &sm,
                live_rgb,
                live_w,
                live_h,
                lm,
                &m_s2t,
                cfg.room_relight,
                plate_ref,
                rvm,
            )?
        };
        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        Ok((out_rgb, live_w, live_h, fresh_head_face, fresh_live_map, ms))
    }

    pub(crate) fn update_reenact_settings(&self, s: ReenactSettings) {
        let prev_tier = self.reenact_settings.lock().unwrap().tier;
        *self.reenact_settings.lock().unwrap() = s;
        if prev_tier != s.tier {
            if let Some(eng) = self.lp_engine.lock().unwrap().as_mut() {
                eng.reset_stream();
            }
        }
    }

    pub(crate) fn recalibrate_reenact_neutral(&self) {
        if let Some(eng) = self.lp_engine.lock().unwrap().as_mut() {
            eng.recalibrate_neutral();
        }
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn reenact_photo_bytes(
        &self,
        drv_bytes: &[u8],
    ) -> Result<(Vec<u8>, u32, u32, Vec<u8>, u32, u32, Vec<u8>, u32, u32, ReenactTimings, LpDeviceInfo)> {
        let (_src_name, src_rgb, sw, sh) = self.sync_lp_source()?;
        let drv_im = image::load_from_memory(drv_bytes)
            .context("Failed decoding driving portrait")?
            .to_rgb8();
        let (dw, dh) = drv_im.dimensions();
        let drv_rgb = drv_im.into_raw();
        let (drv_face, drv_lmk) = self.detect_face_and_lmk106(&drv_rgb, dw, dh, true);
        let cfg = *self.reenact_settings.lock().unwrap();
        let (mut out_rgb, mut ow, mut oh, mut timings, info) = {
            let mut guard = self.lp_engine.lock().unwrap();
            let eng = guard.as_mut().context("LP engine not initialized")?;
            let (rgb, w, h, t) = eng.reenact_photo_rgb(
                &drv_rgb,
                dw,
                dh,
                drv_face.as_ref(),
                drv_lmk.as_deref(),
                &cfg,
            )?;
            (rgb, w, h, t, eng.info)
        };
        if cfg.framing == ReenactFraming::LiveBgSwap && ow == 512 && oh == 512 {
            if let Ok((comp, cw, ch, _, _, bg_ms)) = self.composite_live_bg_frame(
                &out_rgb,
                &drv_rgb,
                dw,
                dh,
                drv_face.as_ref(),
                None,
                None,
                &cfg,
                None,
                0.033,
            ) {
                out_rgb = comp;
                ow = cw;
                oh = ch;
                timings.bg_swap_ms = bg_ms;
                timings.total_ms += bg_ms;
            }
        }
        *self.reenact_last_timings.lock().unwrap() = Some(timings);
        Ok((src_rgb, sw, sh, drv_rgb, dw, dh, out_rgb, ow, oh, timings, info))
    }

    pub(crate) fn start_reenact_live(self: &Arc<Self>, cam_idx: i32) -> Result<()> {
        let _ = self.sync_lp_source()?;
        stop_capture_preview_thread(self);
        stop_live_thread(self);
        stop_reenact_live_thread(self);

        let stop_flag = Arc::new(AtomicBool::new(false));
        *self.reenact_stop.lock().unwrap() = Some(stop_flag.clone());
        let mut cam = MacCamera::open(cam_idx, 1280, 720, 60)?;

        self.reenact_running.store(true, Ordering::SeqCst);
        self.virtual_cam_active.store(false, Ordering::SeqCst);
        *self.active_camera.lock().unwrap() = Some(cam_idx);

        // Async Virtual Camera thread (same zero-overhead design as Live tab)
        let vcam_slot: Arc<(Mutex<(Option<(Vec<u8>, u32, u32)>, Vec<u8>)>, Condvar)> =
            Arc::new((Mutex::new((None, Vec::new())), Condvar::new()));
        let vc_slot = vcam_slot.clone();
        let vc_stop = stop_flag.clone();
        let vc_state = self.clone();
        std::thread::spawn(move || {
            let (lock, cv) = &*vc_slot;
            let mut vcam: Option<MacVirtualCamera> = None;
            let mut vcam_dims: (u32, u32) = (0, 0);
            loop {
                let item = {
                    let mut g = lock.lock().unwrap();
                    while g.0.is_none() && !vc_stop.load(Ordering::Relaxed) {
                        if !vc_state.virtual_cam_want.load(Ordering::Relaxed) && vcam.is_some() {
                            break;
                        }
                        let (ng, _) = cv.wait_timeout(g, Duration::from_millis(80)).unwrap();
                        g = ng;
                    }
                    if vc_stop.load(Ordering::Relaxed) {
                        break;
                    }
                    g.0.take()
                };
                let want = vc_state.virtual_cam_want.load(Ordering::Relaxed);
                if !want {
                    if vcam.is_some() {
                        vcam = None;
                        vc_state.virtual_cam_active.store(false, Ordering::SeqCst);
                    }
                    continue;
                }
                if let Some((rgb, w, h)) = item {
                    let reopen = vcam.is_none() || vcam_dims != (w, h);
                    if reopen {
                        vcam = MacVirtualCamera::open(w, h).ok();
                        vcam_dims = if vcam.is_some() { (w, h) } else { (0, 0) };
                        vc_state.virtual_cam_active.store(vcam.is_some(), Ordering::SeqCst);
                    }
                    if let Some(vc) = vcam.as_mut() {
                        let _ = vc.send_rgb(&rgb, w, h);
                    }
                    let mut g = lock.lock().unwrap();
                    if g.1.capacity() < rgb.capacity() {
                        g.1 = rgb;
                    }
                }
            }
            drop(vcam);
            vc_state.virtual_cam_active.store(false, Ordering::SeqCst);
        });

        let st = self.clone();
        std::thread::spawn(move || {
            if let Some(eng) = st.lp_engine.lock().unwrap().as_mut() {
                eng.reset_stream();
            }
            let mut cam_buf: Vec<u8> = vec![0u8; 1280 * 720 * 3];
            let mut last_face: Option<crate::align::DetectedFace> = None;
            let mut last_head_face: Option<crate::align::DetectedFace> = None;
            let mut last_view_idx: u8 = u8::MAX;
            let mut last_face_cx: f32 = 0.0;
            let mut last_live_map: Option<BiSeNetHeadMap> = None;
            let mut hs_smoother = HeadSwapSmoother::new();
            let mut prev_framing = st.reenact_settings.lock().unwrap().framing;
            let mut frame_idx: u64 = 0;
            let mut prev_t = Instant::now();
            let mut fps_ema = 0.0f64;

            while !stop_flag.load(Ordering::Relaxed) {
                let Some((cw, ch)) = cam.grab_rgb(&mut cam_buf, 120) else {
                    continue;
                };
                let frame_slice = &mut cam_buf[..(cw * ch * 3) as usize];
                if st.live_mirror.load(Ordering::Relaxed) {
                    let stride = (cw as usize) * 3;
                    for y in 0..ch as usize {
                        let row = &mut frame_slice[y * stride..(y + 1) * stride];
                        for x in 0..(cw as usize) / 2 {
                            let rx = (cw as usize) - 1 - x;
                            for c in 0..3 {
                                row.swap(x * 3 + c, rx * 3 + c);
                            }
                        }
                    }
                }

                // Honor 1-click Clean Room Plate capture request directly from the mirrored live frame!
                if st.reenact_capture_plate_req.swap(false, Ordering::SeqCst) {
                    *st.reenact_room_plate.lock().unwrap() = Some((frame_slice.to_vec(), cw, ch));
                    st.reenact_has_room_plate.store(true, Ordering::SeqCst);
                }

                // Refresh SCRFD face box every 2nd frame (~1.5 ms amortized, keeps LPMotion & M_s2t locked!)
                let mut fast_move = false;
                if frame_idx % 2 == 0 || last_face.is_none() {
                    let (f, _) = st.detect_face_and_lmk106(frame_slice, cw, ch, false);
                    if let Some(nf) = f {
                        let cx = (nf.bbox[0] + nf.bbox[2]) * 0.5;
                        if (cx - last_face_cx).abs() > 8.0 {
                            fast_move = true;
                        }
                        last_face_cx = cx;
                        last_face = Some(nf);
                    }
                }
                // Check if user swapped Source Identity in left dock while streaming!
                let _ = st.sync_lp_source();

                let now = Instant::now();
                let dt_s = now.duration_since(prev_t).as_secs_f32().clamp(0.005, 0.25);
                prev_t = now;
                let cfg = *st.reenact_settings.lock().unwrap();
                if cfg.framing != prev_framing {
                    hs_smoother.reset();
                    last_live_map = None;
                    prev_framing = cfg.framing;
                }

                let step_res = {
                    let mut guard = st.lp_engine.lock().unwrap();
                    guard.as_mut().map(|eng| {
                        eng.step_live_frame(
                            frame_slice,
                            cw,
                            ch,
                            last_face.as_ref(),
                            &cfg,
                            dt_s,
                        )
                    })
                };

                if let Some(Ok(Some((mut out_rgb, mut ow, mut oh, mut timings)))) = step_res {
                    if cfg.framing == ReenactFraming::LiveBgSwap && ow == 512 && oh == 512 {
                        let refresh_live = last_live_map.is_none() || frame_idx % 2 == 0 || fast_move;
                        let refresh_head = last_head_face.is_none()
                            || frame_idx % 4 == 0
                            || timings.active_view_idx != last_view_idx;
                        last_view_idx = timings.active_view_idx;
                        let cached_lm = if refresh_live { None } else { last_live_map.as_ref() };
                        let cached_hf = if refresh_head { None } else { last_head_face.as_ref() };
                        if let Ok((comp, dw, dh, fresh_hf, fresh_lm, bg_ms)) = st.composite_live_bg_frame(
                            &out_rgb,
                            frame_slice,
                            cw,
                            ch,
                            last_face.as_ref(),
                            cached_hf,
                            cached_lm,
                            &cfg,
                            Some(&mut hs_smoother),
                            dt_s,
                        ) {
                            if let Some(hf) = fresh_hf {
                                last_head_face = Some(hf);
                            }
                            if let Some(lm) = fresh_lm {
                                last_live_map = Some(lm);
                            }
                            out_rgb = comp;
                            ow = dw;
                            oh = dh;
                            timings.bg_swap_ms = bg_ms;
                            timings.total_ms += bg_ms;
                        }
                    }

                    let inst_fps = if timings.total_ms > 0.1 {
                        1000.0 / timings.total_ms as f64
                    } else {
                        30.0
                    };
                    fps_ema = if fps_ema <= 0.1 {
                        inst_fps
                    } else {
                        fps_ema * 0.85 + inst_fps * 0.15
                    };
                    *st.reenact_fps.lock().unwrap() = fps_ema;
                    *st.reenact_last_timings.lock().unwrap() = Some(timings);
                    st.reenact_direct_frame.lock().unwrap().publish_rgb(&out_rgb, ow, oh, false);

                    if st.virtual_cam_want.load(Ordering::Relaxed) {
                        let (lock, cv) = &*vcam_slot;
                        let mut g = lock.lock().unwrap();
                        let mut buf = std::mem::take(&mut g.1);
                        buf.clear();
                        buf.extend_from_slice(&out_rgb);
                        g.0 = Some((buf, ow, oh));
                        cv.notify_one();
                    }
                }
                frame_idx += 1;
            }
            st.reenact_running.store(false, Ordering::SeqCst);
            *st.reenact_fps.lock().unwrap() = 0.0;
        });

        Ok(())
    }

    pub(crate) fn stop_reenact_live(&self) {
        stop_reenact_live_thread(self);
        self.reenact_direct_frame.lock().unwrap().clear();
    }

    pub(crate) fn shutdown(&self) {
        stop_capture_preview_thread(self);
        stop_reenact_live_thread(self);
        stop_live_thread(self);
    }
}
