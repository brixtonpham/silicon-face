pub mod capture_stage;
pub mod dock;
pub mod helpers;
pub mod inspector;
pub mod kyc_stage;
pub mod learn_stage;
pub mod live_stage;
pub mod modes;
pub mod photo_stage;
pub mod pose_bank_stage;
pub mod reenact_stage;
pub mod video_stage;

use crate::config::PipelineConfig;
use crate::gui::capture_stage::CaptureStageState;
use crate::gui::helpers::{
    StudioPalette, encoded_bytes_to_render_image, file_to_thumb_render_image, lucide_icon,
};
use crate::gui::inspector::{InspectorSliders, StudioPreset};
use crate::gui::kyc_stage::KycStageState;
use crate::gui::learn_stage::{LearnChapter, LearnStageState};
use crate::gui::modes::DeploymentMode;
use crate::gui::photo_stage::PhotoStageState;
use crate::gui::reenact_stage::ReenactStageState;
use crate::gui::video_stage::VideoStageState;
use crate::server::{AppState, ConfigPatch, StatusDto};
use anyhow::Result;
use gpui_kit::assets::{AllAssets, IconName as LucideIcon};
use gpui_kit::component::{ActiveTheme, Theme, ThemeMode, TitleBar};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

actions!(
    silicon_face,
    [
        QuitApp,
        TabLive,
        TabCapture,
        TabPhoto,
        TabVideo,
        TabPoseBank,
        TabReenact,
        TabKyc,
        TabLearn,
        ToggleLiveKey,
        ToggleVirtualCamKey,
        ToggleSplitKey,
        ToggleInspectorKey,
        ToggleLearnGuideKey,
        ToggleThemeKey,
        QuickActionKey
    ]
);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StudioTab {
    Live,
    Capture,
    Photo,
    Video,
    PoseBank,
    Reenact,
    Kyc,
    Learn,
}

impl StudioTab {
    pub const ALL: [StudioTab; 8] = [
        StudioTab::Live,
        StudioTab::Capture,
        StudioTab::Photo,
        StudioTab::Video,
        StudioTab::PoseBank,
        StudioTab::Reenact,
        StudioTab::Kyc,
        StudioTab::Learn,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Live => "Live",
            Self::Capture => "Capture",
            Self::Photo => "Photo",
            Self::Video => "Video",
            Self::PoseBank => "Pose Bank",
            Self::Reenact => "Full-Head",
            Self::Kyc => "Anti-Deepfake",
            Self::Learn => "Learn",
        }
    }

    pub fn icon(self) -> LucideIcon {
        match self {
            Self::Live => LucideIcon::Camera,
            Self::Capture => LucideIcon::Focus,
            Self::Photo => LucideIcon::Image,
            Self::Video => LucideIcon::Clapperboard,
            Self::PoseBank => LucideIcon::ScanFace,
            Self::Reenact => LucideIcon::Sparkles,
            Self::Kyc => LucideIcon::ShieldCheck,
            Self::Learn => LucideIcon::BookOpen,
        }
    }
}

pub struct StudioApp {
    pub state: Arc<AppState>,
    pub tab: StudioTab,
    pub active_mode: DeploymentMode,
    pub show_learn_guide: bool,
    pub status: StatusDto,
    pub show_dock: bool,
    pub show_inspector: bool,
    pub selected_camera: i32,
    pub mirror: bool,
    pub live_frame: Option<Arc<RenderImage>>,
    pub last_live_seq: u64,
    pub active_persona_id: Option<String>,
    pub active_preset: Option<StudioPreset>,
    pub sample_thumbs: HashMap<String, Arc<RenderImage>>,
    pub source_thumbs: Vec<Option<Arc<RenderImage>>>,
    pub last_source_count: usize,
    pub sliders: InspectorSliders,
    pub sec_identity_open: bool,
    pub sec_color_open: bool,
    pub sec_pipeline_open: bool,
    pub sec_telemetry_open: bool,
    pub photo: PhotoStageState,
    pub video: VideoStageState,
    pub capture_ui: CaptureStageState,
    pub reenact: ReenactStageState,
    pub kyc: KycStageState,
    pub learn: LearnStageState,
    pub learn_anim_active: Arc<AtomicBool>,
    pub busy_label: Option<String>,
    pub toast_msg: Option<(String, bool)>,
    pub focus_handle: FocusHandle,
}

impl StudioApp {
    pub fn new(state: Arc<AppState>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let status = state.snapshot_status();
        let mirror = state.live_mirror.load(Ordering::Relaxed);
        let focus_handle = cx.focus_handle();
        let sliders = InspectorSliders::new(&status.config, cx);
        let cap_state = state.capture.snapshot_state();

        // Pre-decode small 96x96 circular avatars for built-in personas once at startup (<3ms total)
        let mut sample_thumbs = HashMap::new();
        for s in &state.samples {
            if s.kind == "source" {
                if let Some(ri) = file_to_thumb_render_image(&s.path, 96) {
                    sample_thumbs.insert(s.id.clone(), ri);
                }
            }
        }

        // Spawn lightweight 60Hz Metal frame consumer + 30Hz Learn diagram tick (only on Learn tab) + 2Hz status poll.
        // Wakes UI ONLY when a new camera frame arrives, Learn diagrams animate, or status changes -> 0.0% idle CPU!
        let poll_state = state.clone();
        let learn_anim_active = Arc::new(AtomicBool::new(false));
        let poll_learn_anim = learn_anim_active.clone();
        cx.spawn_in(window, async move |weak, cx| {
            let mut tick_count: u64 = 0;
            loop {
                let live_on = poll_state.live_running.load(Ordering::Relaxed);
                let cap_on = poll_state.capture.preview_running.load(Ordering::Relaxed);
                let reenact_on = poll_state.reenact_running.load(Ordering::Relaxed);
                let anim_on = poll_learn_anim.load(Ordering::Relaxed);
                let is_streaming = live_on || cap_on || reenact_on;
                let sleep_ms = if is_streaming {
                    16
                } else if anim_on {
                    50
                } else {
                    220
                };
                cx.background_executor()
                    .timer(Duration::from_millis(sleep_ms))
                    .await;
                tick_count = tick_count.wrapping_add(1);

                let ok = weak.update_in(cx, |this, window, cx| {
                    let mut changed = false;

                    if this.tab == StudioTab::Learn
                        && this.learn.chapter.has_live_diagram()
                        && !this.learn.motion_paused
                    {
                        this.learn.anim_sec = (this.learn.anim_sec + (sleep_ms as f32 / 1000.0)) % 3600.0;
                        changed = true;
                    }

                    // 1. Direct zero-copy Metal live frame
                    if live_on {
                        let new_frame = {
                            let slot = poll_state.direct_frame.lock().unwrap();
                            if slot.seq != this.last_live_seq {
                                Some((slot.seq, slot.render_image.clone()))
                            } else {
                                None
                            }
                        };
                        if let Some((seq, img_opt)) = new_frame {
                            this.last_live_seq = seq;
                            if let Some(old) = std::mem::replace(&mut this.live_frame, img_opt) {
                                let _ = window.drop_image(old);
                            }
                            changed = true;
                        }
                    } else if this.live_frame.is_some() {
                        if let Some(old) = this.live_frame.take() {
                            let _ = window.drop_image(old);
                        }
                        changed = true;
                    }

                    // 2. Direct zero-copy Metal capture preview frame + telemetry
                    if cap_on {
                        let new_cap = {
                            let slot = poll_state.capture_direct_frame.lock().unwrap();
                            if slot.seq != this.capture_ui.last_seq {
                                Some((slot.seq, slot.render_image.clone()))
                            } else {
                                None
                            }
                        };
                        if let Some((seq, img_opt)) = new_cap {
                            this.capture_ui.last_seq = seq;
                            if let Some(old) = std::mem::replace(&mut this.capture_ui.frame, img_opt) {
                                let _ = window.drop_image(old);
                            }
                            this.capture_ui.cap_state = poll_state.capture.snapshot_state();
                            changed = true;
                        }
                    } else if this.capture_ui.frame.is_some() {
                        if let Some(old) = this.capture_ui.frame.take() {
                            let _ = window.drop_image(old);
                        }
                        this.capture_ui.cap_state = poll_state.capture.snapshot_state();
                        this.refresh_capture_sessions();
                        changed = true;
                    }

                    // 2b. Direct zero-copy Metal Full-Head Live frame + telemetry
                    if reenact_on {
                        let new_fh = {
                            let slot = poll_state.reenact_direct_frame.lock().unwrap();
                            if slot.seq != this.reenact.last_live_seq {
                                Some((slot.seq, slot.render_image.clone()))
                            } else {
                                None
                            }
                        };
                        if let Some((seq, img_opt)) = new_fh {
                            this.reenact.last_live_seq = seq;
                            if let Some(old) = std::mem::replace(&mut this.reenact.live_frame, img_opt) {
                                let _ = window.drop_image(old);
                            }
                            this.reenact.live_fps = *poll_state.reenact_fps.lock().unwrap();
                            this.reenact.last_timings = *poll_state.reenact_last_timings.lock().unwrap();
                            changed = true;
                        }
                    } else if this.reenact.live_frame.is_some() {
                        if let Some(old) = this.reenact.live_frame.take() {
                            let _ = window.drop_image(old);
                        }
                        this.reenact.live_fps = 0.0;
                        changed = true;
                    }

                    // 2c. Auto-re-render Full-Head Photo Test when user clicks a different Source Identity
                    if this.tab == StudioTab::Reenact
                        && this.reenact.pending_source_refresh
                        && !this.reenact.live_mode
                        && !this.reenact.busy
                    {
                        this.reenact.pending_source_refresh = false;
                        if let (Some(name), Some(bytes)) = (
                            this.reenact.driving_name.clone(),
                            this.reenact.driving_bytes.clone(),
                        ) {
                            let did = this.reenact.driving_id.clone();
                            this.run_reenact_photo_bytes(did, name, bytes, window, cx);
                            changed = true;
                        }
                    }

                    // 3. Status + boot progress + source_thumbs sync (~2-3 Hz or every tick while booting)
                    let booting = this.status.boot_state != "ready";
                    if booting || (!is_streaming && !anim_on) || tick_count % 15 == 0 {
                        let next_status = poll_state.snapshot_status();
                        let src_changed = next_status.source_views.len() != this.last_source_count;
                        let timings_changed = next_status.last_timings.map(|t| t.total_ms.to_bits())
                            != this.status.last_timings.map(|t| t.total_ms.to_bits());
                        if next_status.boot_state != this.status.boot_state
                            || next_status.boot_progress != this.status.boot_progress
                            || next_status.live_running != this.status.live_running
                            || next_status.virtual_cam_active != this.status.virtual_cam_active
                            || next_status.model != this.status.model
                            || src_changed
                            || timings_changed
                            || (next_status.fps - this.status.fps).abs() > 0.25
                        {
                            this.status = next_status;
                            if src_changed {
                                this.rebuild_source_thumbs(window);
                            }
                            changed = true;
                        }
                    }

                    if changed {
                        cx.notify();
                    }
                });
                if ok.is_err() {
                    break;
                }
            }
        })
        .detach();

        Self {
            state,
            tab: StudioTab::Live,
            active_mode: DeploymentMode::PersonaStudio,
            show_learn_guide: true,
            status,
            show_dock: true,
            show_inspector: true,
            selected_camera: 0,
            mirror,
            live_frame: None,
            last_live_seq: 0,
            active_persona_id: if sample_thumbs.contains_key("src_custom") {
                Some("src_custom".into())
            } else {
                Some("src_user".into())
            },
            active_preset: Some(StudioPreset::High),
            sample_thumbs,
            source_thumbs: Vec::new(),
            last_source_count: 0,
            sliders,
            sec_identity_open: true,
            sec_color_open: true,
            sec_pipeline_open: false,
            sec_telemetry_open: false,
            photo: PhotoStageState::default(),
            video: VideoStageState::default(),
            capture_ui: CaptureStageState::new(cap_state),
            reenact: ReenactStageState::default(),
            kyc: KycStageState::default(),
            learn: LearnStageState::default(),
            learn_anim_active,
            busy_label: None,
            toast_msg: None,
            focus_handle,
        }
    }

    pub fn show_toast(&mut self, msg: String, is_err: bool) {
        self.toast_msg = Some((msg, is_err));
    }

    pub fn rebuild_source_thumbs(&mut self, window: &mut Window) {
        for old in self.source_thumbs.drain(..).flatten() {
            let _ = window.drop_image(old);
        }
        let raw = self.state.source_thumb_jpegs();
        self.last_source_count = raw.len();
        self.source_thumbs = raw
            .into_iter()
            .map(|(_, _, _, _, jpeg)| encoded_bytes_to_render_image(&jpeg))
            .collect();
    }

    pub fn sync_learn_anim_flag(&self) {
        let on = self.tab == StudioTab::Learn
            && self.learn.chapter.has_live_diagram()
            && !self.learn.motion_paused;
        self.learn_anim_active.store(on, Ordering::Relaxed);
    }

    pub fn toggle_learn_motion(&mut self, cx: &mut Context<Self>) {
        self.learn.motion_paused = !self.learn.motion_paused;
        self.sync_learn_anim_flag();
        cx.notify();
    }

    pub fn switch_tab(&mut self, tab: StudioTab, cx: &mut Context<Self>) {
        if self.tab == StudioTab::Capture && tab != StudioTab::Capture {
            self.state.stop_capture_preview();
            self.capture_ui.cap_state = self.state.capture.snapshot_state();
        }
        if self.tab == StudioTab::Reenact && tab != StudioTab::Reenact {
            if self.state.reenact_running.load(Ordering::Relaxed) {
                self.state.stop_reenact_live();
            }
        }
        if tab == StudioTab::Capture {
            self.refresh_capture_sessions();
        }
        self.tab = tab;
        self.sync_learn_anim_flag();
        cx.notify();
    }

    pub fn patch_config(&mut self, patch: ConfigPatch, cx: &mut Context<Self>) {
        self.active_preset = None;
        self.state.apply_config_patch(patch);
        self.status = self.state.snapshot_status();
        cx.notify();
    }

    pub fn select_persona(&mut self, sample_id: &str, cx: &mut Context<Self>) {
        let sid = sample_id.to_string();
        self.active_persona_id = Some(sid.clone());
        self.busy_label = Some("Loading Sample…".into());
        cx.notify();

        let state = self.state.clone();
        cx.spawn(async move |weak, cx| {
            let res = cx
                .background_executor()
                .spawn(async move { state.select_sample_source(&sid, false) })
                .await;
            let _ = weak.update(cx, |this, cx| {
                this.busy_label = None;
                this.last_source_count = usize::MAX; // triggers thumb rebuild on next poll
                match res {
                    Ok(()) => {
                        this.status = this.state.snapshot_status();
                        this.toast_msg = None;
                        if this.tab == StudioTab::Reenact && !this.reenact.live_mode {
                            this.reenact.pending_source_refresh = true;
                        }
                    }
                    Err(e) => {
                        this.show_toast(format!("Sample switch failed: {e}"), true);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn select_swapper_model(&mut self, model_id: &str, cx: &mut Context<Self>) {
        let mid = model_id.to_string();
        self.busy_label = Some("Switching Swapper…".into());
        cx.notify();
        let state = self.state.clone();
        cx.spawn(async move |weak, cx| {
            let res = cx
                .background_executor()
                .spawn(async move { state.select_swapper(&mid) })
                .await;
            let _ = weak.update(cx, |this, cx| {
                this.busy_label = None;
                match res {
                    Ok(()) => {
                        this.status = this.state.snapshot_status();
                        this.show_toast(format!("Active swapper: {}", this.status.model), false);
                    }
                    Err(e) => this.show_toast(format!("Swapper switch failed: {e}"), true),
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn select_enhancer_model(&mut self, model_id: &str, cx: &mut Context<Self>) {
        let mid = model_id.to_string();
        self.busy_label = Some("Loading Enhancer…".into());
        cx.notify();
        let state = self.state.clone();
        cx.spawn(async move |weak, cx| {
            let res = cx
                .background_executor()
                .spawn(async move { state.select_enhancer(&mid) })
                .await;
            let _ = weak.update(cx, |this, cx| {
                this.busy_label = None;
                match res {
                    Ok(()) => {
                        this.status = this.state.snapshot_status();
                        this.toast_msg = None;
                        if this.tab == StudioTab::Reenact && !this.reenact.live_mode {
                            this.reenact.pending_source_refresh = true;
                        }
                    }
                    Err(e) => this.show_toast(format!("Enhancer error: {e}"), true),
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn select_dfm_model(&mut self, model_id: Option<&str>, cx: &mut Context<Self>) {
        let mid = model_id.map(|s| s.to_string());
        self.busy_label = Some("Switching Auto-DFM…".into());
        cx.notify();
        let state = self.state.clone();
        cx.spawn(async move |weak, cx| {
            let res = cx
                .background_executor()
                .spawn(async move { state.select_dfm(mid.as_deref()) })
                .await;
            let _ = weak.update(cx, |this, cx| {
                this.busy_label = None;
                match res {
                    Ok(()) => {
                        this.status = this.state.snapshot_status();
                        this.toast_msg = None;
                        if this.tab == StudioTab::Reenact && !this.reenact.live_mode {
                            this.reenact.pending_source_refresh = true;
                        }
                    }
                    Err(e) => this.show_toast(format!("DFM error: {e}"), true),
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn remove_source_view(&mut self, idx: usize, cx: &mut Context<Self>) {
        self.state.remove_source_view(idx);
        self.last_source_count = usize::MAX;
        self.status = self.state.snapshot_status();
        cx.notify();
    }

    pub fn prompt_add_source_face(
        &mut self,
        append: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: append,
            prompt: Some(
                if append {
                    "Add Face Angles to Pose Bank"
                } else {
                    "Select Primary Identity Photo"
                }
                .into(),
            ),
        });
        let state = self.state.clone();
        cx.spawn_in(window, async move |weak, cx| {
            if let Ok(Ok(Some(paths))) = rx.await {
                if paths.is_empty() {
                    return;
                }
                let _ = weak.update_in(cx, |this, _, cx| {
                    this.busy_label = Some("Extracting Face Embedding…".into());
                    cx.notify();
                });
                let res = cx
                    .background_executor()
                    .spawn(async move {
                        let mut added = 0_usize;
                        for (i, p) in paths.iter().enumerate() {
                            state.upload_source_file(p, append || i > 0)?;
                            added += 1;
                        }
                        Ok::<usize, anyhow::Error>(added)
                    })
                    .await;
                let _ = weak.update_in(cx, |this, window, cx| {
                    this.busy_label = None;
                    match res {
                        Ok(n) => {
                            if !append {
                                this.active_persona_id = None;
                            }
                            this.rebuild_source_thumbs(window);
                            this.status = this.state.snapshot_status();
                            this.show_toast(format!("Added {n} face view(s) to Pose Bank"), false);
                            if this.tab == StudioTab::Reenact && !this.reenact.live_mode {
                                this.reenact.pending_source_refresh = true;
                            }
                        }
                        Err(e) => this.show_toast(format!("Face load failed: {e}"), true),
                    }
                    cx.notify();
                });
            }
        })
        .detach();
    }

    pub fn prompt_save_live_snapshot(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let home = PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into()));
        let dir = home.join("Desktop");
        let rx = cx.prompt_for_new_path(&dir, Some("silicon-face-live.png"));
        let state = self.state.clone();
        cx.spawn_in(window, async move |weak, cx| {
            if let Ok(Ok(Some(dest))) = rx.await {
                let res = state.save_live_snapshot(&dest);
                let _ = weak.update_in(cx, |this, _, cx| {
                    match res {
                        Ok(()) => this.show_toast(format!("Saved snapshot to {}", dest.display()), false),
                        Err(e) => this.show_toast(format!("{e}"), true),
                    }
                    cx.notify();
                });
            }
        })
        .detach();
    }

    pub fn toggle_live(&mut self, cx: &mut Context<Self>) {
        if self.status.live_running {
            self.state.stop_live();
            self.status = self.state.snapshot_status();
            cx.notify();
        } else {
            let cam = self.selected_camera;
            match self.state.start_live(cam) {
                Ok(()) => {
                    self.toast_msg = None;
                    self.status = self.state.snapshot_status();
                }
                Err(e) => {
                    self.show_toast(format!("{e}"), true);
                }
            }
            cx.notify();
        }
    }

    pub fn toggle_virtual_cam(&mut self, cx: &mut Context<Self>) {
        let want = !self.state.virtual_cam_want.load(Ordering::Relaxed);
        match self.state.set_virtual_cam(want) {
            Ok(_) => {
                self.toast_msg = None;
            }
            Err(e) => {
                self.show_toast(format!("{e}"), true);
            }
        }
        self.status = self.state.snapshot_status();
        cx.notify();
    }

    pub fn toggle_mirror(&mut self, cx: &mut Context<Self>) {
        self.mirror = !self.mirror;
        self.state.live_mirror.store(self.mirror, Ordering::Relaxed);
        cx.notify();
    }

    pub fn toggle_split(&mut self, cx: &mut Context<Self>) {
        let next = !self.status.config.split_screen;
        self.state.apply_config_patch(ConfigPatch {
            split_screen: Some(next),
            ..Default::default()
        });
        self.status = self.state.snapshot_status();
        cx.notify();
    }

    pub fn cycle_camera(&mut self, cx: &mut Context<Self>) {
        if self.status.cameras.is_empty() {
            return;
        }
        self.selected_camera = (self.selected_camera + 1) % (self.status.cameras.len() as i32);
        if self.status.live_running {
            let _ = self.state.start_live(self.selected_camera);
        }
        self.status = self.state.snapshot_status();
        cx.notify();
    }

    pub fn toggle_theme(&mut self, cx: &mut Context<Self>) {
        let next = if cx.theme().mode.is_dark() {
            ThemeMode::Light
        } else {
            ThemeMode::Dark
        };
        Theme::change(next, None, cx);
        cx.notify();
    }

    pub fn toggle_learn_guide(&mut self, cx: &mut Context<Self>) {
        self.show_learn_guide = !self.show_learn_guide;
        cx.notify();
    }

    /// 1-click Deployment Mode switcher: configures the target stage, preset, and swapper checkpoint
    /// so users can explore 1-Shot Photo, 1-Shot Live (zero-training 30 FPS), 3D PoseBank, and Persona Studio.
    pub fn apply_deployment_mode(
        &mut self,
        mode: DeploymentMode,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.active_mode = mode;
        self.switch_tab(mode.spec().recommended_tab, cx);
        match mode {
            DeploymentMode::OneShotPhoto => {
                self.apply_preset(StudioPreset::High, window, cx);
                self.show_toast(
                    "1-Shot Photo mode (High + GFPGAN 512) — load any 1 source + 1 target portrait".into(),
                    false,
                );
            }
            DeploymentMode::OneShotLive => {
                if self
                    .status
                    .swapper_models
                    .iter()
                    .any(|m| m.id == "hyperswap_1c_256_coreml.onnx")
                    && self.status.config.swapper_model != "hyperswap_1c_256_coreml.onnx"
                {
                    self.select_swapper_model("hyperswap_1c_256_coreml.onnx", cx);
                }
                self.apply_preset(StudioPreset::Natural, window, cx);
                self.show_toast(
                    "1-Shot Instant Live (Base HyperSwap + Natural 30 FPS) — zero training required".into(),
                    false,
                );
            }
            DeploymentMode::PoseBank3D => {
                self.show_toast(
                    "3D PoseBank mode — Gaussian RBF (σ=0.35) mixes multi-angle embeddings in 0.01 ms".into(),
                    false,
                );
            }
            DeploymentMode::PersonaStudio => {
                let ft_target = match self.active_persona_id.as_deref() {
                    Some("src_custom") => "hyperswap_1c_custom_ft_coreml.onnx",
                    Some("src_target3") => "hyperswap_1c_target3_ft_coreml.onnx",
                    _ if self.status.swapper_models.iter().any(|m| m.id == "hyperswap_1c_custom_ft_coreml.onnx") => {
                        "hyperswap_1c_custom_ft_coreml.onnx"
                    }
                    _ => "hyperswap_1c_blueeye_ft_coreml.onnx",
                };
                let has_ft = self.status.swapper_models.iter().any(|m| m.id == ft_target);
                if has_ft && self.status.config.swapper_model != ft_target {
                    self.select_swapper_model(ft_target, cx);
                }
                self.apply_preset(StudioPreset::High, window, cx);
                let msg = if has_ft {
                    "Fine-Tuned Studio mode (optional FT checkpoint + 5-View PoseBank + High GFPGAN 512)"
                } else {
                    "Fine-Tuned Studio mode (base HyperSwap 1c + 5-View PoseBank + High GFPGAN 512 — no optional FT weights installed)"
                };
                self.show_toast(msg.into(), false);
            }
        }
        cx.notify();
    }

    fn render_mode_switcher_bar(&self, p: StudioPalette, cx: &mut Context<Self>) -> impl IntoElement {
        let active_mode = self.active_mode;
        let guide_on = self.show_learn_guide;
        let view_count = self.status.source_views.len();
        let input_badge = if view_count == 0 {
            "Loading source…".to_string()
        } else if view_count == 1 {
            "1-Shot Source (1 view)".to_string()
        } else {
            format!("Multi-View PoseBank ({view_count} views)")
        };

        div()
            .min_h(px(36.0))
            .w_full()
            .px(px(14.0))
            .py(px(4.0))
            .bg(p.bg_canvas)
            .border_b_1()
            .border_color(p.border)
            .flex()
            .flex_wrap()
            .items_center()
            .justify_between()
            .gap(px(8.0))
            // Left: Deployment Mode Selector
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap(px(6.0))
                    .child(
                        div()
                            .text_size(px(10.0))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(p.text_muted)
                            .child("DEPLOY MODE"),
                    )
                    .children(DeploymentMode::ALL.into_iter().map(|mode| {
                        let spec = mode.spec();
                        let is_cur = mode == active_mode;
                        let fg = if is_cur { p.accent } else { p.text_secondary };
                        div()
                            .id(SharedString::from(format!("mode-bar-{:?}", mode)))
                            .px(px(8.5))
                            .py(px(3.5))
                            .rounded(px(6.0))
                            .cursor_pointer()
                            .bg(if is_cur { p.accent_soft } else { transparent_black() })
                            .hover(move |s| {
                                s.bg(if is_cur { p.accent_soft } else { p.bg_hover })
                            })
                            .flex()
                            .items_center()
                            .gap(px(5.0))
                            .on_click(cx.listener(move |this, _, window, cx| {
                                this.apply_deployment_mode(mode, window, cx);
                            }))
                            .child(lucide_icon(mode.icon(), 12.0, fg))
                            .child(
                                div()
                                    .text_size(px(11.0))
                                    .font_weight(if is_cur {
                                        FontWeight::SEMIBOLD
                                    } else {
                                        FontWeight::MEDIUM
                                    })
                                    .text_color(fg)
                                    .child(spec.short_label),
                            )
                    })),
            )
            // Right: Input badge + Principles Toggle + Academy shortcut
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.0))
                    .child(
                        div()
                            .px(px(7.5))
                            .py(px(2.5))
                            .rounded(px(5.0))
                            .bg(p.bg_elevated)
                            .text_size(px(10.5))
                            .text_color(p.text_secondary)
                            .child(input_badge),
                    )
                    .child(
                        div()
                            .id("toggle-principles-btn")
                            .px(px(8.0))
                            .py(px(3.0))
                            .rounded(px(6.0))
                            .cursor_pointer()
                            .bg(if guide_on { p.accent_soft } else { p.bg_elevated })
                            .hover(move |s| {
                                s.bg(if guide_on { p.accent_soft } else { p.bg_hover })
                            })
                            .flex()
                            .items_center()
                            .gap(px(5.0))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.toggle_learn_guide(cx);
                            }))
                            .child(lucide_icon(
                                LucideIcon::Lightbulb,
                                12.0,
                                if guide_on { p.accent } else { p.text_muted },
                            ))
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(if guide_on { p.accent } else { p.text_secondary })
                                    .child(if guide_on { "Principles ON" } else { "Principles OFF" }),
                            ),
                    )
                    .when(self.tab != StudioTab::Learn, |el| {
                        el.child(
                            div()
                                .id("mode-bar-academy-btn")
                                .px(px(8.0))
                                .py(px(3.0))
                                .rounded(px(6.0))
                                .cursor_pointer()
                                .bg(p.bg_elevated)
                                .hover(move |s| s.bg(p.bg_hover))
                                .flex()
                                .items_center()
                                .gap(px(4.5))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    let ch = match this.tab {
                                        StudioTab::Kyc => LearnChapter::KycDefense,
                                        StudioTab::Live => LearnChapter::EngineRust,
                                        StudioTab::Photo | StudioTab::PoseBank => LearnChapter::Modes,
                                        _ => LearnChapter::Story,
                                    };
                                    this.open_learn_chapter(ch, cx);
                                }))
                                .child(lucide_icon(LucideIcon::BookOpen, 11.5, p.text_secondary))
                                .child(
                                    div()
                                        .text_size(px(10.5))
                                        .text_color(p.text_secondary)
                                        .child("Academy"),
                                ),
                        )
                    }),
            )
    }

    fn render_top_bar(&self, p: StudioPalette, cx: &mut Context<Self>) -> impl IntoElement {
        let model_label = self.status.model.clone();
        let engine_ready = self.status.boot_state == "ready";
        let active_tab = self.tab;

        TitleBar::new()
            .bg(p.bg_panel)
            .border_b_1()
            .border_color(p.border)
            .h(px(40.0))
            .child(
                div()
                    .w_full()
                    .h_full()
                    .flex()
                    .items_center()
                    .justify_between()
                    .px(px(12.0))
                    // Left: dock toggle + brand wordmark
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .id("toggle-dock-btn")
                                    .p(px(5.0))
                                    .rounded(px(6.0))
                                    .cursor_pointer()
                                    .hover(move |s| s.bg(p.bg_hover))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.show_dock = !this.show_dock;
                                        cx.notify();
                                    }))
                                    .child(lucide_icon(
                                        LucideIcon::PanelLeft,
                                        15.0,
                                        if self.show_dock { p.text_primary } else { p.text_muted },
                                    )),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(6.0))
                                    .child(lucide_icon(LucideIcon::ScanFace, 15.0, p.text_primary))
                                    .child(
                                        div()
                                            .text_size(px(13.0))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(p.text_primary)
                                            .child("Silicon-Face"),
                                    ),
                            ),
                    )
                    // Center: clean underline tabs (zero boxed borders)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .h_full()
                            .gap(px(2.0))
                            .children(StudioTab::ALL.into_iter().map(|tab| {
                                let is_active = tab == active_tab;
                                let fg = if is_active { p.text_primary } else { p.text_secondary };
                                div()
                                    .id(SharedString::from(format!("tab-{}", tab.label())))
                                    .h_full()
                                    .px(px(8.5))
                                    .flex_shrink_0()
                                    .flex()
                                    .items_center()
                                    .gap(px(5.0))
                                    .cursor_pointer()
                                    .border_b_2()
                                    .border_color(if is_active {
                                        p.text_primary
                                    } else {
                                        transparent_black()
                                    })
                                    .hover(move |s| s.text_color(p.text_primary))
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.switch_tab(tab, cx);
                                    }))
                                    .child(lucide_icon(tab.icon(), 14.0, fg))
                                    .child(
                                        div()
                                            .text_size(px(12.5))
                                            .font_weight(if is_active {
                                                FontWeight::MEDIUM
                                            } else {
                                                FontWeight::NORMAL
                                            })
                                            .text_color(fg)
                                            .child(tab.label()),
                                    )
                            })),
                    )
                    // Right: status dot + active checkpoint + theme + inspector toggle
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(6.0))
                                    .px(px(8.0))
                                    .py(px(3.5))
                                    .rounded(px(6.0))
                                    .bg(p.bg_elevated)
                                    .child(
                                        div()
                                            .size(px(6.0))
                                            .rounded_full()
                                            .bg(if engine_ready { p.success } else { p.warning }),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .text_color(p.text_secondary)
                                            .child(model_label),
                                    ),
                            )
                            .child(
                                div()
                                    .id("toggle-theme-btn")
                                    .p(px(5.0))
                                    .rounded(px(6.0))
                                    .cursor_pointer()
                                    .hover(move |s| s.bg(p.bg_hover))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.toggle_theme(cx);
                                    }))
                                    .child(lucide_icon(
                                        if p.is_dark {
                                            LucideIcon::Sun
                                        } else {
                                            LucideIcon::Moon
                                        },
                                        15.0,
                                        p.text_secondary,
                                    )),
                            )
                            .child(
                                div()
                                    .id("toggle-inspector-btn")
                                    .p(px(5.0))
                                    .rounded(px(6.0))
                                    .cursor_pointer()
                                    .hover(move |s| s.bg(p.bg_hover))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.show_inspector = !this.show_inspector;
                                        cx.notify();
                                    }))
                                    .child(lucide_icon(
                                        LucideIcon::PanelRight,
                                        15.0,
                                        if self.show_inspector {
                                            p.text_primary
                                        } else {
                                            p.text_muted
                                        },
                                    )),
                            ),
                    ),
            )
    }
}

impl Render for StudioApp {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = StudioPalette::from_app(cx);
        let toast = self.toast_msg.clone();

        div()
            .relative()
            .track_focus(&self.focus_handle)
            .size_full()
            .flex()
            .flex_col()
            .bg(p.bg_canvas)
            .text_color(p.text_primary)
            .on_action(cx.listener(|this, _: &QuitApp, _, cx| {
                this.state.shutdown();
                cx.quit();
            }))
            .on_action(cx.listener(|this, _: &TabLive, _, cx| this.switch_tab(StudioTab::Live, cx)))
            .on_action(cx.listener(|this, _: &TabCapture, _, cx| this.switch_tab(StudioTab::Capture, cx)))
            .on_action(cx.listener(|this, _: &TabPhoto, _, cx| this.switch_tab(StudioTab::Photo, cx)))
            .on_action(cx.listener(|this, _: &TabVideo, _, cx| this.switch_tab(StudioTab::Video, cx)))
            .on_action(cx.listener(|this, _: &TabPoseBank, _, cx| this.switch_tab(StudioTab::PoseBank, cx)))
            .on_action(cx.listener(|this, _: &TabReenact, _, cx| this.switch_tab(StudioTab::Reenact, cx)))
            .on_action(cx.listener(|this, _: &TabKyc, _, cx| this.switch_tab(StudioTab::Kyc, cx)))
            .on_action(cx.listener(|this, _: &TabLearn, _, cx| this.switch_tab(StudioTab::Learn, cx)))
            .on_action(cx.listener(|this, _: &ToggleLiveKey, window, cx| {
                if this.tab == StudioTab::Live {
                    this.toggle_live(cx);
                } else if this.tab == StudioTab::Reenact {
                    this.toggle_reenact_live(window, cx);
                }
            }))
            .on_action(cx.listener(|this, _: &ToggleVirtualCamKey, _, cx| {
                this.toggle_virtual_cam(cx);
            }))
            .on_action(cx.listener(|this, _: &ToggleSplitKey, _, cx| this.toggle_split(cx)))
            .on_action(cx.listener(|this, _: &ToggleInspectorKey, _, cx| {
                this.show_inspector = !this.show_inspector;
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &ToggleLearnGuideKey, _, cx| {
                this.toggle_learn_guide(cx);
            }))
            .on_action(cx.listener(|this, _: &ToggleThemeKey, _, cx| this.toggle_theme(cx)))
            .on_action(cx.listener(|this, _: &QuickActionKey, window, cx| match this.tab {
                StudioTab::Photo => {
                    if let Some(s) = this.state.samples.iter().find(|s| s.kind == "target").cloned() {
                        if let Ok(bytes) = std::fs::read(&s.path) {
                            this.run_photo_swap_bytes(s.name, bytes, window, cx);
                        }
                    }
                }
                StudioTab::Reenact => {
                    this.run_default_reenact_demo(window, cx);
                }
                StudioTab::Kyc => {
                    this.run_static_kyc_sample(window, cx);
                }
                _ => {}
            }))
            .child(self.render_top_bar(p, cx))
            .when(self.tab != StudioTab::Learn && self.tab != StudioTab::Reenact, |el| {
                el.child(self.render_mode_switcher_bar(p, cx))
            })
            // 3-Column Studio Body (full-bleed editorial canvas on Learn Academy tab)
            .child(
                div()
                    .flex_1()
                    .w_full()
                    .min_h_0()
                    .flex()
                    .flex_row()
                    .when(self.show_dock && self.tab != StudioTab::Learn, |el| {
                        el.child(self.render_identity_dock(p, cx))
                    })
                    .child(match self.tab {
                        StudioTab::Live => self.render_live_stage(p, cx).into_any_element(),
                        StudioTab::Capture => self.render_capture_stage(p, cx).into_any_element(),
                        StudioTab::Photo => self.render_photo_stage(p, cx).into_any_element(),
                        StudioTab::Video => self.render_video_stage(p, cx).into_any_element(),
                        StudioTab::PoseBank => self.render_pose_bank_stage(p, cx).into_any_element(),
                        StudioTab::Reenact => self.render_reenact_stage(p, cx).into_any_element(),
                        StudioTab::Kyc => self.render_kyc_stage(p, cx).into_any_element(),
                        StudioTab::Learn => self.render_learn_stage(p, cx).into_any_element(),
                    })
                    .when(self.show_inspector && self.tab != StudioTab::Learn, |el| {
                        if self.tab == StudioTab::Reenact {
                            el.child(self.render_reenact_inspector(p, cx))
                        } else {
                            el.child(self.render_inspector(p, cx))
                        }
                    }),
            )
            // Global toast banner (bottom-right of main stage, never overlaps Inspector/Preset)
            .when_some(toast, |el, (msg, is_err)| {
                let right_offset = if self.show_inspector { px(308.0) } else { px(16.0) };
                el.child(
                    div()
                        .id("global-toast")
                        .absolute()
                        .bottom(px(64.0))
                        .right(right_offset)
                        .px(px(12.0))
                        .py(px(7.0))
                        .rounded(px(8.0))
                        .cursor_pointer()
                        .bg(if is_err { p.danger } else { p.bg_elevated })
                        .border_1()
                        .border_color(if is_err { p.danger } else { p.border })
                        .flex()
                        .items_center()
                        .gap(px(8.0))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.toast_msg = None;
                            cx.notify();
                        }))
                        .child(
                            div()
                                .text_size(px(12.0))
                                .text_color(if is_err { rgb(0xFFFFFF).into() } else { p.text_primary })
                                .child(msg),
                        )
                        .child(lucide_icon(
                            LucideIcon::X,
                            12.0,
                            if is_err { rgb(0xFFFFFF).into() } else { p.text_muted },
                        )),
                )
            })
    }
}

/// Launch the 100% native Rust + Apple Metal GPUI desktop Studio app (zero WKWebView, zero Electron).
pub fn run_gpui_app(cfg: PipelineConfig, initial_source: Option<&Path>) -> Result<()> {
    let state = AppState::spawn_desktop_engine(cfg, initial_source)?;
    let cleanup_state = state.clone();

    gpui_kit::application()
        .with_assets(AllAssets)
        .run(move |cx| {
            gpui_kit::init(cx);
            Theme::change(ThemeMode::Dark, None, cx);
            cx.bind_keys([
                KeyBinding::new("cmd-q", QuitApp, None),
                KeyBinding::new("1", TabLive, None),
                KeyBinding::new("2", TabCapture, None),
                KeyBinding::new("3", TabPhoto, None),
                KeyBinding::new("4", TabVideo, None),
                KeyBinding::new("5", TabPoseBank, None),
                KeyBinding::new("6", TabReenact, None),
                KeyBinding::new("7", TabKyc, None),
                KeyBinding::new("8", TabLearn, None),
                KeyBinding::new("space", ToggleLiveKey, None),
                KeyBinding::new("v", ToggleVirtualCamKey, None),
                KeyBinding::new("s", ToggleSplitKey, None),
                KeyBinding::new("i", ToggleInspectorKey, None),
                KeyBinding::new("g", ToggleLearnGuideKey, None),
                KeyBinding::new("t", ToggleThemeKey, None),
                KeyBinding::new("r", QuickActionKey, None),
            ]);
            cx.on_action(|_: &QuitApp, cx| cx.quit());

            let bounds = Bounds::centered(None, size(px(1360.0), px(860.0)), cx);
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                window_min_size: Some(size(px(1020.0), px(660.0))),
                ..TitleBar::window_options()
            };

            let app_state = state.clone();
            let (_, view) = gpui_kit::open_window(options, cx, |window, cx| {
                cx.new(|cx| StudioApp::new(app_state, window, cx))
            })
            .expect("Failed to open Silicon-Face GPUI Metal window");

            // Focus root view so keyboard shortcuts (1..6, Space, S, I, T) work immediately
            let focus = view.read(cx).focus_handle.clone();
            if let Some(win) = cx.windows().first().copied() {
                let _ = win.update(cx, |_, window, cx| {
                    window.focus(&focus, cx);
                });
            }
            cx.activate(true);
        });

    cleanup_state.shutdown();
    Ok(())
}
