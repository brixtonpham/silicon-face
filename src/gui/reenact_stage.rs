use crate::gui::helpers::{StudioPalette, lucide_icon, rgb_to_render_image};
use crate::gui::{StudioApp, StudioTab};
use crate::live_portrait::{
    LpDeviceInfo, ReenactFraming, ReenactRegion, ReenactSettings, ReenactTier, ReenactTimings,
};
use gpui_kit::assets::IconName as LucideIcon;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

pub struct ReenactStageState {
    pub live_mode: bool,
    pub settings: ReenactSettings,
    pub info: Option<LpDeviceInfo>,
    pub live_frame: Option<Arc<RenderImage>>,
    pub last_live_seq: u64,
    pub live_fps: f64,
    pub last_timings: Option<ReenactTimings>,
    // Photo-to-Photo showcase state
    pub driving_id: Option<String>,
    pub driving_name: Option<String>,
    pub driving_bytes: Option<Vec<u8>>,
    pub src_img: Option<Arc<RenderImage>>,
    pub drv_img: Option<Arc<RenderImage>>,
    pub out_img: Option<Arc<RenderImage>>,
    pub out_rgb: Option<(Vec<u8>, u32, u32)>,
    pub zoom_output_only: bool,
    pub busy: bool,
    /// Set true when the user clicks a different Source Identity in the left dock
    /// so Photo Test automatically re-renders in 1 click without extra taps.
    pub pending_source_refresh: bool,
    /// Optional 3-2-1 countdown before grabbing a pixel-exact empty room plate in Live Webcam.
    pub room_bg_countdown: Option<u8>,
}

impl Default for ReenactStageState {
    fn default() -> Self {
        Self {
            live_mode: false,
            settings: ReenactSettings::default(),
            info: None,
            live_frame: None,
            last_live_seq: 0,
            live_fps: 0.0,
            last_timings: None,
            driving_id: None,
            driving_name: None,
            driving_bytes: None,
            src_img: None,
            drv_img: None,
            out_img: None,
            out_rgb: None,
            zoom_output_only: false,
            busy: false,
            pending_source_refresh: false,
            room_bg_countdown: None,
        }
    }
}

impl StudioApp {
    pub fn apply_reenact_settings(
        &mut self,
        settings: ReenactSettings,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.reenact.settings = settings;
        self.state.update_reenact_settings(settings);
        if !self.reenact.live_mode {
            if let (Some(name), Some(bytes)) = (
                self.reenact.driving_name.clone(),
                self.reenact.driving_bytes.clone(),
            ) {
                let did = self.reenact.driving_id.clone();
                if !self.reenact.busy {
                    self.run_reenact_photo_bytes(did, name, bytes, window, cx);
                    return;
                }
            }
        }
        cx.notify();
    }

    pub fn run_reenact_photo_bytes(
        &mut self,
        driving_id: Option<String>,
        name: String,
        bytes: Vec<u8>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.reenact.live_mode = false;
        self.reenact.driving_id = driving_id;
        self.reenact.driving_name = Some(name);
        self.reenact.driving_bytes = Some(bytes.clone());
        self.reenact.pending_source_refresh = false;
        self.reenact.busy = true;
        cx.notify();

        let state = self.state.clone();
        cx.spawn_in(window, async move |weak, cx| {
            let res = cx
                .background_executor()
                .spawn(async move { state.reenact_photo_bytes(&bytes) })
                .await;
            let _ = weak.update_in(cx, |this, window, cx| {
                this.reenact.busy = false;
                match res {
                    Ok((src_rgb, sw, sh, drv_rgb, dw, dh, out_rgb, ow, oh, timings, info)) => {
                        let s_im = rgb_to_render_image(&src_rgb, sw, sh);
                        let d_im = rgb_to_render_image(&drv_rgb, dw, dh);
                        let o_im = rgb_to_render_image(&out_rgb, ow, oh);
                        if let Some(old) = std::mem::replace(&mut this.reenact.src_img, s_im) {
                            let _ = window.drop_image(old);
                        }
                        if let Some(old) = std::mem::replace(&mut this.reenact.drv_img, d_im) {
                            let _ = window.drop_image(old);
                        }
                        if let Some(old) = std::mem::replace(&mut this.reenact.out_img, o_im) {
                            let _ = window.drop_image(old);
                        }
                        this.reenact.out_rgb = Some((out_rgb, ow, oh));
                        this.reenact.last_timings = Some(timings);
                        this.reenact.info = Some(info);
                        let tier_lbl = if timings.tier == 0 {
                            "Turbo 28M"
                        } else {
                            "Studio 101M"
                        };
                        this.show_toast(
                            format!("Full-Head ({tier_lbl}) rendered in {:.1} ms", timings.total_ms),
                            false,
                        );
                    }
                    Err(e) => {
                        this.show_toast(format!("Full-Head failed: {e}"), true);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn run_default_reenact_demo(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let s_opt = self
            .state
            .samples
            .iter()
            .find(|s| s.id == "tgt_user_3q")
            .or_else(|| self.state.samples.iter().find(|s| s.kind == "target"))
            .cloned();
        if let Some(s) = s_opt {
            if let Ok(bytes) = std::fs::read(&s.path) {
                self.run_reenact_photo_bytes(Some(s.id), s.name, bytes, window, cx);
            }
        }
    }

    pub fn toggle_reenact_live(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.state.reenact_running.load(Ordering::Relaxed) {
            self.state.stop_reenact_live();
            self.reenact.live_fps = 0.0;
            self.show_toast("Full-Head Live stopped".into(), false);
            cx.notify();
            return;
        }
        self.reenact.live_mode = true;
        self.reenact.busy = true;
        cx.notify();
        let state = self.state.clone();
        let cam_idx = self.selected_camera;
        cx.spawn_in(window, async move |weak, cx| {
            let res = cx
                .background_executor()
                .spawn(async move {
                    let info = state.ensure_lp_engine()?;
                    state.start_reenact_live(cam_idx)?;
                    Ok::<LpDeviceInfo, anyhow::Error>(info)
                })
                .await;
            let _ = weak.update_in(cx, |this, _, cx| {
                this.reenact.busy = false;
                match res {
                    Ok(info) => {
                        this.reenact.info = Some(info);
                        let pipe_lbl = if info.ane_decoder_ok {
                            format!("3-Stage ANE||GPU (PSNR {:.1} dB)", info.ane_decoder_psnr)
                        } else {
                            "Dual-Queue GPU".into()
                        };
                        this.show_toast(format!("Full-Head Live active · {pipe_lbl}"), false);
                    }
                    Err(e) => {
                        this.show_toast(format!("Full-Head Live failed: {e}"), true);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn toggle_room_bg_plate(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.state.reenact_running.load(Ordering::Relaxed) {
            self.show_toast("Start Live Webcam first to capture your empty room background.".into(), true);
            cx.notify();
            return;
        }
        // Click again during countdown -> snap immediately!
        if self.reenact.room_bg_countdown.is_some() {
            self.reenact.room_bg_countdown = None;
            self.state.request_capture_room_plate();
            self.show_toast("Clean Room Background captured!".into(), false);
            cx.notify();
            return;
        }
        if self.state.reenact_has_room_plate.load(Ordering::Relaxed) {
            self.state.clear_room_plate();
            self.show_toast("Cleared Room Background plate (using dynamic wall fill)".into(), false);
            cx.notify();
            return;
        }
        // Start ergonomic 3-second countdown so user can lean aside for an empty room frame
        self.reenact.room_bg_countdown = Some(3);
        self.show_toast("Lean aside for 3 seconds to capture clean room background…".into(), false);
        cx.notify();
        cx.spawn_in(window, async move |weak, cx| {
            for next in [2u8, 1u8, 0u8] {
                cx.background_executor().timer(Duration::from_secs(1)).await;
                let keep_going = weak
                    .update_in(cx, |this, _, cx| {
                        if this.reenact.room_bg_countdown.is_none()
                            || !this.state.reenact_running.load(Ordering::Relaxed)
                        {
                            this.reenact.room_bg_countdown = None;
                            return false;
                        }
                        if next == 0 {
                            this.reenact.room_bg_countdown = None;
                            this.state.request_capture_room_plate();
                            this.show_toast("Clean Room Background locked! Lean back in.".into(), false);
                            cx.notify();
                            false
                        } else {
                            this.reenact.room_bg_countdown = Some(next);
                            cx.notify();
                            true
                        }
                    })
                    .unwrap_or(false);
                if !keep_going {
                    break;
                }
            }
        })
        .detach();
    }

    pub fn prompt_choose_driving_photo(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Choose Driving Pose Photo".into()),
        });
        cx.spawn_in(window, async move |weak, cx| {
            if let Ok(Ok(Some(paths))) = rx.await {
                if let Some(path) = paths.into_iter().next() {
                    if let Ok(bytes) = std::fs::read(&path) {
                        let name = path
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("driving.jpg")
                            .to_string();
                        let _ = weak.update_in(cx, |this, window, cx| {
                            this.run_reenact_photo_bytes(None, name, bytes, window, cx);
                        });
                    }
                }
            }
        })
        .detach();
    }

    pub fn prompt_save_reenact_photo(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let rgb_opt = if self.reenact.live_mode {
            let slot = self.state.reenact_direct_frame.lock().unwrap();
            if !slot.latest_rgb.is_empty() && slot.width > 0 && slot.height > 0 {
                Some((slot.latest_rgb.clone(), slot.width, slot.height))
            } else {
                None
            }
        } else {
            self.reenact.out_rgb.clone()
        };
        let Some((rgb, w, h)) = rgb_opt else {
            self.show_toast("Render a Full-Head frame first before saving.".into(), true);
            cx.notify();
            return;
        };
        let home = PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into()));
        let dir = home.join("Desktop");
        let rx = cx.prompt_for_new_path(&dir, Some("silicon-face-fullhead.png"));
        cx.spawn_in(window, async move |weak, cx| {
            if let Ok(Ok(Some(dest))) = rx.await {
                let res: anyhow::Result<()> = (|| {
                    let img = image::ImageBuffer::<image::Rgb<u8>, Vec<u8>>::from_raw(w, h, rgb)
                        .ok_or_else(|| anyhow::anyhow!("Invalid RGB buffer"))?;
                    img.save(&dest)?;
                    Ok(())
                })();
                let _ = weak.update_in(cx, |this, _, cx| {
                    match res {
                        Ok(()) => this.show_toast(format!("Saved {}", dest.display()), false),
                        Err(e) => this.show_toast(format!("Save failed: {e}"), true),
                    }
                    cx.notify();
                });
            }
        })
        .detach();
    }

    /// Clean, spacious Full-Head center stage (all tuning lives in the dedicated right Inspector).
    pub fn render_reenact_stage(&self, p: StudioPalette, cx: &mut Context<Self>) -> impl IntoElement {
        let cfg = self.reenact.settings;
        let is_live_mode = self.reenact.live_mode;
        let is_streaming = self.state.reenact_running.load(Ordering::Relaxed);
        let busy = self.reenact.busy;
        let timings = self.reenact.last_timings;
        let vcam_want = self.state.virtual_cam_want.load(Ordering::Relaxed);
        let vcam_active = self.status.virtual_cam_active;
        let mirror_on = self.state.live_mirror.load(Ordering::Relaxed);
        let cam_name = self
            .status
            .cameras
            .get(self.selected_camera as usize)
            .cloned()
            .unwrap_or_else(|| "No Camera".into());

        let active_src_name = self
            .status
            .source_views
            .first()
            .map(|v| v.name.clone())
            .unwrap_or_else(|| "Sample A".into());

        let target_samples: Vec<_> = self
            .state
            .samples
            .iter()
            .filter(|s| s.kind == "target")
            .cloned()
            .collect();

        // Stock ONNX CoreML EP baseline measured on M3 Max = 1,359.7 ms (0.74 FPS)
        let speedup_txt = timings.map(|t| {
            let eff_ms = if is_streaming && self.reenact.live_fps > 0.5 {
                1000.0 / self.reenact.live_fps as f32
            } else {
                t.total_ms.max(1.0)
            };
            format!("{:.1}x vs ONNX", 1359.7 / eff_ms)
        });

        div()
            .flex_1()
            .h_full()
            .min_w_0()
            .flex()
            .flex_col()
            .bg(p.bg_viewport)
            // Single sleek 44px Full-Head Header Bar (zero double-stacked headers!)
            .child(
                div()
                    .h(px(44.0))
                    .w_full()
                    .min_w_0()
                    .px(px(14.0))
                    .bg(p.bg_panel)
                    .border_b_1()
                    .border_color(p.border)
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(10.0))
                    // Left: Photo Test | Live Webcam switch
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(10.0))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .p(px(2.0))
                                    .rounded(px(7.0))
                                    .bg(p.bg_canvas)
                                    .border_1()
                                    .border_color(p.border)
                                    .child(
                                        div()
                                            .id("fh-mode-photo")
                                            .px(px(11.0))
                                            .py(px(4.0))
                                            .rounded(px(5.0))
                                            .cursor_pointer()
                                            .bg(if !is_live_mode {
                                                p.accent
                                            } else {
                                                transparent_black()
                                            })
                                            .text_size(px(11.5))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(if !is_live_mode {
                                                rgb(0xFFFFFF).into()
                                            } else {
                                                p.text_secondary
                                            })
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                if this.state.reenact_running.load(Ordering::Relaxed) {
                                                    this.state.stop_reenact_live();
                                                }
                                                this.reenact.live_mode = false;
                                                cx.notify();
                                            }))
                                            .child("Photo Test"),
                                    )
                                    .child(
                                        div()
                                            .id("fh-mode-live")
                                            .px(px(11.0))
                                            .py(px(4.0))
                                            .rounded(px(5.0))
                                            .cursor_pointer()
                                            .bg(if is_live_mode {
                                                p.accent
                                            } else {
                                                transparent_black()
                                            })
                                            .text_size(px(11.5))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(if is_live_mode {
                                                rgb(0xFFFFFF).into()
                                            } else {
                                                p.text_secondary
                                            })
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.reenact.live_mode = true;
                                                cx.notify();
                                            }))
                                            .child("Live Webcam"),
                                    ),
                            )
                            // Active Source indicator (reminds user left dock picks Source Identity!)
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(6.0))
                                    .px(px(9.0))
                                    .py(px(4.0))
                                    .rounded(px(6.0))
                                    .bg(p.bg_canvas)
                                    .border_1()
                                    .border_color(p.border_subtle)
                                    .child(div().size(px(6.0)).rounded_full().bg(p.success))
                                    .child(
                                        div()
                                            .text_size(px(11.0))
                                            .text_color(p.text_secondary)
                                            .child(format!("Source: {active_src_name}")),
                                    ),
                            ),
                    )
                    // Right: Quick 1-click Tier pill + View toggle
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .id("fh-quick-tier-pill")
                                    .px(px(9.0))
                                    .py(px(4.0))
                                    .rounded(px(6.0))
                                    .cursor_pointer()
                                    .bg(if cfg.tier == ReenactTier::Turbo {
                                        hsla(0.10, 0.85, 0.45, 0.20)
                                    } else {
                                        hsla(0.62, 0.74, 0.48, 0.22)
                                    })
                                    .border_1()
                                    .border_color(if cfg.tier == ReenactTier::Turbo {
                                        p.warning
                                    } else {
                                        p.accent
                                    })
                                    .text_size(px(11.0))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(if cfg.tier == ReenactTier::Turbo {
                                        p.warning
                                    } else {
                                        p.accent
                                    })
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        let mut s = this.reenact.settings;
                                        s.tier = if s.tier == ReenactTier::Turbo {
                                            ReenactTier::Studio
                                        } else {
                                            ReenactTier::Turbo
                                        };
                                        this.apply_reenact_settings(s, window, cx);
                                    }))
                                    .child(if cfg.tier == ReenactTier::Turbo {
                                        "Turbo 28M · Slop / Draft"
                                    } else {
                                        "Studio 101M · Best ID"
                                    }),
                            )
                            .when(!is_live_mode && self.reenact.out_img.is_some(), |el| {
                                el.child(
                                    div()
                                        .id("fh-toggle-zoom")
                                        .px(px(9.0))
                                        .py(px(4.0))
                                        .rounded(px(6.0))
                                        .cursor_pointer()
                                        .bg(if self.reenact.zoom_output_only {
                                            p.accent
                                        } else {
                                            p.bg_elevated
                                        })
                                        .border_1()
                                        .border_color(p.border)
                                        .text_size(px(11.0))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(if self.reenact.zoom_output_only {
                                            rgb(0xFFFFFF).into()
                                        } else {
                                            p.text_primary
                                        })
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.reenact.zoom_output_only = !this.reenact.zoom_output_only;
                                            cx.notify();
                                        }))
                                        .child(if self.reenact.zoom_output_only {
                                            "3-Panel View"
                                        } else {
                                            "Zoom Output"
                                        }),
                                )
                            }),
                    ),
            )
            // Center Viewport
            .child(
                div()
                    .relative()
                    .flex_1()
                    .w_full()
                    .min_h_0()
                    .min_w_0()
                    .flex()
                    .items_center()
                    .justify_center()
                    .overflow_hidden()
                    .p(px(16.0))
                    // LIVE WEBCAM VIEWPORT
                    .when(is_live_mode, |vp| {
                        vp.when_some(self.reenact.live_frame.clone(), |el, frame| {
                            el.child(
                                img(frame)
                                    .w_full()
                                    .h_full()
                                    .object_fit(ObjectFit::Contain),
                            )
                        })
                        .when(self.reenact.live_frame.is_none(), |el| {
                            el.child(
                                div()
                                    .max_w(px(480.0))
                                    .p(px(26.0))
                                    .rounded(px(14.0))
                                    .bg(p.bg_panel)
                                    .border_1()
                                    .border_color(p.border)
                                    .flex()
                                    .flex_col()
                                    .items_center()
                                    .gap(px(12.0))
                                    .child(lucide_icon(LucideIcon::Sparkles, 30.0, p.accent))
                                    .child(
                                        div()
                                            .text_size(px(16.0))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(p.text_primary)
                                            .child("Live Full-Head Webcam (ANE || GPU)"),
                                    )
                                    .child(
                                        div()
                                            .text_center()
                                            .text_size(px(12.5))
                                            .text_color(p.text_secondary)
                                            .child("Drive 100% of the Source Identity's hair, skull, ears, jaw, and skin directly from your webcam. Runs LPMotion + SPADE on Apple Neural Engine concurrently with Warping on Metal GPU (~34 FPS on M3 Max)."),
                                    )
                                    .child(
                                        div()
                                            .id("fh-start-live-cta")
                                            .mt(px(4.0))
                                            .px(px(20.0))
                                            .py(px(9.5))
                                            .rounded(px(8.0))
                                            .cursor_pointer()
                                            .bg(p.accent)
                                            .text_size(px(12.5))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(rgb(0xFFFFFF))
                                            .on_click(cx.listener(|this, _, window, cx| {
                                                this.toggle_reenact_live(window, cx);
                                            }))
                                            .child(if busy {
                                                "Warming Up CoreML ANE || GPU…"
                                            } else {
                                                "Start Live Full-Head (Space)"
                                            }),
                                    ),
                            )
                        })
                    })
                    // PHOTO-TO-PHOTO VIEWPORT
                    .when(!is_live_mode, |vp| {
                        let has_out = self.reenact.out_img.is_some();
                        vp.when(has_out && self.reenact.zoom_output_only, |el| {
                            el.when_some(self.reenact.out_img.clone(), |e2, out_im| {
                                e2.child(
                                    div()
                                        .id("fh-zoom-click-back")
                                        .size_full()
                                        .cursor_pointer()
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.reenact.zoom_output_only = false;
                                            cx.notify();
                                        }))
                                        .child(
                                            img(out_im)
                                                .w_full()
                                                .h_full()
                                                .object_fit(ObjectFit::Contain),
                                        ),
                                )
                            })
                        })
                        .when(has_out && !self.reenact.zoom_output_only, |el| {
                            let tier_title = if cfg.tier == ReenactTier::Turbo {
                                "100% Full-Head · Turbo 28M"
                            } else {
                                "100% Full-Head · Studio 101M"
                            };
                            let framing_sub = match cfg.framing {
                                ReenactFraming::LiveBgSwap => "Live Background + Lighting Swap",
                                ReenactFraming::Full512 => "512x512 Full Portrait",
                                ReenactFraming::SourcePasteBack => "Source Portrait Paste-Back",
                            };
                            el.child(
                                div()
                                    .size_full()
                                    .flex()
                                    .flex_row()
                                    .gap(px(12.0))
                                    .child(Self::render_fh_card(
                                        "1. Source Identity",
                                        "100% Hair · Skull · Skin",
                                        self.reenact.src_img.clone(),
                                        p,
                                        false,
                                    ))
                                    .child(Self::render_fh_card(
                                        "2. Driving Pose",
                                        self.reenact.driving_name.as_deref().unwrap_or("Target"),
                                        self.reenact.drv_img.clone(),
                                        p,
                                        false,
                                    ))
                                    .child(
                                        div()
                                            .id("fh-out-card-zoom")
                                            .flex_1()
                                            .h_full()
                                            .min_w_0()
                                            .min_h_0()
                                            .cursor_pointer()
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.reenact.zoom_output_only = true;
                                                cx.notify();
                                            }))
                                            .child(Self::render_fh_card(
                                                tier_title,
                                                framing_sub,
                                                self.reenact.out_img.clone(),
                                                p,
                                                true,
                                            )),
                                    ),
                            )
                        })
                        .when(!has_out, |el| {
                            el.child(
                                div()
                                    .max_w(px(500.0))
                                    .p(px(26.0))
                                    .rounded(px(14.0))
                                    .bg(p.bg_panel)
                                    .border_1()
                                    .border_color(p.border)
                                    .flex()
                                    .flex_col()
                                    .items_center()
                                    .gap(px(14.0))
                                    .child(lucide_icon(LucideIcon::Sparkles, 32.0, p.accent))
                                    .child(
                                        div()
                                            .text_size(px(16.0))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(p.text_primary)
                                            .child("100% Full-Head Portrait Reenactment"),
                                    )
                                    .child(
                                        div()
                                            .text_center()
                                            .text_size(px(12.5))
                                            .text_color(p.text_secondary)
                                            .child("Preserves 100% of the Source Identity's hair, skull shape, ears, jaw, and skin by warping a cached 3D neural volume on Apple Silicon (CoreML ANE || GPU + Pure Rust NEON + Metal). Pick any subject on the left and test below:"),
                                    )
                                    // Two clear, non-duplicated primary paths (Photo Demo vs Live Webcam)
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .justify_center()
                                            .gap(px(10.0))
                                            .child(
                                                div()
                                                    .id("fh-welcome-demo-3q")
                                                    .px(px(16.0))
                                                    .py(px(9.0))
                                                    .rounded(px(8.0))
                                                    .cursor_pointer()
                                                    .bg(p.accent)
                                                    .text_size(px(12.5))
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(rgb(0xFFFFFF))
                                                    .on_click(cx.listener(|this, _, window, cx| {
                                                        this.run_default_reenact_demo(window, cx);
                                                    }))
                                                    .child("Try 3/4 Pose Demo (R)"),
                                            )
                                            .child(
                                                div()
                                                    .id("fh-welcome-live")
                                                    .px(px(16.0))
                                                    .py(px(9.0))
                                                    .rounded(px(8.0))
                                                    .cursor_pointer()
                                                    .bg(hsla(0.38, 0.72, 0.34, 0.92))
                                                    .text_size(px(12.5))
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(rgb(0xFFFFFF))
                                                    .on_click(cx.listener(|this, _, window, cx| {
                                                        this.toggle_reenact_live(window, cx);
                                                    }))
                                                    .child("Start Live Webcam (34 FPS)"),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .id("fh-welcome-choose")
                                            .px(px(12.0))
                                            .py(px(5.0))
                                            .rounded(px(6.0))
                                            .cursor_pointer()
                                            .text_size(px(11.5))
                                            .text_color(p.text_muted)
                                            .hover(move |s| s.text_color(p.text_primary))
                                            .on_click(cx.listener(|this, _, window, cx| {
                                                this.prompt_choose_driving_photo(window, cx);
                                            }))
                                            .child("Or choose a custom driving photo from disk…"),
                                    ),
                            )
                        })
                    })
                    // Floating Top-Left Live HUD Pill (only when active/rendered)
                    .when(is_streaming || (timings.is_some() && self.reenact.zoom_output_only), |vp| {
                        let hud_txt = if is_streaming {
                            let ms = timings.map(|t| t.total_ms).unwrap_or(0.0);
                            format!("{:.1} FPS · {:.1} ms", self.reenact.live_fps, ms)
                        } else if let Some(t) = timings {
                            format!("{:.1} ms", t.total_ms)
                        } else {
                            String::new()
                        };
                        vp.child(
                            div()
                                .absolute()
                                .top(px(16.0))
                                .left(px(16.0))
                                .px(px(10.0))
                                .py(px(5.0))
                                .rounded(px(8.0))
                                .bg(hsla(0.0, 0.0, 0.04, 0.78))
                                .border_1()
                                .border_color(hsla(0.0, 0.0, 1.0, 0.12))
                                .flex()
                                .items_center()
                                .gap(px(8.0))
                                .child(
                                    div()
                                        .size(px(7.0))
                                        .rounded_full()
                                        .bg(if is_streaming { p.success } else { p.accent }),
                                )
                                .child(
                                    div()
                                        .text_size(px(11.5))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(rgb(0xF3F4F6))
                                        .child(hud_txt),
                                )
                                .when_some(speedup_txt.clone(), |el, sp| {
                                    el.child(
                                        div()
                                            .px(px(6.0))
                                            .py(px(1.5))
                                            .rounded(px(4.0))
                                            .bg(hsla(0.38, 0.72, 0.34, 0.88))
                                            .text_size(px(10.0))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(rgb(0xFFFFFF))
                                            .child(sp),
                                    )
                                })
                                .when(vcam_active && is_streaming, |el| {
                                    el.child(
                                        div()
                                            .px(px(6.0))
                                            .py(px(1.5))
                                            .rounded(px(4.0))
                                            .bg(p.accent)
                                            .text_size(px(10.0))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(rgb(0xFFFFFF))
                                            .child("VIRTUAL CAM"),
                                    )
                                }),
                        )
                    })
                    .when(busy, |vp| {
                        vp.child(
                            div()
                                .absolute()
                                .bottom(px(18.0))
                                .right(px(18.0))
                                .px(px(12.0))
                                .py(px(7.0))
                                .rounded(px(8.0))
                                .bg(hsla(0.0, 0.0, 0.05, 0.88))
                                .border_1()
                                .border_color(p.accent)
                                .text_size(px(11.5))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(rgb(0xF3F4F6))
                                .child("Running Apple CoreML ANE || GPU + Metal…"),
                        )
                    }),
            )
            // Clean 52px Docked Action Footer (zero clipped text, clear active states)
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
                    .when(!is_live_mode, |ft| {
                        ft.child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(6.0))
                                .child(
                                    div()
                                        .text_size(px(11.0))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(p.text_muted)
                                        .mr(px(2.0))
                                        .child("DRIVING:"),
                                )
                                .children(target_samples.iter().take(3).cloned().map(|s| {
                                    let sid = format!("fh-bar-sample-{}", s.id);
                                    let is_cur = self.reenact.driving_id.as_deref() == Some(s.id.as_str());
                                    let id_val = s.id.clone();
                                    let sname = s.name.clone();
                                    let spath = s.path.clone();
                                    let short_lbl = if s.id == "tgt_user_3q" {
                                        "3/4 Pose"
                                    } else if s.id == "tgt_user" {
                                        "Frontal"
                                    } else {
                                        s.name.as_str()
                                    };
                                    div()
                                        .id(SharedString::from(sid))
                                        .px(px(10.0))
                                        .py(px(5.0))
                                        .rounded(px(6.0))
                                        .cursor_pointer()
                                        .bg(if is_cur { p.accent } else { p.bg_elevated })
                                        .border_1()
                                        .border_color(if is_cur { p.accent } else { p.border })
                                        .text_size(px(11.5))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(if is_cur {
                                            rgb(0xFFFFFF).into()
                                        } else {
                                            p.text_primary
                                        })
                                        .on_click(cx.listener(move |this, _, window, cx| {
                                            if let Ok(bytes) = std::fs::read(&spath) {
                                                this.run_reenact_photo_bytes(
                                                    Some(id_val.clone()),
                                                    sname.clone(),
                                                    bytes,
                                                    window,
                                                    cx,
                                                );
                                            }
                                        }))
                                        .child(short_lbl.to_string())
                                }))
                                .child(
                                    div()
                                        .id("fh-choose-drv")
                                        .px(px(10.0))
                                        .py(px(5.0))
                                        .rounded(px(6.0))
                                        .cursor_pointer()
                                        .bg(p.bg_canvas)
                                        .border_1()
                                        .border_color(p.border)
                                        .text_size(px(11.5))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(p.text_secondary)
                                        .on_click(cx.listener(|this, _, window, cx| {
                                            this.prompt_choose_driving_photo(window, cx);
                                        }))
                                        .child("Choose Photo…"),
                                ),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(8.0))
                                .when(self.reenact.out_rgb.is_some(), |r| {
                                    r.child(
                                        div()
                                            .id("fh-save-png")
                                            .px(px(11.0))
                                            .py(px(6.0))
                                            .rounded(px(7.0))
                                            .cursor_pointer()
                                            .bg(p.bg_elevated)
                                            .border_1()
                                            .border_color(p.border)
                                            .text_size(px(11.5))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(p.text_primary)
                                            .on_click(cx.listener(|this, _, window, cx| {
                                                this.prompt_save_reenact_photo(window, cx);
                                            }))
                                            .child("Save PNG"),
                                    )
                                    .child(
                                        div()
                                            .id("fh-audit-kyc")
                                            .px(px(11.0))
                                            .py(px(6.0))
                                            .rounded(px(7.0))
                                            .cursor_pointer()
                                            .bg(p.accent)
                                            .text_size(px(11.5))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(rgb(0xFFFFFF))
                                            .on_click(cx.listener(|this, _, window, cx| {
                                                if let Some((rgb, w, h)) = this.reenact.out_rgb.clone() {
                                                    if let Ok(jpeg) =
                                                        crate::server::encode_rgb_jpeg(&rgb, w, h, 95)
                                                    {
                                                        let label = this
                                                            .reenact
                                                            .driving_name
                                                            .clone()
                                                            .unwrap_or_else(|| "Full-Head".into());
                                                        this.switch_tab(StudioTab::Kyc, cx);
                                                        this.run_static_kyc_prebuilt_jpeg(
                                                            jpeg, label, window, cx,
                                                        );
                                                    }
                                                }
                                            }))
                                            .child("Audit in Anti-Deepfake"),
                                    )
                                }),
                        )
                    })
                    .when(is_live_mode, |ft| {
                        ft.child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(7.0))
                                .child(
                                    div()
                                        .id("fh-cam-cycle")
                                        .px(px(10.0))
                                        .py(px(5.0))
                                        .rounded(px(6.0))
                                        .cursor_pointer()
                                        .bg(p.bg_elevated)
                                        .border_1()
                                        .border_color(p.border)
                                        .text_size(px(11.5))
                                        .text_color(p.text_primary)
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            let n = this.status.cameras.len();
                                            if n > 0 {
                                                this.selected_camera =
                                                    ((this.selected_camera + 1) as usize % n) as i32;
                                                cx.notify();
                                            }
                                        }))
                                        .child(format!("Cam: {cam_name}")),
                                )
                                .child(
                                    div()
                                        .id("fh-mirror-toggle")
                                        .px(px(9.0))
                                        .py(px(5.0))
                                        .rounded(px(6.0))
                                        .cursor_pointer()
                                        .bg(if mirror_on { p.bg_elevated } else { p.bg_canvas })
                                        .border_1()
                                        .border_color(if mirror_on { p.accent } else { p.border })
                                        .text_size(px(11.5))
                                        .text_color(if mirror_on {
                                            p.text_primary
                                        } else {
                                            p.text_secondary
                                        })
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            let next = !this.state.live_mirror.load(Ordering::Relaxed);
                                            this.state.live_mirror.store(next, Ordering::Relaxed);
                                            this.mirror = next;
                                            cx.notify();
                                        }))
                                        .child("Mirror"),
                                )
                                .child(
                                    div()
                                        .id("fh-recal-neutral")
                                        .px(px(9.0))
                                        .py(px(5.0))
                                        .rounded(px(6.0))
                                        .cursor_pointer()
                                        .bg(p.bg_canvas)
                                        .border_1()
                                        .border_color(p.border)
                                        .text_size(px(11.5))
                                        .text_color(p.text_secondary)
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.state.recalibrate_reenact_neutral();
                                            this.show_toast("Neutral pose recalibrated".into(), false);
                                            cx.notify();
                                        }))
                                        .child("Recalibrate"),
                                )
                                .when(is_streaming && cfg.framing == ReenactFraming::LiveBgSwap, |r| {
                                    let has_plate = self.state.reenact_has_room_plate.load(Ordering::Relaxed);
                                    let cd = self.reenact.room_bg_countdown;
                                    let lbl = if let Some(s) = cd {
                                        format!("Step aside · {s}s")
                                    } else if has_plate {
                                        "Room BG ✓".into()
                                    } else {
                                        "Capture Room BG".into()
                                    };
                                    r.child(
                                        div()
                                            .id("fh-room-bg-btn")
                                            .px(px(9.0))
                                            .py(px(5.0))
                                            .rounded(px(6.0))
                                            .cursor_pointer()
                                            .bg(if cd.is_some() {
                                                hsla(0.11, 0.85, 0.45, 0.25)
                                            } else if has_plate {
                                                hsla(0.38, 0.70, 0.34, 0.22)
                                            } else {
                                                p.bg_canvas
                                            })
                                            .border_1()
                                            .border_color(if cd.is_some() {
                                                p.warning
                                            } else if has_plate {
                                                p.success
                                            } else {
                                                p.border
                                            })
                                            .text_size(px(11.5))
                                            .font_weight(if has_plate || cd.is_some() {
                                                FontWeight::SEMIBOLD
                                            } else {
                                                FontWeight::NORMAL
                                            })
                                            .text_color(if cd.is_some() {
                                                p.warning
                                            } else if has_plate {
                                                p.success
                                            } else {
                                                p.text_secondary
                                            })
                                            .on_click(cx.listener(|this, _, window, cx| {
                                                this.toggle_room_bg_plate(window, cx);
                                            }))
                                            .child(lbl),
                                    )
                                })
                                .child(
                                    div()
                                        .id("fh-vcam-toggle")
                                        .px(px(9.0))
                                        .py(px(5.0))
                                        .rounded(px(6.0))
                                        .cursor_pointer()
                                        .bg(if vcam_want { p.accent } else { p.bg_canvas })
                                        .border_1()
                                        .border_color(if vcam_want { p.accent } else { p.border })
                                        .text_size(px(11.5))
                                        .text_color(if vcam_want {
                                            rgb(0xFFFFFF).into()
                                        } else {
                                            p.text_secondary
                                        })
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.toggle_virtual_cam(cx);
                                        }))
                                        .child(if vcam_active { "OBS VCam: ON" } else { "OBS VCam" }),
                                ),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(8.0))
                                .when(is_streaming, |r| {
                                    r.child(
                                        div()
                                            .id("fh-snap-live")
                                            .px(px(10.0))
                                            .py(px(6.0))
                                            .rounded(px(7.0))
                                            .cursor_pointer()
                                            .bg(p.bg_elevated)
                                            .border_1()
                                            .border_color(p.border)
                                            .text_size(px(11.5))
                                            .text_color(p.text_primary)
                                            .on_click(cx.listener(|this, _, window, cx| {
                                                this.prompt_save_reenact_photo(window, cx);
                                            }))
                                            .child("Snapshot"),
                                    )
                                })
                                .child(
                                    div()
                                        .id("fh-toggle-live-btn")
                                        .px(px(14.0))
                                        .py(px(6.5))
                                        .rounded(px(7.0))
                                        .cursor_pointer()
                                        .bg(if is_streaming { p.danger } else { p.accent })
                                        .text_size(px(12.0))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(rgb(0xFFFFFF))
                                        .on_click(cx.listener(|this, _, window, cx| {
                                            this.toggle_reenact_live(window, cx);
                                        }))
                                        .child(if is_streaming {
                                            "Stop Live"
                                        } else {
                                            "Start Live Full-Head"
                                        }),
                                ),
                        )
                    }),
            )
    }

    /// Dedicated Right-Side Full-Head Inspector (replaces irrelevant 2D HyperSwap sliders).
    pub fn render_reenact_inspector(
        &self,
        p: StudioPalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let cfg = self.reenact.settings;
        let timings = self.reenact.last_timings;
        let info = self.reenact.info;
        let is_streaming = self.state.reenact_running.load(Ordering::Relaxed);

        div()
            .id("reenact-inspector")
            .w(px(276.0))
            .h_full()
            .flex_shrink_0()
            .bg(p.bg_panel)
            .border_l_1()
            .border_color(p.border)
            .flex()
            .flex_col()
            .overflow_y_scroll()
            // 1. ENGINE TIER
            .child(
                div()
                    .px(px(14.0))
                    .py(px(12.0))
                    .border_b_1()
                    .border_color(p.border_subtle)
                    .flex()
                    .flex_col()
                    .gap(px(7.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_size(px(11.0))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(p.text_muted)
                                    .child("FULL-HEAD ENGINE"),
                            )
                            .child(
                                div()
                                    .px(px(6.0))
                                    .py(px(1.5))
                                    .rounded(px(4.0))
                                    .bg(p.bg_elevated)
                                    .text_size(px(9.5))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(p.text_secondary)
                                    .child("CoreML ANE||GPU"),
                            ),
                    )
                    // Studio 101M card (Promoted #1 — best Full-Head ID & clean closed lips!)
                    .child(
                        div()
                            .id("fh-ins-tier-studio")
                            .p(px(9.0))
                            .rounded(px(8.0))
                            .cursor_pointer()
                            .bg(if cfg.tier == ReenactTier::Studio {
                                hsla(0.60, 0.72, 0.48, 0.16)
                            } else {
                                p.bg_canvas
                            })
                            .border_1()
                            .border_color(if cfg.tier == ReenactTier::Studio {
                                p.accent
                            } else {
                                p.border
                            })
                            .flex()
                            .flex_col()
                            .gap(px(2.0))
                            .on_click(cx.listener(|this, _, window, cx| {
                                let mut s = this.reenact.settings;
                                s.tier = ReenactTier::Studio;
                                this.apply_reenact_settings(s, window, cx);
                            }))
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
                                            .child("Studio 101M"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(10.5))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(p.accent)
                                            .child("Best ID · 8.5 FPS"),
                                    ),
                            )
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .text_color(p.text_muted)
                                    .child("Recommended Full-Head · AF 0.80–0.83 & clean lips"),
                            ),
                    )
                    // Turbo 28M card (Demoted — lower ID, mouth drift & pinched eyes on real BG)
                    .child(
                        div()
                            .id("fh-ins-tier-turbo")
                            .p(px(9.0))
                            .rounded(px(8.0))
                            .cursor_pointer()
                            .bg(if cfg.tier == ReenactTier::Turbo {
                                hsla(0.10, 0.85, 0.45, 0.14)
                            } else {
                                p.bg_canvas
                            })
                            .border_1()
                            .border_color(if cfg.tier == ReenactTier::Turbo {
                                p.warning
                            } else {
                                p.border
                            })
                            .flex()
                            .flex_col()
                            .gap(px(2.0))
                            .on_click(cx.listener(|this, _, window, cx| {
                                let mut s = this.reenact.settings;
                                s.tier = ReenactTier::Turbo;
                                this.apply_reenact_settings(s, window, cx);
                            }))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_size(px(12.0))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(if cfg.tier == ReenactTier::Turbo {
                                                p.text_primary
                                            } else {
                                                p.text_muted
                                            })
                                            .child("Turbo 28M [Draft]"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(10.5))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(p.warning)
                                            .child("Slop · Low-Fi"),
                                    ),
                            )
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .text_color(p.text_muted)
                                    .child("Demoted: ~18 FPS Live BG, mouth drift & lower ID (AF 0.76)"),
                            ),
                    ),
            )
            // 2. OUTPUT FRAMING & LIVE BACKGROUND SWAP
            .child(
                div()
                    .px(px(14.0))
                    .py(px(11.0))
                    .border_b_1()
                    .border_color(p.border_subtle)
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .child(
                        div()
                            .text_size(px(11.0))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(p.text_muted)
                            .child("OUTPUT FRAMING"),
                    )
                    .child(
                        div()
                            .w_full()
                            .p(px(2.5))
                            .rounded(px(7.0))
                            .bg(p.bg_canvas)
                            .border_1()
                            .border_color(p.border)
                            .flex()
                            .flex_row()
                            .gap(px(2.0))
                            .children([
                                (ReenactFraming::LiveBgSwap, "fh-ins-frame-livebg", "Live BG · Beta"),
                                (ReenactFraming::Full512, "fh-ins-frame-512", "Full 512"),
                                (ReenactFraming::SourcePasteBack, "fh-ins-frame-pb", "Source"),
                            ].into_iter().map(|(mode, id, label)| {
                                let active = cfg.framing == mode;
                                div()
                                    .id(id)
                                    .flex_1()
                                    .py(px(5.0))
                                    .rounded(px(5.0))
                                    .cursor_pointer()
                                    .bg(if active {
                                        if mode == ReenactFraming::LiveBgSwap {
                                            p.accent
                                        } else {
                                            p.bg_elevated
                                        }
                                    } else {
                                        transparent_black()
                                    })
                                    .text_center()
                                    .text_size(px(11.0))
                                    .font_weight(if active { FontWeight::SEMIBOLD } else { FontWeight::MEDIUM })
                                    .text_color(if active {
                                        if mode == ReenactFraming::LiveBgSwap {
                                            rgb(0xFFFFFF).into()
                                        } else {
                                            p.text_primary
                                        }
                                    } else {
                                        p.text_muted
                                    })
                                    .on_click(cx.listener(move |this, _, window, cx| {
                                        let mut s = this.reenact.settings;
                                        s.framing = mode;
                                        this.apply_reenact_settings(s, window, cx);
                                    }))
                                    .child(label)
                            })),
                    )
                    .when(cfg.framing == ReenactFraming::LiveBgSwap, |el| {
                        let has_plate = self.state.reenact_has_room_plate.load(Ordering::Relaxed);
                        let cd = self.reenact.room_bg_countdown;
                        el.child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(px(7.0))
                                // Room Relight pills
                                .child(
                                    div()
                                        .flex()
                                        .flex_col()
                                        .gap(px(4.0))
                                        .child(
                                            div()
                                                .flex()
                                                .items_center()
                                                .justify_between()
                                                .child(
                                                    div()
                                                        .text_size(px(11.0))
                                                        .text_color(p.text_secondary)
                                                        .child("Room Relight"),
                                                )
                                                .child(
                                                    div()
                                                        .text_size(px(10.5))
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .text_color(p.text_primary)
                                                        .child(format!("{:.0}%", cfg.room_relight * 100.0)),
                                                ),
                                        )
                                        .child(
                                            div()
                                                .flex()
                                                .gap(px(4.0))
                                                .children([
                                                    (0.00f32, "Off"),
                                                    (0.50, "50%"),
                                                    (0.88, "88%"),
                                                    (1.00, "100%"),
                                                ].into_iter().enumerate().map(|(i, (val, lbl))| {
                                                    let active = (cfg.room_relight - val).abs() < 0.08;
                                                    div()
                                                        .id(("fh-ins-relight", i))
                                                        .flex_1()
                                                        .py(px(4.0))
                                                        .rounded(px(5.0))
                                                        .cursor_pointer()
                                                        .bg(if active { p.accent } else { p.bg_canvas })
                                                        .border_1()
                                                        .border_color(if active { p.accent } else { p.border_subtle })
                                                        .text_center()
                                                        .text_size(px(10.5))
                                                        .font_weight(FontWeight::MEDIUM)
                                                        .text_color(if active { rgb(0xFFFFFF).into() } else { p.text_secondary })
                                                        .on_click(cx.listener(move |this, _, window, cx| {
                                                            let mut s = this.reenact.settings;
                                                            s.room_relight = val;
                                                            this.apply_reenact_settings(s, window, cx);
                                                        }))
                                                        .child(lbl)
                                                })),
                                        ),
                                )
                                // Head Scale pills
                                .child(
                                    div()
                                        .flex()
                                        .flex_col()
                                        .gap(px(4.0))
                                        .child(
                                            div()
                                                .flex()
                                                .items_center()
                                                .justify_between()
                                                .child(
                                                    div()
                                                        .text_size(px(11.0))
                                                        .text_color(p.text_secondary)
                                                        .child("Head Scale"),
                                                )
                                                .child(
                                                    div()
                                                        .text_size(px(10.5))
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .text_color(p.text_primary)
                                                        .child(format!("{:.2}x", cfg.head_scale)),
                                                ),
                                        )
                                        .child(
                                            div()
                                                .flex()
                                                .gap(px(4.0))
                                                .children([
                                                    (0.94f32, "0.94x"),
                                                    (1.00, "1.00x"),
                                                    (1.05, "1.05x"),
                                                    (1.10, "1.10x"),
                                                ].into_iter().enumerate().map(|(i, (val, lbl))| {
                                                    let active = (cfg.head_scale - val).abs() < 0.025;
                                                    div()
                                                        .id(("fh-ins-hscale", i))
                                                        .flex_1()
                                                        .py(px(4.0))
                                                        .rounded(px(5.0))
                                                        .cursor_pointer()
                                                        .bg(if active { p.accent } else { p.bg_canvas })
                                                        .border_1()
                                                        .border_color(if active { p.accent } else { p.border_subtle })
                                                        .text_center()
                                                        .text_size(px(10.5))
                                                        .font_weight(FontWeight::MEDIUM)
                                                        .text_color(if active { rgb(0xFFFFFF).into() } else { p.text_secondary })
                                                        .on_click(cx.listener(move |this, _, window, cx| {
                                                            let mut s = this.reenact.settings;
                                                            s.head_scale = val;
                                                            this.apply_reenact_settings(s, window, cx);
                                                        }))
                                                        .child(lbl)
                                                })),
                                        ),
                                )
                                // Clean Room Plate 1-click button
                                .child(
                                    div()
                                        .id("fh-ins-room-plate")
                                        .w_full()
                                        .px(px(9.0))
                                        .py(px(6.0))
                                        .rounded(px(6.0))
                                        .cursor_pointer()
                                        .bg(if has_plate {
                                            hsla(0.38, 0.70, 0.34, 0.18)
                                        } else {
                                            p.bg_canvas
                                        })
                                        .border_1()
                                        .border_color(if has_plate { p.success } else { p.border })
                                        .flex()
                                        .items_center()
                                        .justify_between()
                                        .on_click(cx.listener(|this, _, window, cx| {
                                            this.toggle_room_bg_plate(window, cx);
                                        }))
                                        .child(
                                            div()
                                                .text_size(px(10.5))
                                                .font_weight(FontWeight::MEDIUM)
                                                .text_color(if has_plate { p.success } else { p.text_primary })
                                                .child(if let Some(s) = cd {
                                                    format!("Step aside · {s}s (click to snap)")
                                                } else if has_plate {
                                                    "Clean Room BG Locked ✓".into()
                                                } else {
                                                    "Capture Empty Room BG (3s)".into()
                                                }),
                                        )
                                        .child(
                                            div()
                                                .text_size(px(10.0))
                                                .text_color(p.text_muted)
                                                .child(if has_plate { "Clear" } else { "Auto" }),
                                        ),
                                ),
                        )
                    }),
            )
            // 3. MOTION & EXPRESSION
            .child(
                div()
                    .px(px(14.0))
                    .py(px(11.0))
                    .border_b_1()
                    .border_color(p.border_subtle)
                    .flex()
                    .flex_col()
                    .gap(px(9.0))
                    .child(
                        div()
                            .text_size(px(11.0))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(p.text_muted)
                            .child("MOTION & CLARITY"),
                    )
                    // Animated Region 4-pill grid
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .text_size(px(11.0))
                                    .text_color(p.text_secondary)
                                    .child("Animated Region"),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_wrap()
                                    .gap(px(4.0))
                                    .children([
                                        (ReenactRegion::All, "All"),
                                        (ReenactRegion::HeadAndExp, "Head+Expr"),
                                        (ReenactRegion::ExpOnly, "Expr Only"),
                                        (ReenactRegion::EyesAndLip, "Eyes+Lip"),
                                    ].into_iter().map(|(reg, lbl)| {
                                        let active = cfg.region == reg;
                                        div()
                                            .id(SharedString::from(format!("fh-reg-{lbl}")))
                                            .px(px(8.0))
                                            .py(px(4.0))
                                            .rounded(px(5.0))
                                            .cursor_pointer()
                                            .bg(if active { p.accent } else { p.bg_canvas })
                                            .border_1()
                                            .border_color(if active { p.accent } else { p.border })
                                            .text_size(px(10.5))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(if active { rgb(0xFFFFFF).into() } else { p.text_secondary })
                                            .on_click(cx.listener(move |this, _, window, cx| {
                                                let mut s = this.reenact.settings;
                                                s.region = reg;
                                                this.apply_reenact_settings(s, window, cx);
                                            }))
                                            .child(lbl)
                                    })),
                            ),
                    )
                    // Motion Strength
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .flex()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_size(px(11.0))
                                            .text_color(p.text_secondary)
                                            .child("Motion Strength"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(11.0))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(p.text_primary)
                                            .child(format!("{:.2}x", cfg.driving_multiplier)),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .gap(px(4.0))
                                    .children([0.70_f32, 1.00, 1.20, 1.40].into_iter().map(|v| {
                                        let active = (cfg.driving_multiplier - v).abs() < 0.05;
                                        let lbl = format!("{v:.1}x");
                                        div()
                                            .id(SharedString::from(format!("fh-mult-{lbl}")))
                                            .flex_1()
                                            .py(px(4.0))
                                            .rounded(px(5.0))
                                            .cursor_pointer()
                                            .bg(if active { p.bg_elevated } else { p.bg_canvas })
                                            .border_1()
                                            .border_color(if active { p.accent } else { p.border })
                                            .text_center()
                                            .text_size(px(10.5))
                                            .text_color(if active { p.text_primary } else { p.text_muted })
                                            .on_click(cx.listener(move |this, _, window, cx| {
                                                let mut s = this.reenact.settings;
                                                s.driving_multiplier = v;
                                                this.apply_reenact_settings(s, window, cx);
                                            }))
                                            .child(lbl)
                                    })),
                            ),
                    )
                    // Metal Micro-Clarity Sharpen
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(4.0))
                            .child(
                                div()
                                    .flex()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_size(px(11.0))
                                            .text_color(p.text_secondary)
                                            .child("Metal Micro-Clarity"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(11.0))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(p.text_primary)
                                            .child(format!("{:.0}%", cfg.sharpen_clarity * 100.0)),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .gap(px(4.0))
                                    .children([
                                        (0.0_f32, "Off"),
                                        (0.25, "Low"),
                                        (0.40, "Crisp"),
                                        (0.65, "Sharp"),
                                    ].into_iter().map(|(v, lbl)| {
                                        let active = (cfg.sharpen_clarity - v).abs() < 0.08;
                                        div()
                                            .id(SharedString::from(format!("fh-sharp-{lbl}")))
                                            .flex_1()
                                            .py(px(4.0))
                                            .rounded(px(5.0))
                                            .cursor_pointer()
                                            .bg(if active { p.bg_elevated } else { p.bg_canvas })
                                            .border_1()
                                            .border_color(if active { p.accent } else { p.border })
                                            .text_center()
                                            .text_size(px(10.5))
                                            .text_color(if active { p.text_primary } else { p.text_muted })
                                            .on_click(cx.listener(move |this, _, window, cx| {
                                                let mut s = this.reenact.settings;
                                                s.sharpen_clarity = v;
                                                this.apply_reenact_settings(s, window, cx);
                                            }))
                                            .child(lbl)
                                    })),
                            ),
                    )
                    // Smile & Blink quick expression nudges
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(5.0))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_size(px(11.0))
                                            .text_color(p.text_secondary)
                                            .child(format!("Smile Nudge ({:+.1})", cfg.smile_offset)),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .gap(px(3.0))
                                            .children([(-0.6_f32, "−"), (0.0, "0"), (0.6, "+"), (1.2, "++")].into_iter().map(|(v, lbl)| {
                                                let active = (cfg.smile_offset - v).abs() < 0.15;
                                                div()
                                                    .id(SharedString::from(format!("fh-smile-{lbl}")))
                                                    .px(px(6.5))
                                                    .py(px(2.5))
                                                    .rounded(px(4.0))
                                                    .cursor_pointer()
                                                    .bg(if active { p.accent } else { p.bg_canvas })
                                                    .border_1()
                                                    .border_color(if active { p.accent } else { p.border })
                                                    .text_size(px(10.0))
                                                    .text_color(if active { rgb(0xFFFFFF).into() } else { p.text_secondary })
                                                    .on_click(cx.listener(move |this, _, window, cx| {
                                                        let mut s = this.reenact.settings;
                                                        s.smile_offset = v;
                                                        this.apply_reenact_settings(s, window, cx);
                                                    }))
                                                    .child(lbl)
                                            })),
                                    ),
                            ),
                    ),
            )
            // 4. PIPELINE SWITCHES
            .child(
                div()
                    .px(px(14.0))
                    .py(px(11.0))
                    .border_b_1()
                    .border_color(p.border_subtle)
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .child(
                        div()
                            .text_size(px(11.0))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(p.text_muted)
                            .child("PIPELINE OPTIMIZATIONS"),
                    )
                    .child(Self::render_toggle_row(
                        "fh-sw-stitch",
                        "Rust NEON Stitch (15 µs)",
                        cfg.stitching,
                        p,
                        cx.listener(|this, _, window, cx| {
                            let mut s = this.reenact.settings;
                            s.stitching = !s.stitching;
                            this.apply_reenact_settings(s, window, cx);
                        }),
                    ))
                    .child(Self::render_toggle_row(
                        "fh-sw-stab",
                        "One-Euro Keypoint Filter",
                        cfg.stabilize,
                        p,
                        cx.listener(|this, _, window, cx| {
                            let mut s = this.reenact.settings;
                            s.stabilize = !s.stabilize;
                            this.apply_reenact_settings(s, window, cx);
                        }),
                    ))
                    .child(Self::render_toggle_row(
                        "fh-sw-posebank",
                        "Multi-View 3D Bank",
                        cfg.use_pose_bank,
                        p,
                        cx.listener(|this, _, window, cx| {
                            let mut s = this.reenact.settings;
                            s.use_pose_bank = !s.use_pose_bank;
                            this.apply_reenact_settings(s, window, cx);
                        }),
                    ))
                    .child(Self::render_toggle_row(
                        "fh-sw-rel",
                        "Relative Webcam Pose",
                        cfg.relative_motion,
                        p,
                        cx.listener(|this, _, window, cx| {
                            let mut s = this.reenact.settings;
                            s.relative_motion = !s.relative_motion;
                            this.apply_reenact_settings(s, window, cx);
                        }),
                    )),
            )
            // 5. STRUCTURED APPLE SILICON PROFILER (zero truncation!)
            .child(
                div()
                    .px(px(14.0))
                    .py(px(12.0))
                    .flex()
                    .flex_col()
                    .gap(px(7.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(5.0))
                                    .child(lucide_icon(LucideIcon::Cpu, 12.5, p.accent))
                                    .child(
                                        div()
                                            .text_size(px(11.0))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(p.text_muted)
                                            .child("SILICON PROFILER"),
                                    ),
                            )
                            .when_some(info, |el, inf| {
                                el.child(
                                    div()
                                        .px(px(6.0))
                                        .py(px(1.5))
                                        .rounded(px(4.0))
                                        .bg(if inf.ane_decoder_ok {
                                            hsla(0.38, 0.70, 0.34, 0.22)
                                        } else {
                                            p.bg_elevated
                                        })
                                        .text_size(px(9.5))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(if inf.ane_decoder_ok {
                                            p.success
                                        } else {
                                            p.text_secondary
                                        })
                                        .child(if inf.ane_decoder_ok {
                                            format!("ANE {:.1}dB ✓", inf.ane_decoder_psnr)
                                        } else {
                                            "GPU Safe".into()
                                        }),
                                )
                            }),
                    )
                    .when_some(timings, |el, t| {
                        let eff_ms = if is_streaming && self.reenact.live_fps > 0.5 {
                            1000.0 / self.reenact.live_fps as f32
                        } else {
                            t.total_ms.max(1.0)
                        };
                        let speedup = 1359.7 / eff_ms;
                        el.child(
                            div()
                                .p(px(9.0))
                                .rounded(px(8.0))
                                .bg(p.bg_canvas)
                                .border_1()
                                .border_color(p.border_subtle)
                                .flex()
                                .flex_col()
                                .gap(px(4.0))
                                .child(Self::render_stat_row("Motion (ANE)", &format!("{:.1} ms", t.motion_ms), p.success, p))
                                .child(Self::render_stat_row("Stitch (Rust NEON)", &format!("{:.2} ms", t.stitch_ms), p.accent, p))
                                .child(Self::render_stat_row("Warp (Metal GPU)", &format!("{:.1} ms", t.warp_ms), p.text_primary, p))
                                .child(Self::render_stat_row("SPADE Decode", &format!("{:.1} ms", t.decode_ms), p.text_primary, p))
                                .child(Self::render_stat_row("Metal Crop+Post", &format!("{:.1} ms", t.crop_ms + t.metal_post_ms), p.text_secondary, p))
                                .when(t.bg_swap_ms > 0.05, |el| {
                                    el.child(Self::render_stat_row("Live BG Swap (ANE+GPU)", &format!("{:.1} ms", t.bg_swap_ms), p.accent, p))
                                })
                                .when(t.view_count > 1, |el| {
                                    el.child(Self::render_stat_row("3D PoseBank Views", &format!("V{} / {} cached", t.active_view_idx, t.view_count), p.success, p))
                                })
                                .when(t.custom_ft_active, |el| {
                                    el.child(Self::render_stat_row("2K Fine-Tuned Weights", "Custom FT 2K ✓", p.accent, p))
                                })
                                .child(div().h(px(1.0)).w_full().bg(p.border_subtle).my(px(2.0)))
                                .child(Self::render_stat_row(
                                    if t.overlapped_ane_gpu { "Wall (ANE || GPU)" } else { "Total Frame" },
                                    &format!("{:.1} ms · {:.1}x", eff_ms, speedup),
                                    p.success,
                                    p,
                                )),
                        )
                    })
                    .when(timings.is_none(), |el| {
                        el.child(
                            div()
                                .p(px(9.0))
                                .rounded(px(8.0))
                                .bg(p.bg_canvas)
                                .border_1()
                                .border_color(p.border_subtle)
                                .flex()
                                .flex_col()
                                .gap(px(4.0))
                                .child(Self::render_stat_row("Stock ONNX (EP)", "1,359.7 ms (0.7 FPS)", p.text_muted, p))
                                .child(Self::render_stat_row("Turbo ANE || GPU", "29.6 ms · 33.8 FPS", p.success, p))
                                .child(Self::render_stat_row("Studio 101M GPU", "117.8 ms · 8.5 FPS", p.accent, p))
                                .child(Self::render_stat_row("Rust NEON Stitch", "0.015 ms (15 µs)", p.text_primary, p)),
                        )
                    }),
            )
    }

    fn render_toggle_row(
        id: &'static str,
        label: &'static str,
        on: bool,
        p: StudioPalette,
        on_click: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    ) -> impl IntoElement {
        div()
            .id(SharedString::from(id))
            .px(px(8.0))
            .py(px(5.5))
            .rounded(px(6.0))
            .cursor_pointer()
            .bg(p.bg_canvas)
            .border_1()
            .border_color(if on { p.border } else { p.border_subtle })
            .flex()
            .items_center()
            .justify_between()
            .on_click(on_click)
            .child(
                div()
                    .text_size(px(11.0))
                    .text_color(if on { p.text_primary } else { p.text_muted })
                    .child(label),
            )
            .child(
                div()
                    .px(px(6.0))
                    .py(px(1.5))
                    .rounded(px(4.0))
                    .bg(if on {
                        hsla(0.38, 0.70, 0.34, 0.25)
                    } else {
                        p.bg_elevated
                    })
                    .text_size(px(9.5))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(if on { p.success } else { p.text_muted })
                    .child(if on { "ON" } else { "OFF" }),
            )
    }

    fn render_stat_row(
        k: &str,
        v: &str,
        val_color: Hsla,
        p: StudioPalette,
    ) -> impl IntoElement {
        div()
            .w_full()
            .flex()
            .items_center()
            .justify_between()
            .child(
                div()
                    .text_size(px(10.5))
                    .text_color(p.text_secondary)
                    .child(k.to_string()),
            )
            .child(
                div()
                    .text_size(px(10.5))
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(val_color)
                    .child(v.to_string()),
            )
    }

    fn render_fh_card(
        title: &str,
        subtitle: &str,
        image: Option<Arc<RenderImage>>,
        p: StudioPalette,
        highlight: bool,
    ) -> impl IntoElement {
        div()
            .flex_1()
            .h_full()
            .min_w_0()
            .min_h_0()
            .rounded(px(10.0))
            .bg(p.bg_panel)
            .border_1()
            .border_color(if highlight { p.accent } else { p.border })
            .overflow_hidden()
            .flex()
            .flex_col()
            .child(
                div()
                    .w_full()
                    .px(px(10.0))
                    .py(px(6.5))
                    .bg(if highlight {
                        hsla(0.60, 0.70, 0.48, 0.16)
                    } else {
                        p.bg_canvas
                    })
                    .border_b_1()
                    .border_color(p.border)
                    .flex()
                    .flex_col()
                    .gap(px(1.0))
                    .child(
                        div()
                            .text_size(px(11.5))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(if highlight {
                                p.text_primary
                            } else {
                                p.text_secondary
                            })
                            .truncate()
                            .child(title.to_string()),
                    )
                    .child(
                        div()
                            .text_size(px(10.0))
                            .text_color(p.text_muted)
                            .truncate()
                            .child(subtitle.to_string()),
                    ),
            )
            .child(
                div()
                    .flex_1()
                    .w_full()
                    .min_h_0()
                    .flex()
                    .items_center()
                    .justify_center()
                    .overflow_hidden()
                    .when_some(image, |el, im| {
                        el.child(img(im).w_full().h_full().object_fit(ObjectFit::Contain))
                    }),
            )
    }
}
