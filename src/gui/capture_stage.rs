use crate::capture::{self, CaptureSessionManifest, CaptureStateDto, NUM_RING_SECTORS};
use crate::gui::helpers::{StudioPalette, lucide_icon};
use crate::gui::{StudioApp, StudioTab};
use gpui_kit::assets::IconName as LucideIcon;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use std::sync::Arc;

pub struct CaptureStageState {
    pub frame: Option<Arc<RenderImage>>,
    pub last_seq: u64,
    pub cap_state: CaptureStateDto,
    pub sessions: Vec<CaptureSessionManifest>,
    pub importing: bool,
}

impl CaptureStageState {
    pub fn new(cap_state: CaptureStateDto) -> Self {
        Self {
            frame: None,
            last_seq: 0,
            cap_state,
            sessions: capture::list_sessions(),
            importing: false,
        }
    }
}

impl StudioApp {
    pub fn refresh_capture_sessions(&mut self) {
        self.capture_ui.sessions = capture::list_sessions();
    }

    pub fn toggle_capture_preview(&mut self, cx: &mut Context<Self>) {
        if self.capture_ui.cap_state.preview_running {
            self.state.stop_capture_preview();
        } else if let Err(e) = self.state.start_capture_preview(self.selected_camera) {
            self.show_toast(format!("Capture preview failed: {e}"), true);
        }
        self.capture_ui.cap_state = self.state.capture.snapshot_state();
        self.status = self.state.snapshot_status();
        cx.notify();
    }

    pub fn toggle_capture_recording(&mut self, cx: &mut Context<Self>) {
        if self.capture_ui.cap_state.recording {
            match self.state.stop_capture_recording() {
                Ok(Some(m)) => {
                    self.show_toast(
                        format!("Saved capture bundle '{}' ({} curated frames)", m.label, m.curated_frames.len()),
                        false,
                    );
                    self.refresh_capture_sessions();
                }
                Ok(None) => {}
                Err(e) => self.show_toast(format!("Finalize failed: {e}"), true),
            }
        } else {
            if !self.capture_ui.cap_state.preview_running {
                if let Err(e) = self.state.start_capture_preview(self.selected_camera) {
                    self.show_toast(format!("Camera start failed: {e}"), true);
                    cx.notify();
                    return;
                }
            }
            if let Err(e) = self.state.start_capture_recording("Studio Capture") {
                self.show_toast(format!("Recording failed: {e}"), true);
            }
        }
        self.capture_ui.cap_state = self.state.capture.snapshot_state();
        cx.notify();
    }

    pub fn prompt_import_capture_video(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Import 3D Face Scan Video (MP4 / MOV)".into()),
        });
        cx.spawn_in(window, async move |weak, cx| {
            if let Ok(Ok(Some(paths))) = rx.await {
                if let Some(path) = paths.into_iter().next() {
                    let label = path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("Imported Scan")
                        .to_string();
                    let _ = weak.update_in(cx, |this, _, cx| {
                        this.capture_ui.importing = true;
                        cx.notify();
                    });
                    let state = weak
                        .read_with(cx, |this, _| this.state.clone())
                        .ok();
                    if let Some(st) = state {
                        let res = cx
                            .background_executor()
                            .spawn(async move { st.import_capture_video(&path, &label) })
                            .await;
                        let _ = weak.update_in(cx, |this, _, cx| {
                            this.capture_ui.importing = false;
                            match res {
                                Ok(m) => {
                                    this.refresh_capture_sessions();
                                    this.show_toast(
                                        format!("Imported {} curated angles ({}% coverage)", m.curated_frames.len(), m.coverage_score),
                                        false,
                                    );
                                }
                                Err(e) => this.show_toast(format!("Video import failed: {e}"), true),
                            }
                            cx.notify();
                        });
                    }
                }
            }
        })
        .detach();
    }

    pub fn load_bundle_to_posebank(&mut self, session_id: String, window: &mut Window, cx: &mut Context<Self>) {
        self.busy_label = Some("Loading Capture Bundle…".into());
        cx.notify();
        let state = self.state.clone();
        cx.spawn_in(window, async move |weak, cx| {
            let res = cx
                .background_executor()
                .spawn(async move { state.load_capture_to_posebank(&session_id) })
                .await;
            let _ = weak.update_in(cx, |this, window, cx| {
                this.busy_label = None;
                match res {
                    Ok(n) => {
                        this.active_persona_id = None;
                        this.rebuild_source_thumbs(window);
                        this.status = this.state.snapshot_status();
                        this.show_toast(format!("Loaded {n} angles into Pose Bank"), false);
                        this.tab = StudioTab::PoseBank;
                    }
                    Err(e) => this.show_toast(format!("Load failed: {e}"), true),
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn render_capture_stage(&self, p: StudioPalette, cx: &mut Context<Self>) -> impl IntoElement {
        let cap = &self.capture_ui.cap_state;
        let preview_on = cap.preview_running;
        let rec_on = cap.recording;
        let sectors = cap.sectors;
        let telem = cap.telemetry.clone();
        let cur_step = cap.steps.get(cap.current_step_idx).cloned();
        let sessions = self.capture_ui.sessions.clone();

        div()
            .flex_1()
            .h_full()
            .min_w_0()
            .flex()
            .flex_col()
            .bg(p.bg_canvas)
            // Top bar: 7-step progress strip + Import Video
            .child(
                div()
                    .h(px(48.0))
                    .w_full()
                    .px(px(16.0))
                    .bg(p.bg_panel)
                    .border_b_1()
                    .border_color(p.border)
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .children(cap.steps.iter().map(|st| {
                                let is_cur = rec_on && st.index == cap.current_step_idx;
                                let bg = if st.completed {
                                    p.success_soft
                                } else if is_cur {
                                    p.accent_soft
                                } else {
                                    p.bg_elevated
                                };
                                let fg = if st.completed {
                                    p.success
                                } else if is_cur {
                                    p.accent
                                } else {
                                    p.text_muted
                                };
                                div()
                                    .px(px(8.0))
                                    .py(px(3.5))
                                    .rounded(px(6.0))
                                    .bg(bg)
                                    .text_size(px(11.0))
                                    .font_weight(if is_cur || st.completed {
                                        FontWeight::SEMIBOLD
                                    } else {
                                        FontWeight::NORMAL
                                    })
                                    .text_color(fg)
                                    .child(st.title.clone())
                            })),
                    )
                    .child(
                        div()
                            .id("cap-import-video-btn")
                            .px(px(11.0))
                            .py(px(6.0))
                            .rounded(px(7.0))
                            .cursor_pointer()
                            .bg(p.bg_elevated)
                            .hover(move |s| s.bg(p.bg_hover))
                            .flex()
                            .items_center()
                            .gap(px(5.0))
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.prompt_import_capture_video(window, cx);
                            }))
                            .child(lucide_icon(LucideIcon::Upload, 13.0, p.text_primary))
                            .child(
                                div()
                                    .text_size(px(12.0))
                                    .text_color(p.text_primary)
                                    .child(if self.capture_ui.importing {
                                        "Analyzing Video…"
                                    } else {
                                        "Import MP4/MOV…"
                                    }),
                            ),
                    ),
            )
            // Body: Live FaceID Ring Preview (left/center) + Saved Capture Bundles (right)
            .child(
                div()
                    .flex_1()
                    .w_full()
                    .min_h_0()
                    .flex()
                    .flex_row()
                    // Left: Live viewport + GPUI Metal 12-sector FaceID directional ring
                    .child(
                        div()
                            .flex_1()
                            .h_full()
                            .min_w_0()
                            .flex()
                            .flex_col()
                            .bg(p.bg_viewport)
                            .child(
                                div()
                                    .relative()
                                    .flex_1()
                                    .w_full()
                                    .min_h_0()
                                    .overflow_hidden()
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .when_some(self.capture_ui.frame.clone(), |el, frame| {
                                        el.child(
                                            img(frame)
                                                .w_full()
                                                .h_full()
                                                .object_fit(ObjectFit::Contain),
                                        )
                                    })
                                    .when(self.capture_ui.frame.is_none(), |el| {
                                        el.child(
                                            div()
                                                .flex()
                                                .flex_col()
                                                .items_center()
                                                .gap(px(8.0))
                                                .child(lucide_icon(LucideIcon::Focus, 28.0, rgb(0x525967).into()))
                                                .child(
                                                    div()
                                                        .text_size(px(14.0))
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .text_color(rgb(0xF3F4F6))
                                                        .child("Guided 3D Face Scan"),
                                                )
                                                .child(
                                                    div()
                                                        .max_w(px(320.0))
                                                        .text_center()
                                                        .text_size(px(12.0))
                                                        .text_color(rgb(0x8E95A4))
                                                        .child("Capture a multi-angle Pose Bank bundle via webcam or import an existing head-turn video."),
                                                ),
                                        )
                                    })
                                    // Metal Vector 12-Sector FaceID Directional Ring overlay
                                    .when(preview_on, |el| {
                                        let cov = cap.coverage_score;
                                        let face_ok = telem.face_detected;
                                        let active_sector = capture::pose_ring_sector(telem.yaw, telem.pitch);
                                        el.child(
                                            canvas(
                                                |bounds, _, _| bounds,
                                                move |bounds, _, window, _| {
                                                    let cx_p = bounds.origin.x + bounds.size.width * 0.5;
                                                    let cy_p = bounds.origin.y + bounds.size.height * 0.5;
                                                    let r_outer = bounds.size.height.min(bounds.size.width) * 0.36;
                                                    let r_inner = r_outer * 0.90;
                                                    let step = std::f32::consts::TAU / (NUM_RING_SECTORS as f32);

                                                    for i in 0..NUM_RING_SECTORS {
                                                        let a0 = (i as f32) * step - std::f32::consts::FRAC_PI_2 - step * 0.42;
                                                        let a1 = a0 + step * 0.84;
                                                        let hits = sectors[i];
                                                        let is_live_hit = active_sector == Some(i) && face_ok;
                                                        let color = if hits > 0 {
                                                            rgb(0x22C55E).into()
                                                        } else if is_live_hit {
                                                            rgb(0x3B82F6).into()
                                                        } else {
                                                            hsla(0.0, 0.0, 1.0, 0.25)
                                                        };
                                                        let width = if hits > 0 || is_live_hit { px(5.0) } else { px(3.0) };
                                                        let mut pb = PathBuilder::stroke(width);
                                                        let segs = 10;
                                                        for s in 0..=segs {
                                                            let a = a0 + (a1 - a0) * (s as f32 / segs as f32);
                                                            let pt = point(cx_p + r_outer * a.cos(), cy_p + r_outer * a.sin());
                                                            if s == 0 { pb.move_to(pt); } else { pb.line_to(pt); }
                                                        }
                                                        if let Ok(path) = pb.build() {
                                                            window.paint_path(path, color);
                                                        }
                                                    }

                                                    // Inner oval guide
                                                    let mut oval = PathBuilder::stroke(px(1.5));
                                                    let segs = 48;
                                                    for s in 0..=segs {
                                                        let a = (s as f32 / segs as f32) * std::f32::consts::TAU;
                                                        let pt = point(
                                                            cx_p + r_inner * 0.68 * a.cos(),
                                                            cy_p + r_inner * 0.86 * a.sin(),
                                                        );
                                                        if s == 0 { oval.move_to(pt); } else { oval.line_to(pt); }
                                                    }
                                                    if let Ok(path) = oval.build() {
                                                        window.paint_path(
                                                            path,
                                                            if face_ok {
                                                                hsla(142.0 / 360.0, 0.71, 0.45, 0.55)
                                                            } else {
                                                                hsla(0.0, 0.0, 1.0, 0.22)
                                                            },
                                                        );
                                                    }
                                                    let _ = cov;
                                                },
                                            )
                                            .absolute()
                                            .inset_0(),
                                        )
                                        // Top guidance HUD
                                        .child(
                                            div()
                                                .absolute()
                                                .top(px(14.0))
                                                .left(px(14.0))
                                                .px(px(12.0))
                                                .py(px(6.0))
                                                .rounded(px(8.0))
                                                .bg(hsla(0.0, 0.0, 0.04, 0.75))
                                                .flex()
                                                .items_center()
                                                .gap(px(10.0))
                                                .child(
                                                    div()
                                                        .text_size(px(12.0))
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .text_color(rgb(0xF3F4F6))
                                                        .child(
                                                            cur_step
                                                                .as_ref()
                                                                .map(|s| s.instruction.clone())
                                                                .unwrap_or_else(|| "Position your face inside the ring".into()),
                                                        ),
                                                )
                                                .child(
                                                    div()
                                                        .text_size(px(11.0))
                                                        .text_color(rgb(0x9CA3AF))
                                                        .child(format!(
                                                            "Coverage {}% · Curated {} · Yaw {:+.0}° · Pitch {:+.0}°",
                                                            cap.coverage_score,
                                                            cap.curated_count,
                                                            telem.yaw * 62.0,
                                                            telem.pitch * 42.0
                                                        )),
                                                ),
                                        )
                                    }),
                            )
                            // Docked borderless bottom controls
                            .child(
                                div()
                                    .h(px(52.0))
                                    .px(px(16.0))
                                    .bg(p.bg_panel)
                                    .border_t_1()
                                    .border_color(p.border)
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .gap(px(8.0))
                                    .child(
                                        div()
                                            .id("cap-preview-btn")
                                            .px(px(12.0))
                                            .py(px(7.0))
                                            .rounded(px(7.0))
                                            .cursor_pointer()
                                            .bg(p.bg_elevated)
                                            .hover(move |s| s.bg(p.bg_hover))
                                            .text_size(px(12.5))
                                            .text_color(p.text_primary)
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.toggle_capture_preview(cx);
                                            }))
                                            .child(if preview_on { "Stop Camera" } else { "Start Preview" }),
                                    )
                                    .child(
                                        div()
                                            .id("cap-record-btn")
                                            .px(px(14.0))
                                            .py(px(7.0))
                                            .rounded(px(7.0))
                                            .cursor_pointer()
                                            .bg(if rec_on { p.danger } else { p.primary_btn_bg })
                                            .flex()
                                            .items_center()
                                            .gap(px(6.0))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.toggle_capture_recording(cx);
                                            }))
                                            .child(lucide_icon(
                                                if rec_on { LucideIcon::Square } else { LucideIcon::Circle },
                                                12.5,
                                                if rec_on { rgb(0xFFFFFF).into() } else { p.primary_btn_fg },
                                            ))
                                            .child(
                                                div()
                                                    .text_size(px(12.5))
                                                    .font_weight(FontWeight::MEDIUM)
                                                    .text_color(if rec_on { rgb(0xFFFFFF).into() } else { p.primary_btn_fg })
                                                    .child(if rec_on { "Finish & Save Bundle" } else { "Start Guided Scan" }),
                                            ),
                                    )
                                    .when(rec_on, |el| {
                                        el.child(
                                            div()
                                                .id("cap-skip-btn")
                                                .px(px(10.0))
                                                .py(px(7.0))
                                                .rounded(px(7.0))
                                                .cursor_pointer()
                                                .hover(move |s| s.bg(p.bg_hover))
                                                .text_size(px(12.0))
                                                .text_color(p.text_secondary)
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.state.skip_capture_step();
                                                    this.capture_ui.cap_state = this.state.capture.snapshot_state();
                                                    cx.notify();
                                                }))
                                                .child("Skip Step"),
                                        )
                                    }),
                            ),
                    )
                    // Right: Saved Capture Bundles list (260px)
                    .child(
                        div()
                            .id("cap-bundles-list")
                            .w(px(250.0))
                            .h_full()
                            .flex_shrink_0()
                            .bg(p.bg_panel)
                            .border_l_1()
                            .border_color(p.border)
                            .overflow_y_scroll()
                            .p(px(12.0))
                            .flex()
                            .flex_col()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .text_size(px(11.0))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(p.text_muted)
                                    .child(format!("SAVED BUNDLES ({})", sessions.len())),
                            )
                            .when(sessions.is_empty(), |el| {
                                el.child(
                                    div()
                                        .py(px(16.0))
                                        .text_size(px(11.5))
                                        .text_color(p.text_muted)
                                        .child("No saved 3D face scan bundles yet."),
                                )
                            })
                            .children(sessions.into_iter().map(|sess| {
                                let sid_load = sess.session_id.clone();
                                let sid_del = sess.session_id.clone();
                                div()
                                    .p(px(10.0))
                                    .rounded(px(8.0))
                                    .bg(p.bg_elevated)
                                    .flex()
                                    .flex_col()
                                    .gap(px(6.0))
                                    .child(
                                        div()
                                            .text_size(px(12.0))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(p.text_primary)
                                            .truncate()
                                            .child(sess.label),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(10.5))
                                            .text_color(p.text_muted)
                                            .child(format!(
                                                "{} angles · {}% coverage",
                                                sess.curated_frames.len(),
                                                sess.coverage_score
                                            )),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(6.0))
                                            .child(
                                                div()
                                                    .id(SharedString::from(format!("cap-load-{}", sess.session_id)))
                                                    .flex_1()
                                                    .py(px(4.5))
                                                    .rounded(px(6.0))
                                                    .cursor_pointer()
                                                    .bg(p.accent_soft)
                                                    .flex()
                                                    .justify_center()
                                                    .text_size(px(11.0))
                                                    .font_weight(FontWeight::MEDIUM)
                                                    .text_color(p.accent)
                                                    .on_click(cx.listener(move |this, _, window, cx| {
                                                        this.load_bundle_to_posebank(sid_load.clone(), window, cx);
                                                    }))
                                                    .child("Load Pose Bank"),
                                            )
                                            .child(
                                                div()
                                                    .id(SharedString::from(format!("cap-del-{}", sess.session_id)))
                                                    .p(px(5.0))
                                                    .rounded(px(6.0))
                                                    .cursor_pointer()
                                                    .hover(move |s| s.bg(p.danger_soft))
                                                    .on_click(cx.listener(move |this, _, _, cx| {
                                                        let _ = capture::delete_session(&sid_del);
                                                        this.refresh_capture_sessions();
                                                        cx.notify();
                                                    }))
                                                    .child(lucide_icon(LucideIcon::Trash, 12.0, p.text_muted)),
                                            ),
                                    )
                            })),
                    ),
            )
    }
}
