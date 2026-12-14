use crate::gui::helpers::{StudioPalette, lucide_icon};
use crate::gui::StudioApp;
use gpui_kit::assets::IconName as LucideIcon;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Default)]
pub struct VideoStageState {
    pub input_path: Option<PathBuf>,
    pub output_path: Option<PathBuf>,
    pub rendering: bool,
    pub last_frames: Option<usize>,
    pub last_elapsed_s: Option<f64>,
}

impl StudioApp {
    pub fn prompt_choose_video(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Choose Target Video (MP4 / MOV)".into()),
        });
        cx.spawn_in(window, async move |weak, cx| {
            if let Ok(Ok(Some(paths))) = rx.await {
                if let Some(path) = paths.into_iter().next() {
                    let _ = weak.update_in(cx, |this, _, cx| {
                        this.video.input_path = Some(path);
                        this.video.output_path = None;
                        cx.notify();
                    });
                }
            }
        })
        .detach();
    }

    pub fn run_video_render(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(input) = self.video.input_path.clone() else {
            self.show_toast("Select an input video first.".into(), true);
            cx.notify();
            return;
        };
        if self.video.rendering {
            return;
        }
        let stem = input
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("video");
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let out_path = self
            .state
            .temp_dir
            .join(format!("{stem}_swapped_{ts}.mp4"));

        self.video.rendering = true;
        self.video.output_path = None;
        cx.notify();

        let state = self.state.clone();
        let out_clone = out_path.clone();
        cx.spawn_in(window, async move |weak, cx| {
            let t0 = Instant::now();
            let res = cx
                .background_executor()
                .spawn(async move { state.swap_video_file(&input, &out_clone) })
                .await;
            let elapsed = t0.elapsed().as_secs_f64();
            let _ = weak.update_in(cx, |this, _, cx| {
                this.video.rendering = false;
                match res {
                    Ok(frames) => {
                        this.video.last_frames = Some(frames);
                        this.video.last_elapsed_s = Some(elapsed);
                        this.video.output_path = Some(out_path.clone());
                        this.show_toast(
                            format!("Rendered {frames} frames in {elapsed:.1}s (VideoToolbox H.264)"),
                            false,
                        );
                    }
                    Err(e) => {
                        this.show_toast(format!("Video render failed: {e}"), true);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn render_video_stage(&self, p: StudioPalette, cx: &mut Context<Self>) -> impl IntoElement {
        let sample_vid = self
            .state
            .samples
            .iter()
            .find(|s| s.kind == "video")
            .cloned();
        let input_name = self
            .video
            .input_path
            .as_ref()
            .and_then(|pt| pt.file_name())
            .and_then(|s| s.to_str())
            .map(|s| s.to_string());
        let rendering = self.video.rendering;
        let out_path = self.video.output_path.clone();

        div()
            .flex_1()
            .h_full()
            .min_w_0()
            .flex()
            .flex_col()
            .bg(p.bg_canvas)
            // Top toolbar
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
                            .gap(px(8.0))
                            .child(
                                div()
                                    .id("video-choose-btn")
                                    .px(px(12.0))
                                    .py(px(6.0))
                                    .rounded(px(7.0))
                                    .cursor_pointer()
                                    .bg(p.bg_elevated)
                                    .hover(move |s| s.bg(p.bg_hover))
                                    .flex()
                                    .items_center()
                                    .gap(px(6.0))
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.prompt_choose_video(window, cx);
                                    }))
                                    .child(lucide_icon(LucideIcon::FolderOpen, 13.5, p.text_primary))
                                    .child(
                                        div()
                                            .text_size(px(12.0))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(p.text_primary)
                                            .child("Choose Video…"),
                                    ),
                            )
                            .when_some(sample_vid, |el, sv| {
                                let sp = sv.path.clone();
                                el.child(
                                    div()
                                        .id("video-sample-btn")
                                        .px(px(10.0))
                                        .py(px(6.0))
                                        .rounded(px(7.0))
                                        .cursor_pointer()
                                        .hover(move |s| s.bg(p.bg_hover))
                                        .text_size(px(12.0))
                                        .text_color(p.text_secondary)
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.video.input_path = Some(sp.clone());
                                            this.video.output_path = None;
                                            cx.notify();
                                        }))
                                        .child(sv.name),
                                )
                            }),
                    )
                    .child(
                        div()
                            .id("video-render-btn")
                            .px(px(14.0))
                            .py(px(6.5))
                            .rounded(px(7.0))
                            .cursor_pointer()
                            .bg(if rendering { p.bg_elevated } else { p.primary_btn_bg })
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.run_video_render(window, cx);
                            }))
                            .child(lucide_icon(
                                LucideIcon::Clapperboard,
                                13.5,
                                if rendering { p.text_muted } else { p.primary_btn_fg },
                            ))
                            .child(
                                div()
                                    .text_size(px(12.0))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(if rendering { p.text_muted } else { p.primary_btn_fg })
                                    .child(if rendering {
                                        "Rendering VideoToolbox H.264…"
                                    } else {
                                        "Render Swapped Video"
                                    }),
                            ),
                    ),
            )
            // Center status card
            .child(
                div()
                    .flex_1()
                    .w_full()
                    .p(px(28.0))
                    .flex()
                    .items_center()
                    .justify_center()
                    .child(
                        div()
                            .w(px(500.0))
                            .p(px(24.0))
                            .rounded(px(12.0))
                            .bg(p.bg_panel)
                            .border_1()
                            .border_color(p.border)
                            .flex()
                            .flex_col()
                            .gap(px(16.0))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(10.0))
                                    .child(lucide_icon(LucideIcon::Clapperboard, 20.0, p.accent))
                                    .child(
                                        div()
                                            .flex()
                                            .flex_col()
                                            .child(
                                                div()
                                                    .text_size(px(14.5))
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(p.text_primary)
                                                    .child("Zero-Temp-File VideoToolbox Pipe"),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(12.0))
                                                    .text_color(p.text_secondary)
                                                    .child("Hardware H.264 BT.709 encoding with original audio stream copy."),
                                            ),
                                    ),
                            )
                            .child(
                                div()
                                    .p(px(12.0))
                                    .rounded(px(8.0))
                                    .bg(p.bg_elevated)
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_size(px(12.0))
                                            .text_color(p.text_secondary)
                                            .child("Input Video"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(12.5))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(p.text_primary)
                                            .child(input_name.unwrap_or_else(|| "None selected".into())),
                                    ),
                            )
                            .when_some(out_path, |el, op| {
                                let frames = self.video.last_frames.unwrap_or(0);
                                let secs = self.video.last_elapsed_s.unwrap_or(0.0);
                                let fps = if secs > 0.01 { frames as f64 / secs } else { 0.0 };
                                let p_reveal = op.clone();
                                let p_open = op.clone();
                                el.child(
                                    div()
                                        .p(px(12.0))
                                        .rounded(px(8.0))
                                        .bg(p.success_soft)
                                        .flex()
                                        .flex_col()
                                        .gap(px(10.0))
                                        .child(
                                            div()
                                                .flex()
                                                .items_center()
                                                .gap(px(8.0))
                                                .child(lucide_icon(LucideIcon::CircleCheck, 15.0, p.success))
                                                .child(
                                                    div()
                                                        .text_size(px(12.5))
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .text_color(p.text_primary)
                                                        .child(format!(
                                                            "Completed · {frames} frames in {secs:.1}s ({fps:.1} FPS)"
                                                        )),
                                                ),
                                        )
                                        .child(
                                            div()
                                                .text_size(px(11.0))
                                                .text_color(p.text_secondary)
                                                .child(op.to_string_lossy().into_owned()),
                                        )
                                        .child(
                                            div()
                                                .flex()
                                                .items_center()
                                                .gap(px(8.0))
                                                .child(
                                                    div()
                                                        .id("vid-reveal-btn")
                                                        .px(px(11.0))
                                                        .py(px(6.0))
                                                        .rounded(px(7.0))
                                                        .cursor_pointer()
                                                        .bg(p.bg_panel)
                                                        .hover(move |s| s.bg(p.bg_hover))
                                                        .flex()
                                                        .items_center()
                                                        .gap(px(5.0))
                                                        .on_click(cx.listener(move |_, _, _, cx| {
                                                            cx.reveal_path(&p_reveal);
                                                        }))
                                                        .child(lucide_icon(LucideIcon::FolderOpen, 13.0, p.text_primary))
                                                        .child(
                                                            div()
                                                                .text_size(px(12.0))
                                                                .text_color(p.text_primary)
                                                                .child("Reveal in Finder"),
                                                        ),
                                                )
                                                .child(
                                                    div()
                                                        .id("vid-open-qt-btn")
                                                        .px(px(11.0))
                                                        .py(px(6.0))
                                                        .rounded(px(7.0))
                                                        .cursor_pointer()
                                                        .bg(p.primary_btn_bg)
                                                        .flex()
                                                        .items_center()
                                                        .gap(px(5.0))
                                                        .on_click(cx.listener(move |_, _, _, _| {
                                                            let _ = std::process::Command::new("open")
                                                                .arg(&p_open)
                                                                .spawn();
                                                        }))
                                                        .child(lucide_icon(LucideIcon::ExternalLink, 13.0, p.primary_btn_fg))
                                                        .child(
                                                            div()
                                                                .text_size(px(12.0))
                                                                .font_weight(FontWeight::MEDIUM)
                                                                .text_color(p.primary_btn_fg)
                                                                .child("Open in QuickTime"),
                                                        ),
                                                ),
                                        ),
                                )
                            }),
                    ),
            )
    }
}
