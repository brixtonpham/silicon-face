use crate::gui::helpers::{StudioPalette, lucide_icon, rgb_to_render_image};
use crate::gui::learn_stage::LearnChapter;
use crate::gui::modes::{DeploymentMode, render_mode_principle_strip};
use crate::gui::{StudioApp, StudioTab};
use crate::pipeline::StageTimings;
use gpui_kit::assets::IconName as LucideIcon;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use std::path::PathBuf;
use std::sync::Arc;

pub struct PhotoStageState {
    pub target_name: Option<String>,
    pub target_bytes: Option<Vec<u8>>,
    pub before_img: Option<Arc<RenderImage>>,
    pub after_img: Option<Arc<RenderImage>>,
    pub after_rgb: Option<(Vec<u8>, u32, u32)>,
    pub timings: Option<StageTimings>,
    pub wipe_pct: f32,
    pub dragging_wipe: bool,
    pub viewport_bounds: Bounds<Pixels>,
    pub busy: bool,
}

impl Default for PhotoStageState {
    fn default() -> Self {
        Self {
            target_name: None,
            target_bytes: None,
            before_img: None,
            after_img: None,
            after_rgb: None,
            timings: None,
            wipe_pct: 0.50,
            dragging_wipe: false,
            viewport_bounds: Bounds::default(),
            busy: false,
        }
    }
}

impl StudioApp {
    pub fn run_photo_swap_bytes(
        &mut self,
        name: String,
        bytes: Vec<u8>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.photo.target_name = Some(name);
        self.photo.target_bytes = Some(bytes.clone());
        self.photo.busy = true;
        cx.notify();

        let state = self.state.clone();
        cx.spawn_in(window, async move |weak, cx| {
            let res = cx
                .background_executor()
                .spawn(async move { state.swap_photo_bytes(&bytes) })
                .await;
            let _ = weak.update_in(cx, |this, window, cx| {
                this.photo.busy = false;
                match res {
                    Ok((before_rgb, bw, bh, after_rgb, aw, ah, timings)) => {
                        let b_img = rgb_to_render_image(&before_rgb, bw, bh);
                        let a_img = rgb_to_render_image(&after_rgb, aw, ah);
                        if let Some(old) = std::mem::replace(&mut this.photo.before_img, b_img) {
                            let _ = window.drop_image(old);
                        }
                        if let Some(old) = std::mem::replace(&mut this.photo.after_img, a_img) {
                            let _ = window.drop_image(old);
                        }
                        this.photo.after_rgb = Some((after_rgb, aw, ah));
                        this.photo.timings = Some(timings);
                        this.status = this.state.snapshot_status();
                        this.show_toast(
                            format!("Photo swapped in {:.1} ms", timings.total_ms),
                            false,
                        );
                    }
                    Err(e) => {
                        this.show_toast(format!("Photo swap failed: {e}"), true);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub fn prompt_choose_photo(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Choose Target Portrait".into()),
        });
        cx.spawn_in(window, async move |weak, cx| {
            if let Ok(Ok(Some(paths))) = rx.await {
                if let Some(path) = paths.into_iter().next() {
                    if let Ok(bytes) = std::fs::read(&path) {
                        let name = path
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("target.jpg")
                            .to_string();
                        let _ = weak.update_in(cx, |this, window, cx| {
                            this.run_photo_swap_bytes(name, bytes, window, cx);
                        });
                    }
                }
            }
        })
        .detach();
    }

    pub fn prompt_save_photo(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some((rgb, w, h)) = self.photo.after_rgb.clone() else {
            self.show_toast("Swap a photo first before saving.".into(), true);
            cx.notify();
            return;
        };
        let home = PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into()));
        let dir = home.join("Desktop");
        let rx = cx.prompt_for_new_path(&dir, Some("silicon-face-swap.png"));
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

    pub fn render_photo_stage(&self, p: StudioPalette, cx: &mut Context<Self>) -> impl IntoElement {
        let target_samples: Vec<_> = self
            .state
            .samples
            .iter()
            .filter(|s| s.kind == "target")
            .cloned()
            .collect();
        let has_result = self.photo.before_img.is_some() && self.photo.after_img.is_some();
        let wipe_pct = self.photo.wipe_pct.clamp(0.02, 0.98);
        let busy = self.photo.busy;
        let can_reswap = self.photo.target_bytes.is_some() && !busy;
        let timings = self.photo.timings;
        let entity = cx.entity().clone();

        div()
            .flex_1()
            .h_full()
            .min_w_0()
            .flex()
            .flex_col()
            .bg(p.bg_viewport)
            // Top bar: sample targets + Choose Photo + Re-Swap + Save PNG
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
                            .child(
                                div()
                                    .id("photo-choose-btn")
                                    .px(px(12.0))
                                    .py(px(6.0))
                                    .rounded(px(7.0))
                                    .cursor_pointer()
                                    .bg(p.primary_btn_bg)
                                    .flex()
                                    .items_center()
                                    .gap(px(6.0))
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.prompt_choose_photo(window, cx);
                                    }))
                                    .child(lucide_icon(LucideIcon::FolderOpen, 13.5, p.primary_btn_fg))
                                    .child(
                                        div()
                                            .text_size(px(12.0))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(p.primary_btn_fg)
                                            .child("Choose Photo…"),
                                    ),
                            )
                            .children(target_samples.into_iter().map(|s| {
                                let name = s.name.clone();
                                let path = s.path.clone();
                                let active = self.photo.target_name.as_deref() == Some(name.as_str());
                                div()
                                    .id(SharedString::from(format!("photo-sample-{}", s.id)))
                                    .px(px(10.0))
                                    .py(px(6.0))
                                    .rounded(px(7.0))
                                    .cursor_pointer()
                                    .bg(if active { p.bg_elevated } else { transparent_black() })
                                    .hover(move |st| st.bg(p.bg_hover))
                                    .text_size(px(12.0))
                                    .text_color(if active { p.text_primary } else { p.text_secondary })
                                    .on_click(cx.listener(move |this, _, window, cx| {
                                        if let Ok(bytes) = std::fs::read(&path) {
                                            this.run_photo_swap_bytes(name.clone(), bytes, window, cx);
                                        }
                                    }))
                                    .child(s.name)
                            })),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .when(can_reswap, |el| {
                                el.child(
                                    div()
                                        .id("photo-reswap-btn")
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
                                            if let (Some(name), Some(bytes)) = (
                                                this.photo.target_name.clone(),
                                                this.photo.target_bytes.clone(),
                                            ) {
                                                this.run_photo_swap_bytes(name, bytes, window, cx);
                                            }
                                        }))
                                        .child(lucide_icon(LucideIcon::RefreshCw, 13.0, p.text_primary))
                                        .child(
                                            div()
                                                .text_size(px(12.0))
                                                .text_color(p.text_primary)
                                                .child("Re-Swap"),
                                        ),
                                )
                            })
                            .when(has_result, |el| {
                                el.child(
                                    div()
                                        .id("photo-verify-kyc-btn")
                                        .px(px(10.0))
                                        .py(px(6.0))
                                        .rounded(px(7.0))
                                        .cursor_pointer()
                                        .bg(p.accent_soft)
                                        .hover(move |s| s.bg(p.bg_hover))
                                        .flex()
                                        .items_center()
                                        .gap(px(5.0))
                                        .on_click(cx.listener(|this, _, window, cx| {
                                            if let Some((rgb, w, h)) = this.photo.after_rgb.as_ref() {
                                                match crate::server::encode_rgb_jpeg(rgb, *w, *h, 95) {
                                                    Ok(jpg) => {
                                                        let label = this
                                                            .photo
                                                            .target_name
                                                            .clone()
                                                            .unwrap_or_else(|| "1-Shot Result".into());
                                                        this.switch_tab(StudioTab::Kyc, cx);
                                                        this.run_static_kyc_prebuilt_jpeg(jpg, label, window, cx);
                                                    }
                                                    Err(e) => {
                                                        this.show_toast(format!("JPEG encode error: {e}"), true);
                                                        cx.notify();
                                                    }
                                                }
                                            }
                                        }))
                                        .child(lucide_icon(LucideIcon::ShieldCheck, 13.0, p.accent))
                                        .child(
                                            div()
                                                .text_size(px(12.0))
                                                .font_weight(FontWeight::MEDIUM)
                                                .text_color(p.accent)
                                                .child("Audit in Anti-Deepfake"),
                                        ),
                                )
                                .child(
                                    div()
                                        .id("photo-save-btn")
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
                                            this.prompt_save_photo(window, cx);
                                        }))
                                        .child(lucide_icon(LucideIcon::Download, 13.0, p.text_primary))
                                        .child(
                                            div()
                                                .text_size(px(12.0))
                                                .text_color(p.text_primary)
                                                .child("Save PNG"),
                                        ),
                                )
                            }),
                    ),
            )
            .when(self.show_learn_guide, |el| {
                el.child(render_mode_principle_strip(
                    DeploymentMode::OneShotPhoto,
                    p,
                    cx.listener(|this, _, _, cx| {
                        this.open_learn_chapter(LearnChapter::Modes, cx);
                    }),
                    cx.listener(|this, _, _, cx| {
                        this.toggle_learn_guide(cx);
                    }),
                ))
            })
            // Center interactive draggable Before/After wipe viewer
            .child(
                div()
                    .id("photo-wipe-viewport")
                    .relative()
                    .flex_1()
                    .w_full()
                    .min_h_0()
                    .overflow_hidden()
                    .flex()
                    .items_center()
                    .justify_center()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                            let b = this.photo.viewport_bounds;
                            if b.size.width > px(10.0) {
                                let rel = ((ev.position.x - b.origin.x) / b.size.width).clamp(0.02, 0.98);
                                this.photo.wipe_pct = rel;
                                this.photo.dragging_wipe = true;
                                cx.notify();
                            }
                        }),
                    )
                    .on_mouse_move(cx.listener(|this, ev: &MouseMoveEvent, _, cx| {
                        if this.photo.dragging_wipe {
                            let b = this.photo.viewport_bounds;
                            if b.size.width > px(10.0) {
                                this.photo.wipe_pct =
                                    ((ev.position.x - b.origin.x) / b.size.width).clamp(0.02, 0.98);
                                cx.notify();
                            }
                        }
                    }))
                    .on_mouse_up(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            this.photo.dragging_wipe = false;
                            cx.notify();
                        }),
                    )
                    .when(has_result, |el| {
                        let before = self.photo.before_img.clone().unwrap();
                        let after = self.photo.after_img.clone().unwrap();
                        let e_bounds = entity.clone();
                        el
                            // After image (full frame right side)
                            .child(
                                div()
                                    .absolute()
                                    .inset_0()
                                    .p(px(20.0))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .child(img(after).size_full().object_fit(ObjectFit::Contain)),
                            )
                            // Clipped Before image (left portion up to wipe_pct)
                            .child(
                                div()
                                    .absolute()
                                    .top_0()
                                    .left_0()
                                    .bottom_0()
                                    .w(relative(wipe_pct))
                                    .overflow_hidden()
                                    .child(
                                        div()
                                            .w(if self.photo.viewport_bounds.size.width > px(10.0) {
                                                self.photo.viewport_bounds.size.width
                                            } else {
                                                px(760.0)
                                            })
                                            .h_full()
                                            .p(px(20.0))
                                            .flex()
                                            .items_center()
                                            .justify_center()
                                            .child(
                                                img(before)
                                                    .size_full()
                                                    .object_fit(ObjectFit::Contain),
                                            ),
                                    ),
                            )
                            // Bounds tracker + crisp divider handle drawn cleanly in Metal canvas
                            .child(
                                canvas(
                                    move |bounds, _, cx| {
                                        e_bounds.update(cx, |this, _| {
                                            this.photo.viewport_bounds = bounds;
                                        });
                                        bounds
                                    },
                                    move |bounds, _, window, _| {
                                        let x = bounds.origin.x + bounds.size.width * wipe_pct;
                                        let mut pb = PathBuilder::stroke(px(1.5));
                                        pb.move_to(point(x, bounds.origin.y));
                                        pb.line_to(point(x, bounds.origin.y + bounds.size.height));
                                        if let Ok(path) = pb.build() {
                                            window.paint_path(path, hsla(0.0, 0.0, 1.0, 0.85));
                                        }
                                        // Tactile center handle pill
                                        let cy = bounds.origin.y + bounds.size.height * 0.5;
                                        window.paint_quad(PaintQuad {
                                            bounds: Bounds::centered_at(
                                                point(x, cy),
                                                size(px(26.0), px(26.0)),
                                            ),
                                            corner_radii: Corners::all(px(13.0)),
                                            background: rgb(0xF3F4F6).into(),
                                            border_widths: Edges::all(px(1.5)),
                                            border_color: hsla(0.0, 0.0, 0.0, 0.35),
                                            border_style: BorderStyle::Solid,
                                        });
                                    },
                                )
                                .absolute()
                                .inset_0(),
                            )
                            // Before / After corner labels
                            .child(
                                div()
                                    .absolute()
                                    .top(px(14.0))
                                    .left(px(14.0))
                                    .px(px(8.0))
                                    .py(px(3.0))
                                    .rounded(px(6.0))
                                    .bg(hsla(0.0, 0.0, 0.04, 0.72))
                                    .text_size(px(11.0))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(rgb(0xE5E7EB))
                                    .child("ORIGINAL"),
                            )
                            .child(
                                div()
                                    .absolute()
                                    .top(px(14.0))
                                    .right(px(14.0))
                                    .px(px(8.0))
                                    .py(px(3.0))
                                    .rounded(px(6.0))
                                    .bg(hsla(0.0, 0.0, 0.04, 0.72))
                                    .text_size(px(11.0))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(rgb(0xE5E7EB))
                                    .child("SWAPPED"),
                            )
                    })
                    .when(!has_result, |el| {
                        el.child(
                            div()
                                .flex()
                                .flex_col()
                                .items_center()
                                .gap(px(8.0))
                                .child(lucide_icon(LucideIcon::Image, 28.0, rgb(0x525967).into()))
                                .child(
                                    div()
                                        .text_size(px(14.0))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(rgb(0xF3F4F6))
                                        .child(if busy {
                                            "Swapping Photo on Apple Silicon…"
                                        } else {
                                            "Photo Swap Studio"
                                        }),
                                )
                                .child(
                                    div()
                                        .text_size(px(12.5))
                                        .text_color(rgb(0x8E95A4))
                                        .child("Pick a sample portrait or choose any image to inspect interactive Before / After wipe."),
                                ),
                        )
                    }),
            )
            // Bottom telemetry footer strip
            .when_some(timings, |el, t| {
                el.child(
                    div()
                        .h(px(36.0))
                        .px(px(16.0))
                        .bg(p.bg_panel)
                        .border_t_1()
                        .border_color(p.border)
                        .flex()
                        .items_center()
                        .justify_between()
                        .text_size(px(11.5))
                        .text_color(p.text_secondary)
                        .child(format!(
                            "Total {:.1} ms  ·  SCRFD {:.1} ms  ·  Warp {:.2} ms  ·  Swap||Parse {:.1} ms  ·  Mask+Lab {:.2} ms  ·  Metal {:.2} ms",
                            t.total_ms, t.det_ms, t.warp_ms, t.infer_ms, t.mask_lab_ms, t.metal_blend_ms
                        ))
                        .child("Drag divider to compare"),
                )
            })
    }
}
