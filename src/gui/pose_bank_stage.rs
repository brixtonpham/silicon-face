use crate::gui::helpers::{StudioPalette, lucide_icon};
use crate::gui::learn_stage::LearnChapter;
use crate::gui::modes::{DeploymentMode, render_mode_principle_strip};
use crate::gui::StudioApp;
use gpui_kit::assets::IconName as LucideIcon;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

impl StudioApp {
    pub fn render_pose_bank_stage(&self, p: StudioPalette, cx: &mut Context<Self>) -> impl IntoElement {
        let views = self.status.source_views.clone();
        let view_count = views.len();
        let live_pose = *self.state.live_pose.lock().unwrap();
        let views_for_canvas = views.clone();

        div()
            .flex_1()
            .h_full()
            .min_w_0()
            .flex()
            .flex_col()
            .bg(p.bg_canvas)
            // Top bar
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
                            .child(lucide_icon(LucideIcon::ScanFace, 15.0, p.accent))
                            .child(
                                div()
                                    .text_size(px(13.0))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(p.text_primary)
                                    .child("Multi-Angle Pose Bank"),
                            )
                            .child(
                                div()
                                    .px(px(6.0))
                                    .py(px(1.5))
                                    .rounded(px(5.0))
                                    .bg(p.bg_elevated)
                                    .text_size(px(11.0))
                                    .text_color(p.text_secondary)
                                    .child(format!("{view_count} views")),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .id("pb-add-views-btn")
                                    .px(px(12.0))
                                    .py(px(6.0))
                                    .rounded(px(7.0))
                                    .cursor_pointer()
                                    .bg(p.primary_btn_bg)
                                    .flex()
                                    .items_center()
                                    .gap(px(5.0))
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.prompt_add_source_face(true, window, cx);
                                    }))
                                    .child(lucide_icon(LucideIcon::Plus, 13.5, p.primary_btn_fg))
                                    .child(
                                        div()
                                            .text_size(px(12.0))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(p.primary_btn_fg)
                                            .child("Add Angles…"),
                                    ),
                            )
                            .child(
                                div()
                                    .id("pb-replace-btn")
                                    .px(px(10.0))
                                    .py(px(6.0))
                                    .rounded(px(7.0))
                                    .cursor_pointer()
                                    .bg(p.bg_elevated)
                                    .hover(move |s| s.bg(p.bg_hover))
                                    .text_size(px(12.0))
                                    .text_color(p.text_secondary)
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.prompt_add_source_face(false, window, cx);
                                    }))
                                    .child("Replace Identity…"),
                            ),
                    ),
            )
            .when(self.show_learn_guide, |el| {
                el.child(render_mode_principle_strip(
                    DeploymentMode::PoseBank3D,
                    p,
                    cx.listener(|this, _, _, cx| {
                        this.open_learn_chapter(LearnChapter::Modes, cx);
                    }),
                    cx.listener(|this, _, _, cx| {
                        this.toggle_learn_guide(cx);
                    }),
                ))
            })
            // Main scrollable body: 2D Yaw x Pitch Coverage Map + Gallery Grid
            .child(
                div()
                    .id("pose-bank-scroll")
                    .flex_1()
                    .w_full()
                    .min_h_0()
                    .overflow_y_scroll()
                    .p(px(20.0))
                    .flex()
                    .flex_col()
                    .gap(px(20.0))
                    // Interactive 2D Pose Coverage Scatter Plot (native Metal vector canvas!)
                    .child(
                        div()
                            .w_full()
                            .p(px(16.0))
                            .rounded(px(12.0))
                            .bg(p.bg_panel)
                            .border_1()
                            .border_color(p.border)
                            .flex()
                            .flex_col()
                            .gap(px(10.0))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_size(px(12.5))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(p.text_primary)
                                            .child("Yaw × Pitch Embedding Coverage"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(11.0))
                                            .text_color(p.text_muted)
                                            .child("RBF softmax blending selects closest angles at 0.01 ms/frame"),
                                    ),
                            )
                            .child(
                                div()
                                    .relative()
                                    .w_full()
                                    .h(px(240.0))
                                    .rounded(px(8.0))
                                    .bg(p.bg_canvas)
                                    .overflow_hidden()
                                    .child(
                                        canvas(
                                            |bounds, _, _| bounds,
                                            move |bounds, _, window, _| {
                                                let cx_p = bounds.origin.x + bounds.size.width * 0.5;
                                                let cy_p = bounds.origin.y + bounds.size.height * 0.5;
                                                let rx = bounds.size.width * 0.42;
                                                let ry = bounds.size.height * 0.38;

                                                // Draw crosshair axes
                                                let axis_color = p.border;
                                                let mut h_axis = PathBuilder::stroke(px(1.0));
                                                h_axis.move_to(point(bounds.origin.x + px(16.0), cy_p));
                                                h_axis.line_to(point(bounds.origin.x + bounds.size.width - px(16.0), cy_p));
                                                if let Ok(path) = h_axis.build() {
                                                    window.paint_path(path, axis_color);
                                                }
                                                let mut v_axis = PathBuilder::stroke(px(1.0));
                                                v_axis.move_to(point(cx_p, bounds.origin.y + px(16.0)));
                                                v_axis.line_to(point(cx_p, bounds.origin.y + bounds.size.height - px(16.0)));
                                                if let Ok(path) = v_axis.build() {
                                                    window.paint_path(path, axis_color);
                                                }

                                                // Concentric target ellipses (33%, 66%, 100%)
                                                for frac in [0.33_f32, 0.66, 1.0] {
                                                    let mut ring = PathBuilder::stroke(px(1.0));
                                                    let segs = 48;
                                                    for i in 0..=segs {
                                                        let ang = (i as f32 / segs as f32) * std::f32::consts::TAU;
                                                        let pt = point(
                                                            cx_p + rx * frac * ang.cos(),
                                                            cy_p + ry * frac * ang.sin(),
                                                        );
                                                        if i == 0 {
                                                            ring.move_to(pt);
                                                        } else {
                                                            ring.line_to(pt);
                                                        }
                                                    }
                                                    if let Ok(path) = ring.build() {
                                                        window.paint_path(path, p.border_subtle);
                                                    }
                                                }

                                                // Plot each loaded source view (negative pitch = TILT UP = top!)
                                                for v in &views_for_canvas {
                                                    let nx = (v.yaw / 1.0).clamp(-1.0, 1.0);
                                                    let ny = (v.pitch / 0.85).clamp(-1.0, 1.0);
                                                    let pt = point(cx_p + rx * nx, cy_p + ry * ny);
                                                    // Outer halo
                                                    window.paint_quad(PaintQuad {
                                                        bounds: Bounds::centered_at(pt, size(px(22.0), px(22.0))),
                                                        corner_radii: Corners::all(px(11.0)),
                                                        background: p.accent_soft.into(),
                                                        border_widths: Edges::default(),
                                                        border_color: transparent_black(),
                                                        border_style: BorderStyle::Solid,
                                                    });
                                                    // Core dot
                                                    window.paint_quad(PaintQuad {
                                                        bounds: Bounds::centered_at(pt, size(px(10.0), px(10.0))),
                                                        corner_radii: Corners::all(px(5.0)),
                                                        background: p.accent.into(),
                                                        border_widths: Edges::all(px(1.5)),
                                                        border_color: p.bg_panel,
                                                        border_style: BorderStyle::Solid,
                                                    });
                                                }

                                                // Live head pose green cursor when camera is tracking
                                                if live_pose.face_detected {
                                                    let nx = (live_pose.yaw / 1.0).clamp(-1.0, 1.0);
                                                    let ny = (live_pose.pitch / 0.85).clamp(-1.0, 1.0);
                                                    let pt = point(cx_p + rx * nx, cy_p + ry * ny);
                                                    window.paint_quad(PaintQuad {
                                                        bounds: Bounds::centered_at(pt, size(px(18.0), px(18.0))),
                                                        corner_radii: Corners::all(px(9.0)),
                                                        background: p.success_soft.into(),
                                                        border_widths: Edges::all(px(2.0)),
                                                        border_color: p.success,
                                                        border_style: BorderStyle::Solid,
                                                    });
                                                }
                                            },
                                        )
                                        .size_full(),
                                    )
                                    // Axis edge labels (TILT UP -40° at top, TILT DOWN +40° at bottom!)
                                    .child(
                                        div()
                                            .absolute()
                                            .top(px(6.0))
                                            .left_0()
                                            .right_0()
                                            .flex()
                                            .justify_center()
                                            .text_size(px(10.0))
                                            .text_color(p.text_muted)
                                            .child("TILT UP (−40°)"),
                                    )
                                    .child(
                                        div()
                                            .absolute()
                                            .bottom(px(6.0))
                                            .left_0()
                                            .right_0()
                                            .flex()
                                            .justify_center()
                                            .text_size(px(10.0))
                                            .text_color(p.text_muted)
                                            .child("TILT DOWN (+40°)"),
                                    )
                                    .child(
                                        div()
                                            .absolute()
                                            .left(px(10.0))
                                            .top(px(112.0))
                                            .text_size(px(10.0))
                                            .text_color(p.text_muted)
                                            .child("LEFT (−60°)"),
                                    )
                                    .child(
                                        div()
                                            .absolute()
                                            .right(px(10.0))
                                            .top(px(112.0))
                                            .text_size(px(10.0))
                                            .text_color(p.text_muted)
                                            .child("RIGHT (+60°)"),
                                    ),
                            ),
                    )
                    // Loaded angle cards gallery
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .gap(px(12.0))
                            .children(views.into_iter().map(|v| {
                                let idx = v.idx;
                                let thumb = self.source_thumbs.get(idx).cloned().flatten();
                                let yaw_deg = (v.yaw * 62.0).round() as i32;
                                let pitch_deg = (v.pitch * 42.0).round() as i32;
                                div()
                                    .w(px(164.0))
                                    .rounded(px(10.0))
                                    .bg(p.bg_panel)
                                    .border_1()
                                    .border_color(p.border)
                                    .overflow_hidden()
                                    .flex()
                                    .flex_col()
                                    .child(
                                        div()
                                            .w_full()
                                            .h(px(140.0))
                                            .bg(p.bg_elevated)
                                            .overflow_hidden()
                                            .when_some(thumb, |el, t| {
                                                el.child(
                                                    img(t)
                                                        .size_full()
                                                        .object_fit(ObjectFit::Cover),
                                                )
                                            }),
                                    )
                                    .child(
                                        div()
                                            .p(px(10.0))
                                            .flex()
                                            .items_center()
                                            .justify_between()
                                            .gap(px(4.0))
                                            .child(
                                                div()
                                                    .min_w_0()
                                                    .flex_1()
                                                    .flex()
                                                    .flex_col()
                                                    .gap(px(2.0))
                                                    .child(
                                                        div()
                                                            .text_size(px(12.0))
                                                            .font_weight(FontWeight::MEDIUM)
                                                            .text_color(p.text_primary)
                                                            .truncate()
                                                            .child(v.name),
                                                    )
                                                    .child(
                                                        div()
                                                            .text_size(px(10.5))
                                                            .text_color(p.text_muted)
                                                            .child(format!(
                                                                "Y {:+}° · P {:+}°",
                                                                yaw_deg, pitch_deg
                                                            )),
                                                    ),
                                            )
                                            .child(
                                                div()
                                                    .id(SharedString::from(format!("pb-del-{idx}")))
                                                    .p(px(5.0))
                                                    .rounded(px(6.0))
                                                    .cursor_pointer()
                                                    .hover(move |s| s.bg(p.danger_soft))
                                                    .on_click(cx.listener(move |this, _, _, cx| {
                                                        this.remove_source_view(idx, cx);
                                                    }))
                                                    .child(lucide_icon(LucideIcon::Trash, 13.0, p.text_muted)),
                                            ),
                                    )
                            })),
                    ),
            )
    }
}
