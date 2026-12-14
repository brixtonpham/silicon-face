use crate::gui::helpers::{StudioPalette, lucide_icon};
use crate::gui::learn_stage::LearnChapter;
use crate::gui::modes::{DeploymentMode, render_mode_principle_strip};
use crate::gui::StudioApp;
use gpui_kit::assets::IconName as LucideIcon;
use gpui_kit::component::progress::Progress;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use std::sync::atomic::Ordering;

impl StudioApp {
    pub fn render_live_stage(&self, p: StudioPalette, cx: &mut Context<Self>) -> impl IntoElement {
        let cam_name = self
            .status
            .cameras
            .get(self.selected_camera as usize)
            .cloned()
            .unwrap_or_else(|| "No Camera".into());
        let is_live = self.status.live_running;
        let vcam_want = self.state.virtual_cam_want.load(Ordering::Relaxed);
        let vcam_active = self.status.virtual_cam_active;
        let is_split = self.status.config.split_screen;
        let booting = self.status.boot_state != "ready";
        let live_mode = if self.active_mode == DeploymentMode::OneShotLive {
            DeploymentMode::OneShotLive
        } else {
            DeploymentMode::PersonaStudio
        };

        div()
            .flex_1()
            .h_full()
            .min_w_0()
            .flex()
            .flex_col()
            .bg(p.bg_viewport)
            .when(self.show_learn_guide, |el| {
                el.child(render_mode_principle_strip(
                    live_mode,
                    p,
                    cx.listener(|this, _, _, cx| {
                        this.open_learn_chapter(LearnChapter::Modes, cx);
                    }),
                    cx.listener(|this, _, _, cx| {
                        this.toggle_learn_guide(cx);
                    }),
                ))
            })
            // Full-bleed Metal viewport
            .child(
                div()
                    .relative()
                    .flex_1()
                    .w_full()
                    .min_h_0()
                    .flex()
                    .items_center()
                    .justify_center()
                    .overflow_hidden()
                    .when_some(self.live_frame.clone(), |el, frame| {
                        el.child(
                            img(frame)
                                .w_full()
                                .h_full()
                                .object_fit(ObjectFit::Contain),
                        )
                    })
                    .when(self.live_frame.is_none(), |el| {
                        if booting {
                            el.child(
                                div()
                                    .w(px(330.0))
                                    .p(px(20.0))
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
                                            .gap(px(8.0))
                                            .child(lucide_icon(LucideIcon::Cpu, 15.0, p.accent))
                                            .child(
                                                div()
                                                    .text_size(px(13.5))
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(p.text_primary)
                                                    .child("Warming Up Apple Silicon Engine"),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(12.0))
                                            .text_color(p.text_secondary)
                                            .child(self.status.boot_stage.clone()),
                                    )
                                    .child(
                                        Progress::new("boot-progress")
                                            .value(self.status.boot_progress as f32),
                                    ),
                            )
                        } else {
                            el.child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .items_center()
                                    .gap(px(8.0))
                                    .child(lucide_icon(LucideIcon::Camera, 28.0, rgb(0x525967).into()))
                                    .child(
                                        div()
                                            .text_size(px(14.5))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(rgb(0xF3F4F6))
                                            .child("Live Stage Ready"),
                                    )
                                    .child(
                                        div()
                                            .max_w(px(340.0))
                                            .text_center()
                                            .text_size(px(12.5))
                                            .text_color(rgb(0x8E95A4))
                                            .child("Select a camera in the bar below or press Space to start zero-copy CoreML + Metal face swap."),
                                    ),
                            )
                        }
                    })
                    // Live telemetry HUD pill (top-left) when streaming
                    .when(is_live, |el| {
                        let ms_txt = self
                            .status
                            .last_timings
                            .map(|t| format!("{:.1} ms", t.total_ms))
                            .unwrap_or_else(|| "—".into());
                        el.child(
                            div()
                                .absolute()
                                .top(px(14.0))
                                .left(px(14.0))
                                .px(px(10.0))
                                .py(px(5.0))
                                .rounded(px(8.0))
                                .bg(hsla(0.0, 0.0, 0.04, 0.72))
                                .flex()
                                .items_center()
                                .gap(px(8.0))
                                .child(div().size(px(7.0)).rounded_full().bg(p.success))
                                .child(
                                    div()
                                        .text_size(px(11.5))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(rgb(0xF3F4F6))
                                        .child(format!("{:.1} FPS · {ms_txt}", self.status.fps)),
                                )
                                .when(vcam_active, |hud| {
                                    hud.child(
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
                                })
                                .when(is_split, |hud| {
                                    hud.child(
                                        div()
                                            .px(px(6.0))
                                            .py(px(1.5))
                                            .rounded(px(4.0))
                                            .bg(hsla(0.0, 0.0, 1.0, 0.14))
                                            .text_size(px(10.0))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(rgb(0xE5E7EB))
                                            .child("SPLIT"),
                                    )
                                }),
                        )
                    }),
            )
            // Borderless full-width docked footer bar (zero floating pill-in-pill chrome!)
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
                    // Left: borderless camera switcher
                    .child(
                        div()
                            .id("camera-cycle-btn")
                            .px(px(10.0))
                            .py(px(6.0))
                            .rounded(px(7.0))
                            .cursor_pointer()
                            .hover(move |s| s.bg(p.bg_hover))
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .on_click(cx.listener(|this, _, _, cx| this.cycle_camera(cx)))
                            .child(
                                div()
                                    .text_size(px(12.5))
                                    .text_color(p.text_primary)
                                    .child(cam_name),
                            )
                            .child(lucide_icon(LucideIcon::ChevronDown, 13.0, p.text_muted)),
                    )
                    // Center/Right: clean studio controls
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .id("start-live-btn")
                                    .px(px(14.0))
                                    .py(px(7.0))
                                    .rounded(px(7.0))
                                    .cursor_pointer()
                                    .bg(if is_live { p.danger } else { p.primary_btn_bg })
                                    .flex()
                                    .items_center()
                                    .gap(px(6.0))
                                    .on_click(cx.listener(|this, _, _, cx| this.toggle_live(cx)))
                                    .child(lucide_icon(
                                        if is_live {
                                            LucideIcon::Square
                                        } else {
                                            LucideIcon::Play
                                        },
                                        13.0,
                                        if is_live {
                                            rgb(0xFFFFFF).into()
                                        } else {
                                            p.primary_btn_fg
                                        },
                                    ))
                                    .child(
                                        div()
                                            .text_size(px(12.5))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(if is_live {
                                                rgb(0xFFFFFF).into()
                                            } else {
                                                p.primary_btn_fg
                                            })
                                            .child(if is_live { "Stop Live" } else { "Start Live" }),
                                    ),
                            )
                            .child(
                                div()
                                    .id("vcam-btn")
                                    .px(px(11.0))
                                    .py(px(7.0))
                                    .rounded(px(7.0))
                                    .cursor_pointer()
                                    .bg(if vcam_want { p.accent_soft } else { transparent_black() })
                                    .hover(move |s| {
                                        s.bg(if vcam_want { p.accent_soft } else { p.bg_hover })
                                    })
                                    .flex()
                                    .items_center()
                                    .gap(px(6.0))
                                    .on_click(cx.listener(|this, _, _, cx| this.toggle_virtual_cam(cx)))
                                    .child(lucide_icon(
                                        LucideIcon::Radio,
                                        13.5,
                                        if vcam_want { p.accent } else { p.text_secondary },
                                    ))
                                    .child(
                                        div()
                                            .text_size(px(12.5))
                                            .font_weight(if vcam_want {
                                                FontWeight::MEDIUM
                                            } else {
                                                FontWeight::NORMAL
                                            })
                                            .text_color(if vcam_want {
                                                p.accent
                                            } else {
                                                p.text_secondary
                                            })
                                            .child("Virtual Cam"),
                                    ),
                            )
                            .child(
                                div()
                                    .id("mirror-btn")
                                    .px(px(10.0))
                                    .py(px(7.0))
                                    .rounded(px(7.0))
                                    .cursor_pointer()
                                    .bg(if self.mirror { p.bg_elevated } else { transparent_black() })
                                    .hover(move |s| s.bg(p.bg_hover))
                                    .flex()
                                    .items_center()
                                    .gap(px(5.0))
                                    .on_click(cx.listener(|this, _, _, cx| this.toggle_mirror(cx)))
                                    .child(lucide_icon(
                                        LucideIcon::FlipHorizontal2,
                                        13.5,
                                        if self.mirror { p.text_primary } else { p.text_secondary },
                                    ))
                                    .child(
                                        div()
                                            .text_size(px(12.5))
                                            .text_color(if self.mirror {
                                                p.text_primary
                                            } else {
                                                p.text_secondary
                                            })
                                            .child("Mirror"),
                                    ),
                            )
                            .child(
                                div()
                                    .id("split-btn")
                                    .px(px(10.0))
                                    .py(px(7.0))
                                    .rounded(px(7.0))
                                    .cursor_pointer()
                                    .bg(if is_split { p.bg_elevated } else { transparent_black() })
                                    .hover(move |s| s.bg(p.bg_hover))
                                    .flex()
                                    .items_center()
                                    .gap(px(5.0))
                                    .on_click(cx.listener(|this, _, _, cx| this.toggle_split(cx)))
                                    .child(lucide_icon(
                                        LucideIcon::Columns2,
                                        13.5,
                                        if is_split { p.text_primary } else { p.text_secondary },
                                    ))
                                    .child(
                                        div()
                                            .text_size(px(12.5))
                                            .text_color(if is_split {
                                                p.text_primary
                                            } else {
                                                p.text_secondary
                                            })
                                            .child("Split"),
                                    ),
                            )
                            .child(
                                div()
                                    .id("snapshot-btn")
                                    .p(px(7.0))
                                    .rounded(px(7.0))
                                    .cursor_pointer()
                                    .hover(move |s| s.bg(p.bg_hover))
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.prompt_save_live_snapshot(window, cx);
                                    }))
                                    .child(lucide_icon(
                                        LucideIcon::Download,
                                        14.0,
                                        if is_live { p.text_primary } else { p.text_muted },
                                    )),
                            ),
                    ),
            )
    }
}
