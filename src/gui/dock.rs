use crate::gui::helpers::{StudioPalette, lucide_icon};
use crate::gui::{StudioApp, StudioTab};
use gpui_kit::assets::IconName as LucideIcon;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

/// Built-in sample cards shown at the top of the left Identity Dock.
const BUILTIN_PERSONAS: [(&str, &str, &str); 4] = [
    ("src_custom", "Custom FT", "v10.4 · 5-View"),
    ("src_user", "Sample A", "5-View Bank"),
    ("src_target2", "Sample B", "1-Shot"),
    ("src_target3", "Sample C", "1-Shot"),
];

impl StudioApp {
    pub fn render_identity_dock(&self, p: StudioPalette, cx: &mut Context<Self>) -> impl IntoElement {
        let active_swapper = self.status.config.swapper_model.clone();
        let active_enhancer = self.status.config.enhancer_model.clone();
        let active_dfm = self.status.active_dfm_id.clone();
        let view_count = self.status.source_views.len();
        let busy = self.busy_label.is_some();
        let is_fullhead = self.tab == StudioTab::Reenact;

        div()
            .id("identity-dock")
            .w(px(256.0))
            .h_full()
            .flex_shrink_0()
            .bg(p.bg_panel)
            .border_r_1()
            .border_color(p.border)
            .flex()
            .flex_col()
            .overflow_y_scroll()
            // 1. PERSONAS section
            .child(
                div()
                    .px(px(14.0))
                    .pt(px(14.0))
                    .pb(px(12.0))
                    .border_b_1()
                    .border_color(p.border_subtle)
                    .flex()
                    .flex_col()
                    .gap(px(4.0))
                    .child(
                        div()
                            .pb(px(6.0))
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_size(px(11.0))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(p.text_muted)
                                    .child("SAMPLE SUBJECTS"),
                            )
                            .when(busy, |el| {
                                el.child(
                                    div()
                                        .text_size(px(10.5))
                                        .text_color(p.accent)
                                        .child("Switching…"),
                                )
                            }),
                    )
                    .children(
                        BUILTIN_PERSONAS
                            .into_iter()
                            .filter(|(id, _, _)| *id != "src_custom" || self.sample_thumbs.contains_key(*id))
                            .map(|(sample_id, title, sub)| {
                        let is_selected = self.active_persona_id.as_deref() == Some(sample_id);
                        let thumb = self.sample_thumbs.get(sample_id).cloned();
                        let sid = sample_id.to_string();
                        div()
                            .id(SharedString::from(format!("persona-{sample_id}")))
                            .px(px(8.0))
                            .py(px(7.0))
                            .rounded(px(8.0))
                            .cursor_pointer()
                            .bg(if is_selected {
                                p.bg_elevated
                            } else {
                                transparent_black()
                            })
                            .hover(move |s| {
                                s.bg(if is_selected { p.bg_elevated } else { p.bg_hover })
                            })
                            .flex()
                            .items_center()
                            .justify_between()
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.select_persona(&sid, cx);
                            }))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(10.0))
                                    .child(
                                        div()
                                            .size(px(34.0))
                                            .rounded(px(8.0))
                                            .overflow_hidden()
                                            .bg(p.bg_active)
                                            .flex()
                                            .items_center()
                                            .justify_center()
                                            .when_some(thumb, |el, t| {
                                                el.child(
                                                    img(t)
                                                        .size_full()
                                                        .rounded(px(8.0))
                                                        .object_fit(ObjectFit::Cover),
                                                )
                                            }),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .flex_col()
                                            .gap(px(1.0))
                                            .child(
                                                div()
                                                    .text_size(px(12.5))
                                                    .font_weight(if is_selected {
                                                        FontWeight::SEMIBOLD
                                                    } else {
                                                        FontWeight::MEDIUM
                                                    })
                                                    .text_color(p.text_primary)
                                                    .child(title),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(11.0))
                                                    .text_color(p.text_muted)
                                                    .child(sub),
                                            ),
                                    ),
                            )
                            .when(is_selected, |el| {
                                el.child(div().size(px(6.0)).rounded_full().bg(p.text_primary))
                            })
                    })),
            )
            // 2. Contextual Left Dock Footer for Full-Head vs 2D Face-Swap Model Engine
            .when(is_fullhead, |el| {
                el.child(
                    div()
                        .px(px(14.0))
                        .py(px(12.0))
                        .flex()
                        .flex_col()
                        .gap(px(10.0))
                        .child(
                            div()
                                .id("dock-fh-upload-source")
                                .w_full()
                                .py(px(8.0))
                                .px(px(10.0))
                                .rounded(px(8.0))
                                .cursor_pointer()
                                .bg(p.bg_elevated)
                                .border_1()
                                .border_color(p.border)
                                .hover(move |s| s.bg(p.bg_hover))
                                .flex()
                                .items_center()
                                .justify_center()
                                .gap(px(6.0))
                                .on_click(cx.listener(|this, _, window, cx| {
                                    this.prompt_add_source_face(false, window, cx);
                                }))
                                .child(lucide_icon(LucideIcon::Upload, 13.0, p.text_primary))
                                .child(
                                    div()
                                        .text_size(px(11.5))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(p.text_primary)
                                        .child("Upload Source Portrait…"),
                                ),
                        )
                        .child(
                            div()
                                .p(px(10.0))
                                .rounded(px(8.0))
                                .bg(p.bg_canvas)
                                .border_1()
                                .border_color(p.border_subtle)
                                .flex()
                                .flex_col()
                                .gap(px(4.0))
                                .child(
                                    div()
                                        .text_size(px(10.5))
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(p.text_secondary)
                                        .child("1-Shot 3D Volume Cache"),
                                )
                                .child(
                                    div()
                                        .text_size(px(10.5))
                                        .text_color(p.text_muted)
                                        .child("Click any subject above or upload 1 frontal portrait. LPAppearance encodes its 3D volume once (~6 ms) and preserves 100% of hair, skull, ears, and skin."),
                                ),
                        ),
                )
            })
            // 2b. MODEL ENGINE section (2D Face-Swap tabs only)
            .when(!is_fullhead, |el| {
                el.child(
                div()
                    .px(px(14.0))
                    .py(px(12.0))
                    .border_b_1()
                    .border_color(p.border_subtle)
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
                                    .text_size(px(11.0))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(p.text_muted)
                                    .child("MODEL ENGINE"),
                            )
                            .child(
                                div()
                                    .px(px(6.0))
                                    .py(px(1.5))
                                    .rounded(px(5.0))
                                    .bg(p.bg_elevated)
                                    .text_size(px(10.0))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(p.text_secondary)
                                    .child("CoreML"),
                            ),
                    )
                    // Swapper picker
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(3.0))
                            .child(
                                div()
                                    .text_size(px(11.5))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(p.text_secondary)
                                    .child("Swapper"),
                            )
                            .children(self.status.swapper_models.iter().cloned().map(|m| {
                                let is_cur = active_dfm.is_none() && active_swapper == m.id;
                                let is_slop = m.badge.contains("Slop") || m.badge.contains("Low-Fi");
                                let mid = m.id.clone();
                                div()
                                    .id(SharedString::from(format!("swap-{}", m.id)))
                                    .px(px(8.0))
                                    .py(px(5.0))
                                    .rounded(px(6.0))
                                    .cursor_pointer()
                                    .bg(if is_cur { p.bg_elevated } else { transparent_black() })
                                    .hover(move |s| s.bg(if is_cur { p.bg_elevated } else { p.bg_hover }))
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.select_swapper_model(&mid, cx);
                                    }))
                                    .child(
                                        div()
                                            .text_size(px(12.0))
                                            .font_weight(if is_cur {
                                                FontWeight::MEDIUM
                                            } else {
                                                FontWeight::NORMAL
                                            })
                                            .text_color(if is_cur {
                                                p.text_primary
                                            } else if is_slop {
                                                p.text_muted
                                            } else {
                                                p.text_secondary
                                            })
                                            .child(m.name),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(10.5))
                                            .font_weight(if is_slop { FontWeight::MEDIUM } else { FontWeight::NORMAL })
                                            .text_color(if is_slop {
                                                p.warning
                                            } else if is_cur {
                                                p.accent
                                            } else {
                                                p.text_muted
                                            })
                                            .child(m.badge),
                                    )
                            })),
                    )
                    // Enhancer picker
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(3.0))
                            .child(
                                div()
                                    .text_size(px(11.5))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(p.text_secondary)
                                    .child("Face Enhancer"),
                            )
                            .child({
                                let is_off = active_enhancer == "none" || active_enhancer.is_empty();
                                div()
                                    .id("enh-none")
                                    .px(px(8.0))
                                    .py(px(5.0))
                                    .rounded(px(6.0))
                                    .cursor_pointer()
                                    .bg(if is_off { p.bg_elevated } else { transparent_black() })
                                    .hover(move |s| s.bg(if is_off { p.bg_elevated } else { p.bg_hover }))
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.select_enhancer_model("none", cx);
                                    }))
                                    .child(
                                        div()
                                            .text_size(px(12.0))
                                            .text_color(if is_off { p.text_primary } else { p.text_secondary })
                                            .child("Off (Native Metal)"),
                                    )
                                    .when(is_off, |el| {
                                        el.child(lucide_icon(LucideIcon::Check, 12.0, p.accent))
                                    })
                            })
                            .children(self.status.enhancer_models.iter().cloned().map(|m| {
                                let is_cur = active_enhancer == m.id;
                                let is_slop = m.badge.contains("Slop") || m.badge.contains("Low-Fi");
                                let mid = m.id.clone();
                                div()
                                    .id(SharedString::from(format!("enh-{}", m.id)))
                                    .px(px(8.0))
                                    .py(px(5.0))
                                    .rounded(px(6.0))
                                    .cursor_pointer()
                                    .bg(if is_cur { p.bg_elevated } else { transparent_black() })
                                    .hover(move |s| s.bg(if is_cur { p.bg_elevated } else { p.bg_hover }))
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.select_enhancer_model(&mid, cx);
                                    }))
                                    .child(
                                        div()
                                            .text_size(px(12.0))
                                            .text_color(if is_cur {
                                                p.text_primary
                                            } else if is_slop {
                                                p.text_muted
                                            } else {
                                                p.text_secondary
                                            })
                                            .child(m.name),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(10.5))
                                            .font_weight(if is_slop { FontWeight::MEDIUM } else { FontWeight::NORMAL })
                                            .text_color(if is_slop {
                                                p.warning
                                            } else if is_cur {
                                                p.accent
                                            } else {
                                                p.text_muted
                                            })
                                            .child(m.badge),
                                    )
                            })),
                    )
                    // Optional Auto-DFM list when models exist
                    .when(!self.status.dfm_models.is_empty(), |el| {
                        el.child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(px(3.0))
                                .child(
                                    div()
                                        .text_size(px(11.5))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(p.text_secondary)
                                        .child("Auto-DFM Override"),
                                )
                                .children(self.status.dfm_models.iter().cloned().map(|m| {
                                    let is_cur = active_dfm.as_deref() == Some(m.id.as_str());
                                    let mid = m.id.clone();
                                    div()
                                        .id(SharedString::from(format!("dfm-{}", m.id)))
                                        .px(px(8.0))
                                        .py(px(5.0))
                                        .rounded(px(6.0))
                                        .cursor_pointer()
                                        .bg(if is_cur { p.accent_soft } else { transparent_black() })
                                        .hover(move |s| s.bg(if is_cur { p.accent_soft } else { p.bg_hover }))
                                        .flex()
                                        .items_center()
                                        .justify_between()
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            let next = if is_cur { None } else { Some(mid.as_str()) };
                                            this.select_dfm_model(next, cx);
                                        }))
                                        .child(
                                            div()
                                                .text_size(px(11.5))
                                                .text_color(if is_cur { p.accent } else { p.text_secondary })
                                                .child(m.name),
                                        )
                                        .when(is_cur, |r| {
                                            r.child(lucide_icon(LucideIcon::Check, 12.0, p.accent))
                                        })
                                })),
                        )
                    }),
            )
            // 3. POSE BANK section
            .child(
                div()
                    .px(px(14.0))
                    .py(px(12.0))
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .child(
                        div()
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
                                            .text_size(px(11.0))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(p.text_muted)
                                            .child("POSE BANK"),
                                    )
                                    .child(
                                        div()
                                            .px(px(5.5))
                                            .py(px(1.0))
                                            .rounded(px(5.0))
                                            .bg(p.bg_elevated)
                                            .text_size(px(10.5))
                                            .text_color(p.text_secondary)
                                            .child(format!("{view_count}")),
                                    ),
                            )
                            .child(
                                div()
                                    .id("posebank-manage-link")
                                    .text_size(px(11.5))
                                    .text_color(p.accent)
                                    .cursor_pointer()
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.switch_tab(StudioTab::PoseBank, cx);
                                    }))
                                    .child("Manage"),
                            ),
                    )
                    .children(self.status.source_views.iter().cloned().map(|v| {
                        let thumb = self.source_thumbs.get(v.idx).cloned().flatten();
                        let idx = v.idx;
                        let yaw_deg = (v.yaw * 62.0).round() as i32;
                        let pitch_deg = (v.pitch * 42.0).round() as i32;
                        div()
                            .id(SharedString::from(format!("dock-view-{idx}")))
                            .px(px(6.0))
                            .py(px(5.0))
                            .rounded(px(7.0))
                            .hover(move |s| s.bg(p.bg_hover))
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(8.0))
                                    .min_w_0()
                                    .flex_1()
                                    .child(
                                        div()
                                            .size(px(26.0))
                                            .rounded_full()
                                            .overflow_hidden()
                                            .flex_shrink_0()
                                            .bg(p.bg_elevated)
                                            .when_some(thumb, |el, t| {
                                                el.child(
                                                    img(t)
                                                        .size_full()
                                                        .rounded_full()
                                                        .object_fit(ObjectFit::Cover),
                                                )
                                            }),
                                    )
                                    .child(
                                        div()
                                            .min_w_0()
                                            .flex_1()
                                            .flex()
                                            .flex_col()
                                            .child(
                                                div()
                                                    .text_size(px(11.5))
                                                    .text_color(p.text_primary)
                                                    .truncate()
                                                    .child(v.name),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(10.0))
                                                    .text_color(p.text_muted)
                                                    .child(format!(
                                                        "Yaw {:+}° · Pitch {:+}°",
                                                        yaw_deg, pitch_deg
                                                    )),
                                            ),
                                    ),
                            )
                            .child(
                                div()
                                    .id(SharedString::from(format!("dock-del-{idx}")))
                                    .p(px(4.0))
                                    .rounded(px(5.0))
                                    .cursor_pointer()
                                    .hover(move |s| s.bg(p.danger_soft))
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.remove_source_view(idx, cx);
                                    }))
                                    .child(lucide_icon(LucideIcon::Trash, 12.5, p.text_muted)),
                            )
                    }))
                    // Upload Custom Face button (native macOS NSOpenPanel)
                    .child(
                        div()
                            .id("dock-upload-face")
                            .mt(px(6.0))
                            .px(px(10.0))
                            .py(px(7.0))
                            .rounded(px(7.0))
                            .cursor_pointer()
                            .bg(p.bg_elevated)
                            .hover(move |s| s.bg(p.bg_hover))
                            .flex()
                            .items_center()
                            .justify_center()
                            .gap(px(6.0))
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.prompt_add_source_face(true, window, cx);
                            }))
                            .child(lucide_icon(LucideIcon::Upload, 13.0, p.text_secondary))
                            .child(
                                div()
                                    .text_size(px(12.0))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(p.text_primary)
                                    .child("Add Custom Face…"),
                            ),
                    ),
            )
            })
    }
}
