use crate::gui::helpers::{StudioPalette, lucide_icon};
use crate::gui::StudioApp;
use crate::server::ConfigPatch;
use gpui_kit::assets::IconName as LucideIcon;
use gpui_kit::component::slider::{Slider, SliderEvent, SliderState, SliderValue};
use gpui_kit::component::switch::Switch;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum StudioPreset {
    Natural,
    High,
    Fast,
}

/// Holds all interactive GPUI SliderState entities for the right-hand InspectorPanel.
pub struct InspectorSliders {
    pub id_weight: Entity<SliderState>,
    pub face_shape: Entity<SliderState>,
    pub color_strength: Entity<SliderState>,
    pub skin_tone: Entity<SliderState>,
    pub sharpen: Entity<SliderState>,
    pub pore_transfer: Entity<SliderState>,
    pub enhancer_blend: Entity<SliderState>,
    pub mask_blur: Entity<SliderState>,
    pub mask_low: Entity<SliderState>,
    pub mask_high: Entity<SliderState>,
    pub _subs: Vec<Subscription>,
}

impl InspectorSliders {
    pub fn new(cfg: &crate::config::PipelineConfig, cx: &mut Context<StudioApp>) -> Self {
        let mk = |min: f32, max: f32, step: f32, val: f32, cx: &mut Context<StudioApp>| {
            cx.new(|_| {
                SliderState::new()
                    .min(min)
                    .max(max)
                    .step(step)
                    .default_value(val)
            })
        };

        let id_weight = mk(0.0, 1.0, 0.01, cfg.id_weight, cx);
        let face_shape = mk(0.0, 1.0, 0.01, cfg.face_shape_strength, cx);
        let color_strength = mk(0.0, 1.0, 0.01, cfg.color_strength, cx);
        let skin_tone = mk(0.0, 1.0, 0.01, cfg.skin_tone_preserve, cx);
        let sharpen = mk(0.0, 1.0, 0.01, cfg.sharpen_strength, cx);
        let pore_transfer = mk(0.0, 0.5, 0.01, cfg.pore_transfer, cx);
        let enhancer_blend = mk(0.0, 1.0, 0.01, cfg.enhancer_blend, cx);
        let mask_blur = mk(0.0, 12.0, 0.5, cfg.mask_blur_sigma, cx);
        let mask_low = mk(0.0, 0.85, 0.01, cfg.mask_low, cx);
        let mask_high = mk(0.15, 1.0, 0.01, cfg.mask_high, cx);

        let val_of = |ev: &SliderEvent| match *ev {
            SliderEvent::Change(SliderValue::Single(v))
            | SliderEvent::Release(SliderValue::Single(v)) => Some(v),
            _ => None,
        };

        let mut subs = Vec::new();
        subs.push(cx.subscribe(&id_weight, move |this, _, ev: &SliderEvent, cx| {
            if let Some(v) = val_of(ev) {
                this.patch_config(ConfigPatch { id_weight: Some(v), ..Default::default() }, cx);
            }
        }));
        subs.push(cx.subscribe(&face_shape, move |this, _, ev: &SliderEvent, cx| {
            if let Some(v) = val_of(ev) {
                this.patch_config(ConfigPatch { face_shape_strength: Some(v), ..Default::default() }, cx);
            }
        }));
        subs.push(cx.subscribe(&color_strength, move |this, _, ev: &SliderEvent, cx| {
            if let Some(v) = val_of(ev) {
                this.patch_config(ConfigPatch { color_strength: Some(v), ..Default::default() }, cx);
            }
        }));
        subs.push(cx.subscribe(&skin_tone, move |this, _, ev: &SliderEvent, cx| {
            if let Some(v) = val_of(ev) {
                this.patch_config(ConfigPatch { skin_tone_preserve: Some(v), ..Default::default() }, cx);
            }
        }));
        subs.push(cx.subscribe(&sharpen, move |this, _, ev: &SliderEvent, cx| {
            if let Some(v) = val_of(ev) {
                this.patch_config(ConfigPatch { sharpen_strength: Some(v), ..Default::default() }, cx);
            }
        }));
        subs.push(cx.subscribe(&pore_transfer, move |this, _, ev: &SliderEvent, cx| {
            if let Some(v) = val_of(ev) {
                this.patch_config(ConfigPatch { pore_transfer: Some(v), ..Default::default() }, cx);
            }
        }));
        subs.push(cx.subscribe(&enhancer_blend, move |this, _, ev: &SliderEvent, cx| {
            if let Some(v) = val_of(ev) {
                this.patch_config(ConfigPatch { enhancer_blend: Some(v), ..Default::default() }, cx);
            }
        }));
        subs.push(cx.subscribe(&mask_blur, move |this, _, ev: &SliderEvent, cx| {
            if let Some(v) = val_of(ev) {
                this.patch_config(ConfigPatch { mask_blur_sigma: Some(v), ..Default::default() }, cx);
            }
        }));
        subs.push(cx.subscribe(&mask_low, move |this, _, ev: &SliderEvent, cx| {
            if let Some(v) = val_of(ev) {
                this.patch_config(ConfigPatch { mask_low: Some(v), ..Default::default() }, cx);
            }
        }));
        subs.push(cx.subscribe(&mask_high, move |this, _, ev: &SliderEvent, cx| {
            if let Some(v) = val_of(ev) {
                this.patch_config(ConfigPatch { mask_high: Some(v), ..Default::default() }, cx);
            }
        }));

        Self {
            id_weight,
            face_shape,
            color_strength,
            skin_tone,
            sharpen,
            pore_transfer,
            enhancer_blend,
            mask_blur,
            mask_low,
            mask_high,
            _subs: subs,
        }
    }

    pub fn sync_from_config(
        &self,
        cfg: &crate::config::PipelineConfig,
        window: &mut Window,
        cx: &mut Context<StudioApp>,
    ) {
        self.id_weight.update(cx, |s, cx| s.set_value(cfg.id_weight, window, cx));
        self.face_shape.update(cx, |s, cx| s.set_value(cfg.face_shape_strength, window, cx));
        self.color_strength.update(cx, |s, cx| s.set_value(cfg.color_strength, window, cx));
        self.skin_tone.update(cx, |s, cx| s.set_value(cfg.skin_tone_preserve, window, cx));
        self.sharpen.update(cx, |s, cx| s.set_value(cfg.sharpen_strength, window, cx));
        self.pore_transfer.update(cx, |s, cx| s.set_value(cfg.pore_transfer, window, cx));
        self.enhancer_blend.update(cx, |s, cx| s.set_value(cfg.enhancer_blend, window, cx));
        self.mask_blur.update(cx, |s, cx| s.set_value(cfg.mask_blur_sigma, window, cx));
        self.mask_low.update(cx, |s, cx| s.set_value(cfg.mask_low, window, cx));
        self.mask_high.update(cx, |s, cx| s.set_value(cfg.mask_high, window, cx));
    }
}

fn slider_row(
    label: &'static str,
    value_text: String,
    slider: &Entity<SliderState>,
    p: StudioPalette,
) -> Div {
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
                        .text_size(px(12.0))
                        .text_color(p.text_primary)
                        .child(label),
                )
                .child(
                    div()
                        .text_size(px(11.5))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(p.text_secondary)
                        .child(value_text),
                ),
        )
        .child(Slider::new(slider))
}

fn stage_bar(label: &'static str, ms: f64, total: f64, bar_color: Hsla, p: StudioPalette) -> Div {
    let pct = if total > 0.1 {
        ((ms / total) * 100.0).clamp(2.0, 100.0) as f32
    } else {
        0.0
    };
    div()
        .flex()
        .flex_col()
        .gap(px(3.0))
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .child(div().text_size(px(11.0)).text_color(p.text_secondary).child(label))
                .child(
                    div()
                        .text_size(px(11.0))
                        .text_color(p.text_primary)
                        .child(format!("{ms:.2} ms")),
                ),
        )
        .child(
            div()
                .w_full()
                .h(px(4.0))
                .rounded_full()
                .bg(p.bg_elevated)
                .overflow_hidden()
                .child(
                    div()
                        .h_full()
                        .w(relative(pct / 100.0))
                        .rounded_full()
                        .bg(bar_color),
                ),
        )
}

impl StudioApp {
    pub fn apply_preset(&mut self, preset: StudioPreset, window: &mut Window, cx: &mut Context<Self>) {
        self.active_preset = Some(preset);
        let patch = match preset {
            StudioPreset::Natural => ConfigPatch {
                id_weight: Some(0.65),
                face_shape_strength: Some(0.55),
                color_strength: Some(0.85),
                skin_tone_preserve: Some(0.88),
                sharpen_strength: Some(0.35),
                pore_transfer: Some(0.14),
                mask_low: Some(0.30),
                mask_high: Some(0.72),
                mask_blur_sigma: Some(4.5),
                use_laplacian: Some(true),
                use_semantic_mask: Some(true),
                use_one_euro: Some(true),
                ..Default::default()
            },
            StudioPreset::High => ConfigPatch {
                id_weight: Some(0.78),
                face_shape_strength: Some(0.68),
                color_strength: Some(0.90),
                skin_tone_preserve: Some(0.90),
                sharpen_strength: Some(0.45),
                pore_transfer: Some(0.18),
                mask_low: Some(0.28),
                mask_high: Some(0.72),
                mask_blur_sigma: Some(4.0),
                use_laplacian: Some(true),
                use_semantic_mask: Some(true),
                use_one_euro: Some(true),
                ..Default::default()
            },
            StudioPreset::Fast => ConfigPatch {
                id_weight: Some(0.65),
                face_shape_strength: Some(0.0),
                color_strength: Some(0.75),
                skin_tone_preserve: Some(0.82),
                sharpen_strength: Some(0.25),
                pore_transfer: Some(0.08),
                mask_blur_sigma: Some(3.5),
                use_laplacian: Some(false),
                use_semantic_mask: Some(false),
                use_one_euro: Some(true),
                ..Default::default()
            },
        };
        self.state.apply_config_patch(patch);
        let target_enhancer = match preset {
            StudioPreset::High => {
                if self.status.enhancer_models.iter().any(|m| m.id == "gfpgan_1.4.onnx") {
                    "gfpgan_1.4.onnx"
                } else {
                    "none"
                }
            }
            StudioPreset::Natural | StudioPreset::Fast => "none",
        };
        if self.status.config.enhancer_model != target_enhancer {
            self.select_enhancer_model(target_enhancer, cx);
        }
        self.status = self.state.snapshot_status();
        self.sliders.sync_from_config(&self.status.config, window, cx);
        cx.notify();
    }

    pub fn render_inspector(&self, p: StudioPalette, cx: &mut Context<Self>) -> impl IntoElement {
        let cfg = &self.status.config;
        let has_enhancer = cfg.enhancer_model != "none" && !cfg.enhancer_model.is_empty();
        let active_preset = self.active_preset;

        div()
            .id("inspector-panel")
            .w(px(292.0))
            .h_full()
            .flex_shrink_0()
            .bg(p.bg_panel)
            .border_l_1()
            .border_color(p.border)
            .flex()
            .flex_col()
            .overflow_y_scroll()
            // 1. PRESET (flat 3-column flush grid — zero cramped inner border!)
            .child(
                div()
                    .px(px(14.0))
                    .pt(px(14.0))
                    .pb(px(12.0))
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
                            .child("PRESET"),
                    )
                    .child(
                        div()
                            .w_full()
                            .p(px(3.0))
                            .rounded(px(8.0))
                            .bg(p.bg_elevated)
                            .flex()
                            .items_center()
                            .gap(px(2.0))
                            .children(
                                [
                                    (StudioPreset::Natural, "Natural"),
                                    (StudioPreset::High, "High"),
                                    (StudioPreset::Fast, "Fast"),
                                ]
                                .into_iter()
                                .map(|(preset, label)| {
                                    let is_on = active_preset == Some(preset);
                                    div()
                                        .id(SharedString::from(format!("preset-{label}")))
                                        .flex_1()
                                        .py(px(5.0))
                                        .rounded(px(6.0))
                                        .cursor_pointer()
                                        .bg(if is_on { p.bg_panel } else { transparent_black() })
                                        .hover(move |s| {
                                            s.bg(if is_on { p.bg_panel } else { p.bg_hover })
                                        })
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .on_click(cx.listener(move |this, _, window, cx| {
                                            this.apply_preset(preset, window, cx);
                                        }))
                                        .child(
                                            div()
                                                .text_size(px(12.0))
                                                .font_weight(if is_on {
                                                    FontWeight::SEMIBOLD
                                                } else {
                                                    FontWeight::NORMAL
                                                })
                                                .text_color(if is_on {
                                                    p.text_primary
                                                } else {
                                                    p.text_secondary
                                                })
                                                .child(label),
                                        )
                                }),
                            ),
                    ),
            )
            // 2. IDENTITY & SHAPE (collapsible)
            .child(
                div()
                    .px(px(14.0))
                    .py(px(12.0))
                    .border_b_1()
                    .border_color(p.border_subtle)
                    .flex()
                    .flex_col()
                    .gap(px(12.0))
                    .child(
                        div()
                            .id("sec-identity")
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .justify_between()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.sec_identity_open = !this.sec_identity_open;
                                cx.notify();
                            }))
                            .child(
                                div()
                                    .text_size(px(12.0))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(p.text_primary)
                                    .child("Identity & Shape"),
                            )
                            .child(lucide_icon(
                                if self.sec_identity_open {
                                    LucideIcon::ChevronDown
                                } else {
                                    LucideIcon::ChevronRight
                                },
                                13.0,
                                p.text_muted,
                            )),
                    )
                    .when(self.sec_identity_open, |el| {
                        el.child(slider_row(
                            "Identity Strength",
                            format!("{}%", (cfg.id_weight * 100.0).round() as i32),
                            &self.sliders.id_weight,
                            p,
                        ))
                        .child(slider_row(
                            "Face Shape Match",
                            format!("{}%", (cfg.face_shape_strength * 100.0).round() as i32),
                            &self.sliders.face_shape,
                            p,
                        ))
                    }),
            )
            // 3. COLOR & TEXTURE (collapsible)
            .child(
                div()
                    .px(px(14.0))
                    .py(px(12.0))
                    .border_b_1()
                    .border_color(p.border_subtle)
                    .flex()
                    .flex_col()
                    .gap(px(12.0))
                    .child(
                        div()
                            .id("sec-color")
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .justify_between()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.sec_color_open = !this.sec_color_open;
                                cx.notify();
                            }))
                            .child(
                                div()
                                    .text_size(px(12.0))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(p.text_primary)
                                    .child("Color & Texture"),
                            )
                            .child(lucide_icon(
                                if self.sec_color_open {
                                    LucideIcon::ChevronDown
                                } else {
                                    LucideIcon::ChevronRight
                                },
                                13.0,
                                p.text_muted,
                            )),
                    )
                    .when(self.sec_color_open, |el| {
                        el.child(slider_row(
                            "Skin Color Match",
                            format!("{}%", (cfg.color_strength * 100.0).round() as i32),
                            &self.sliders.color_strength,
                            p,
                        ))
                        .child(slider_row(
                            "Source Skin Tone",
                            format!("{}%", (cfg.skin_tone_preserve * 100.0).round() as i32),
                            &self.sliders.skin_tone,
                            p,
                        ))
                        .child(slider_row(
                            "Clarity / Sharpness",
                            format!("{}%", (cfg.sharpen_strength * 100.0).round() as i32),
                            &self.sliders.sharpen,
                            p,
                        ))
                        .child(slider_row(
                            "Micro-Pore Transfer",
                            format!("{}%", (cfg.pore_transfer * 100.0).round() as i32),
                            &self.sliders.pore_transfer,
                            p,
                        ))
                        .when(has_enhancer, |inner| {
                            inner.child(slider_row(
                                "Enhancer Blend",
                                format!("{}%", (cfg.enhancer_blend * 100.0).round() as i32),
                                &self.sliders.enhancer_blend,
                                p,
                            ))
                        })
                    }),
            )
            // 4. PIPELINE & MASKS (collapsible)
            .child(
                div()
                    .px(px(14.0))
                    .py(px(12.0))
                    .border_b_1()
                    .border_color(p.border_subtle)
                    .flex()
                    .flex_col()
                    .gap(px(11.0))
                    .child(
                        div()
                            .id("sec-pipeline")
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .justify_between()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.sec_pipeline_open = !this.sec_pipeline_open;
                                cx.notify();
                            }))
                            .child(
                                div()
                                    .text_size(px(12.0))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(p.text_primary)
                                    .child("Pipeline & Masks"),
                            )
                            .child(lucide_icon(
                                if self.sec_pipeline_open {
                                    LucideIcon::ChevronDown
                                } else {
                                    LucideIcon::ChevronRight
                                },
                                13.0,
                                p.text_muted,
                            )),
                    )
                    .when(self.sec_pipeline_open, |el| {
                        let use_lap = cfg.use_laplacian;
                        let use_sem = cfg.use_semantic_mask;
                        let use_oe = cfg.use_one_euro;
                        let prot_mouth = cfg.protect_mouth;
                        let prot_glasses = cfg.protect_glasses;
                        el.child(slider_row(
                            "Mask Feather",
                            format!("{:.1} px", cfg.mask_blur_sigma),
                            &self.sliders.mask_blur,
                            p,
                        ))
                        .child(slider_row(
                            "Mask Low Floor",
                            format!("{}%", (cfg.mask_low * 100.0).round() as i32),
                            &self.sliders.mask_low,
                            p,
                        ))
                        .child(slider_row(
                            "Mask High Clip",
                            format!("{}%", (cfg.mask_high * 100.0).round() as i32),
                            &self.sliders.mask_high,
                            p,
                        ))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(div().text_size(px(12.0)).text_color(p.text_primary).child("Laplacian 4-Level"))
                                .child(Switch::new("sw-lap").checked(use_lap).on_click(cx.listener(
                                    |this, v: &bool, _, cx| {
                                        this.patch_config(ConfigPatch { use_laplacian: Some(*v), ..Default::default() }, cx);
                                    },
                                ))),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(div().text_size(px(12.0)).text_color(p.text_primary).child("BiSeNet Semantic Mask"))
                                .child(Switch::new("sw-sem").checked(use_sem).on_click(cx.listener(
                                    |this, v: &bool, _, cx| {
                                        this.patch_config(ConfigPatch { use_semantic_mask: Some(*v), ..Default::default() }, cx);
                                    },
                                ))),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(div().text_size(px(12.0)).text_color(p.text_primary).child("One-Euro Stabilize"))
                                .child(Switch::new("sw-oe").checked(use_oe).on_click(cx.listener(
                                    |this, v: &bool, _, cx| {
                                        this.patch_config(ConfigPatch { use_one_euro: Some(*v), ..Default::default() }, cx);
                                    },
                                ))),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(div().text_size(px(12.0)).text_color(p.text_primary).child("Protect Inner Mouth"))
                                .child(Switch::new("sw-mouth").checked(prot_mouth).on_click(cx.listener(
                                    |this, v: &bool, _, cx| {
                                        this.patch_config(ConfigPatch { protect_mouth: Some(*v), ..Default::default() }, cx);
                                    },
                                ))),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(div().text_size(px(12.0)).text_color(p.text_primary).child("Protect Eyeglasses"))
                                .child(Switch::new("sw-glass").checked(prot_glasses).on_click(cx.listener(
                                    |this, v: &bool, _, cx| {
                                        this.patch_config(ConfigPatch { protect_glasses: Some(*v), ..Default::default() }, cx);
                                    },
                                ))),
                        )
                    }),
            )
            // 5. STAGE TELEMETRY (collapsible)
            .child(
                div()
                    .px(px(14.0))
                    .py(px(12.0))
                    .flex()
                    .flex_col()
                    .gap(px(10.0))
                    .child(
                        div()
                            .id("sec-telemetry")
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .justify_between()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.sec_telemetry_open = !this.sec_telemetry_open;
                                cx.notify();
                            }))
                            .child(
                                div()
                                    .text_size(px(12.0))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(p.text_primary)
                                    .child("Stage Telemetry"),
                            )
                            .child(lucide_icon(
                                if self.sec_telemetry_open {
                                    LucideIcon::ChevronDown
                                } else {
                                    LucideIcon::ChevronRight
                                },
                                13.0,
                                p.text_muted,
                            )),
                    )
                    .when(self.sec_telemetry_open, |el| {
                        let pose = *self.state.live_pose.lock().unwrap();
                        if let Some(t) = self.status.last_timings {
                            el.child(
                                div()
                                    .p(px(10.0))
                                    .rounded(px(8.0))
                                    .bg(p.bg_elevated)
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .text_color(p.text_secondary)
                                            .child("Total Frame"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(13.0))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(p.text_primary)
                                            .child(format!(
                                                "{:.1} ms · {:.1} FPS",
                                                t.total_ms,
                                                if self.status.fps > 0.1 {
                                                    self.status.fps
                                                } else {
                                                    1000.0 / t.total_ms.max(1.0)
                                                }
                                            )),
                                    ),
                            )
                            .child(stage_bar("SCRFD Detect", t.det_ms, t.total_ms, p.accent, p))
                            .child(stage_bar("Metal Dual Warp", t.warp_ms, t.total_ms, p.success, p))
                            .child(stage_bar("GPU Swap || ANE", t.infer_ms, t.total_ms, p.warning, p))
                            .child(stage_bar("Mask + Lab Stats", t.mask_lab_ms, t.total_ms, rgb(0xA855F7).into(), p))
                            .child(stage_bar("Metal Blend + ROI", t.metal_blend_ms, t.total_ms, rgb(0x06B6D4).into(), p))
                            .when(pose.face_detected, |inner| {
                                inner.child(
                                    div()
                                        .pt(px(4.0))
                                        .text_size(px(11.0))
                                        .text_color(p.text_muted)
                                        .child(format!(
                                            "Head Pose: Yaw {:+.0}° · Pitch {:+.0}° · Scale {:.0}%",
                                            pose.yaw_deg,
                                            pose.pitch_deg,
                                            pose.face_scale * 100.0
                                        )),
                                )
                            })
                        } else {
                            el.child(
                                div()
                                    .text_size(px(11.5))
                                    .text_color(p.text_muted)
                                    .child("Start Live or swap a photo to measure per-stage Apple Silicon timings."),
                            )
                        }
                    }),
            )
    }
}
