use crate::gui::helpers::{StudioPalette, lucide_icon};
use crate::gui::modes::{
    DeploymentMode, ENGINE_PIPELINE_STAGES, PROVENANCE_SOURCES, REJECTED_PATHS, RESEARCH_ACTS,
    RUST_OPTIMIZATIONS, kyc_gate_principle, kyc_step_principle,
};
use crate::gui::{StudioApp, StudioTab};
use gpui_kit::assets::IconName as LucideIcon;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LearnChapter {
    Story,
    Modes,
    EngineRust,
    KycDefense,
}

impl LearnChapter {
    pub const ALL: [LearnChapter; 4] = [
        LearnChapter::Story,
        LearnChapter::Modes,
        LearnChapter::EngineRust,
        LearnChapter::KycDefense,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Story => "1. Origin & Story",
            Self::Modes => "2. Modes & 1-Shot",
            Self::EngineRust => "3. Engine & Rust",
            Self::KycDefense => "4. Anti-Deepfake",
        }
    }

    pub fn icon(self) -> LucideIcon {
        match self {
            Self::Story => LucideIcon::FlaskConical,
            Self::Modes => LucideIcon::Layers,
            Self::EngineRust => LucideIcon::Cpu,
            Self::KycDefense => LucideIcon::ShieldCheck,
        }
    }

    /// Only chapters containing live physics/dataflow diagrams run the calm 20 Hz animation clock.
    /// Static editorial & chart chapters stay at true 0.0% idle CPU.
    pub fn has_live_diagram(self) -> bool {
        matches!(self, Self::EngineRust | Self::KycDefense)
    }
}

pub struct LearnStageState {
    pub chapter: LearnChapter,
    pub selected_act: usize,
    pub selected_mode: DeploymentMode,
    pub selected_stage: usize,
    pub selected_kyc_step: usize,
    pub anim_sec: f32,
    pub motion_paused: bool,
    pub sources_expanded: bool,
}

impl Default for LearnStageState {
    fn default() -> Self {
        Self {
            chapter: LearnChapter::Story,
            selected_act: 0,
            selected_mode: DeploymentMode::OneShotPhoto,
            selected_stage: 0,
            selected_kyc_step: 0,
            anim_sec: 0.0,
            motion_paused: false,
            sources_expanded: false,
        }
    }
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn paint_circle_stroke(
    window: &mut Window,
    center: Point<Pixels>,
    radius: Pixels,
    stroke: Pixels,
    color: Hsla,
    segs: usize,
) {
    let mut pb = PathBuilder::stroke(stroke);
    for i in 0..=segs {
        let a = (i as f32 / segs as f32) * std::f32::consts::TAU;
        let pt = point(center.x + radius * a.cos(), center.y + radius * a.sin());
        if i == 0 {
            pb.move_to(pt);
        } else {
            pb.line_to(pt);
        }
    }
    if let Ok(path) = pb.build() {
        window.paint_path(path, color);
    }
}

fn paint_circle_fill(window: &mut Window, center: Point<Pixels>, radius: Pixels, color: Hsla) {
    window.paint_quad(PaintQuad {
        bounds: Bounds {
            origin: point(center.x - radius, center.y - radius),
            size: size(radius * 2.0, radius * 2.0),
        },
        corner_radii: Corners::all(radius),
        background: color.into(),
        border_widths: Edges::default(),
        border_color: transparent_black(),
        border_style: BorderStyle::Solid,
    });
}

fn paint_rounded_rect(
    window: &mut Window,
    x: Pixels,
    y: Pixels,
    w: Pixels,
    h: Pixels,
    r: Pixels,
    bg: Hsla,
    border: Hsla,
) {
    window.paint_quad(PaintQuad {
        bounds: Bounds {
            origin: point(x, y),
            size: size(w, h),
        },
        corner_radii: Corners::all(r),
        background: bg.into(),
        border_widths: Edges::all(px(1.0)),
        border_color: border,
        border_style: BorderStyle::Solid,
    });
}

fn swatch_label(color: Hsla, label: &'static str, p: StudioPalette) -> Div {
    div()
        .flex()
        .items_center()
        .gap(px(5.0))
        .child(div().size(px(7.0)).rounded_full().bg(color))
        .child(div().text_size(px(10.0)).text_color(p.text_muted).child(label))
}

/// Editorial 2-line opening header + quiet inline source citation placed at the top of each chapter.
fn chapter_intro(
    headline: &'static str,
    thesis: &'static str,
    citation: &'static str,
    p: StudioPalette,
) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(px(5.0))
        .child(
            div()
                .text_size(px(17.5))
                .font_weight(FontWeight::BOLD)
                .text_color(p.text_primary)
                .child(headline),
        )
        .child(
            div()
                .max_w(px(900.0))
                .text_size(px(12.5))
                .text_color(p.text_secondary)
                .child(thesis),
        )
        .child(
            div()
                .w_full()
                .flex()
                .items_start()
                .gap(px(6.0))
                .pt(px(2.0))
                .child(div().flex_shrink_0().pt(px(1.5)).child(lucide_icon(LucideIcon::FileText, 11.5, p.text_muted)))
                .child(
                    div()
                        .flex_shrink_0()
                        .text_size(px(10.0))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(p.text_muted)
                        .child("SOURCES:"),
                )
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .text_size(px(10.0))
                        .text_color(p.text_muted)
                        .child(citation),
                ),
        )
}

impl StudioApp {
    pub fn open_learn_chapter(&mut self, chapter: LearnChapter, cx: &mut Context<Self>) {
        self.learn.chapter = chapter;
        self.switch_tab(StudioTab::Learn, cx);
    }

    pub fn render_learn_stage(&self, p: StudioPalette, cx: &mut Context<Self>) -> impl IntoElement {
        let active_chapter = self.learn.chapter;
        let paused = self.learn.motion_paused;
        let sources_open = self.learn.sources_expanded;
        let has_motion = active_chapter.has_live_diagram();

        div()
            .flex_1()
            .h_full()
            .min_w_0()
            .flex()
            .flex_col()
            .bg(p.bg_canvas)
            // Compact Top Editorial Header (fits cleanly at any width)
            .child(
                div()
                    .min_h(px(46.0))
                    .w_full()
                    .px(px(16.0))
                    .py(px(5.0))
                    .bg(p.bg_panel)
                    .border_b_1()
                    .border_color(p.border)
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .justify_between()
                    .gap(px(8.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(7.0))
                            .flex_shrink_0()
                            .child(lucide_icon(LucideIcon::BookOpen, 14.5, p.accent))
                            .child(
                                div()
                                    .text_size(px(12.5))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(p.text_primary)
                                    .child("Field Notes"),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .gap(px(4.0))
                            .children(LearnChapter::ALL.into_iter().map(|ch| {
                                let is_cur = ch == active_chapter;
                                let fg = if is_cur { p.accent } else { p.text_secondary };
                                div()
                                    .id(SharedString::from(format!("learn-ch-{:?}", ch)))
                                    .px(px(9.0))
                                    .py(px(4.5))
                                    .rounded(px(6.5))
                                    .cursor_pointer()
                                    .bg(if is_cur { p.accent_soft } else { transparent_black() })
                                    .hover(move |s| {
                                        s.bg(if is_cur { p.accent_soft } else { p.bg_hover })
                                    })
                                    .flex()
                                    .items_center()
                                    .gap(px(5.0))
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.learn.chapter = ch;
                                        this.sync_learn_anim_flag();
                                        cx.notify();
                                    }))
                                    .child(lucide_icon(ch.icon(), 12.0, fg))
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .font_weight(if is_cur {
                                                FontWeight::SEMIBOLD
                                            } else {
                                                FontWeight::MEDIUM
                                            })
                                            .text_color(fg)
                                            .child(ch.label()),
                                    )
                            })),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .flex_shrink_0()
                            .when(has_motion, |el| {
                                el.child(
                                    div()
                                        .id("learn-motion-toggle")
                                        .px(px(8.0))
                                        .py(px(4.0))
                                        .rounded(px(6.0))
                                        .cursor_pointer()
                                        .bg(p.bg_elevated)
                                        .hover(move |s| s.bg(p.bg_hover))
                                        .flex()
                                        .items_center()
                                        .gap(px(4.5))
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.toggle_learn_motion(cx);
                                        }))
                                        .child(lucide_icon(
                                            if paused { LucideIcon::Play } else { LucideIcon::Pause },
                                            11.0,
                                            p.text_secondary,
                                        ))
                                        .child(
                                            div()
                                                .text_size(px(10.5))
                                                .text_color(p.text_secondary)
                                                .child(if paused { "Play" } else { "Pause" }),
                                        ),
                                )
                            })
                            .when(!has_motion, |el| {
                                el.child(
                                    div()
                                        .px(px(7.5))
                                        .py(px(3.5))
                                        .rounded(px(5.5))
                                        .bg(p.bg_elevated)
                                        .text_size(px(10.0))
                                        .text_color(p.text_muted)
                                        .child("0.0% idle"),
                                )
                            }),
                    ),
            )
            // Scrollable Editorial Body
            .child(
                div()
                    .id("learn-academy-scroll")
                    .flex_1()
                    .w_full()
                    .min_h_0()
                    .overflow_y_scroll()
                    .px(px(22.0))
                    .py(px(16.0))
                    .flex()
                    .flex_col()
                    .gap(px(16.0))
                    // UPFRONT COMPACT PROVENANCE LEDGER (1-line by default -> chapter hook lands above the fold!)
                    .child(
                        div()
                            .w_full()
                            .max_w(px(1060.0))
                            .mx_auto()
                            .rounded(px(9.0))
                            .bg(p.bg_panel)
                            .border_1()
                            .border_color(p.border)
                            .flex()
                            .flex_col()
                            .child(
                                div()
                                    .id("learn-sources-toggle")
                                    .px(px(13.0))
                                    .py(px(8.0))
                                    .cursor_pointer()
                                    .hover(move |s| s.bg(p.bg_hover))
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(10.0))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.learn.sources_expanded = !this.learn.sources_expanded;
                                        cx.notify();
                                    }))
                                    .child(
                                        div()
                                            .flex_1()
                                            .min_w_0()
                                            .flex()
                                            .flex_wrap()
                                            .items_center()
                                            .gap(px(7.0))
                                            .child(div().flex_shrink_0().child(lucide_icon(LucideIcon::Bookmark, 12.5, p.accent)))
                                            .child(
                                                div()
                                                    .flex_shrink_0()
                                                    .text_size(px(11.0))
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(p.text_primary)
                                                    .child("Primary Sources & Evidence Ledger"),
                                            )
                                            .child(
                                                div()
                                                    .flex_1()
                                                    .min_w(px(220.0))
                                                    .text_size(px(10.5))
                                                    .text_color(p.text_muted)
                                                    .child("5 verified corpora: .okf/decisions/001–004 · 15-agent EN+ZH research (100+ papers) · 28-run M3 Max matrix · 22/22 Anti-Deepfake E2E"),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .flex_shrink_0()
                                            .text_size(px(10.5))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(p.accent)
                                            .child(if sources_open { "Hide" } else { "Inspect 5 sources" }),
                                    ),
                            )
                            .when(sources_open, |el| {
                                el.child(
                                    div()
                                        .px(px(13.0))
                                        .pb(px(11.0))
                                        .pt(px(6.0))
                                        .border_t_1()
                                        .border_color(p.border_subtle)
                                        .flex()
                                        .flex_wrap()
                                        .gap(px(8.0))
                                        .children(PROVENANCE_SOURCES.iter().map(|src| {
                                            div()
                                                .flex_1()
                                                .min_w(px(195.0))
                                                .p(px(9.0))
                                                .rounded(px(7.0))
                                                .bg(p.bg_canvas)
                                                .flex()
                                                .flex_col()
                                                .gap(px(2.5))
                                                .child(
                                                    div()
                                                        .text_size(px(9.5))
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .text_color(p.accent)
                                                        .child(src.tag),
                                                )
                                                .child(
                                                    div()
                                                        .text_size(px(10.5))
                                                        .font_weight(FontWeight::MEDIUM)
                                                        .text_color(p.text_primary)
                                                        .child(src.citation),
                                                )
                                                .child(
                                                    div()
                                                        .text_size(px(9.5))
                                                        .text_color(p.text_muted)
                                                        .child(src.scope),
                                                )
                                        })),
                                )
                            }),
                    )
                    // Active Chapter Content
                    .child(match active_chapter {
                        LearnChapter::Story => self.render_learn_story(p, cx).into_any_element(),
                        LearnChapter::Modes => self.render_learn_modes(p, cx).into_any_element(),
                        LearnChapter::EngineRust => self.render_learn_engine_rust(p, cx).into_any_element(),
                        LearnChapter::KycDefense => self.render_learn_kyc(p, cx).into_any_element(),
                    }),
            )
    }

    // =========================================================================
    // CHAPTER 1 — ORIGIN & RESEARCH CHRONICLE (0.0% idle CPU)
    // =========================================================================
    fn render_learn_story(&self, p: StudioPalette, cx: &mut Context<Self>) -> Div {
        let sel = self.learn.selected_act.min(RESEARCH_ACTS.len() - 1);
        let act = RESEARCH_ACTS[sel];

        div()
            .w_full()
            .max_w(px(1060.0))
            .mx_auto()
            .flex()
            .flex_col()
            .gap(px(16.0))
            .child(chapter_intro(
                "Built by Deletion: Five Engineering Walls That Shaped Silicon-Face",
                "Nobody sets out to hand-write a 17 MB Metal desktop studio or run 15 EN+ZH research agents on skin pores from day one. Every major piece of this app exists because an easier shortcut failed on Apple Silicon—and a profiler, literature sweep, or held-out detector proved why.",
                ".okf/decisions/001–004 · research/261205-non-plastic-relighting-finetune/report.md (100+ sources) · verify_suite/verifier.py · research/261206-one-shot-modes-benchmark.md",
                p,
            ))
            // Precision Static Research Evolution Arc (aligned directly over the 5 Act buttons!)
            .child(
                div()
                    .p(px(15.0))
                    .rounded(px(11.0))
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
                                    .text_size(px(11.0))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(p.text_secondary)
                                    .child("FIVE PIVOTS FROM RESEARCH TO PRODUCTION — CLICK ANY ACT"),
                            )
                            .child(
                                div()
                                    .text_size(px(10.0))
                                    .text_color(p.text_muted)
                                    .child("Dec 5 → Dec 6 · Apple M3 Max + Ephemeral Modal H100"),
                            ),
                    )
                    .child(
                        div()
                            .relative()
                            .w_full()
                            .h(px(46.0))
                            .rounded(px(7.0))
                            .bg(p.bg_canvas)
                            .child(
                                canvas(
                                    |bounds, _, _| bounds,
                                    move |bounds, _, window, _| {
                                        let n = RESEARCH_ACTS.len();
                                        let w = bounds.size.width;
                                        let mid_y = bounds.origin.y + bounds.size.height * 0.5;
                                        let x_of = |i: usize| {
                                            bounds.origin.x + w * ((i as f32 + 0.5) / n as f32)
                                        };

                                        let mut rail = PathBuilder::stroke(px(2.0));
                                        rail.move_to(point(x_of(0), mid_y));
                                        rail.line_to(point(x_of(n - 1), mid_y));
                                        if let Ok(path) = rail.build() {
                                            window.paint_path(path, p.border);
                                        }

                                        if sel > 0 {
                                            let mut prog = PathBuilder::stroke(px(2.5));
                                            prog.move_to(point(x_of(0), mid_y));
                                            prog.line_to(point(x_of(sel), mid_y));
                                            if let Ok(path) = prog.build() {
                                                window.paint_path(path, p.accent);
                                            }
                                        }

                                        for i in 0..n {
                                            let pt = point(x_of(i), mid_y);
                                            if i == sel {
                                                paint_circle_stroke(window, pt, px(12.5), px(1.5), p.accent_soft, 28);
                                                paint_circle_fill(window, pt, px(7.5), p.accent);
                                                paint_circle_fill(window, pt, px(2.8), p.bg_canvas);
                                            } else if i < sel {
                                                paint_circle_fill(window, pt, px(5.5), p.success);
                                            } else {
                                                paint_circle_fill(window, pt, px(5.5), p.bg_elevated);
                                                paint_circle_stroke(window, pt, px(5.5), px(1.5), p.border, 24);
                                            }
                                        }
                                    },
                                )
                                .size_full(),
                            ),
                    )
                    // 5 Clickable Act Pills aligned symmetrically under each node
                    .child(
                        div()
                            .w_full()
                            .flex()
                            .flex_row()
                            .gap(px(8.0))
                            .children(RESEARCH_ACTS.iter().map(|a| {
                                let idx = a.index;
                                let is_cur = idx == sel;
                                div()
                                    .id(SharedString::from(format!("story-act-{idx}")))
                                    .flex_1()
                                    .min_w_0()
                                    .overflow_hidden()
                                    .px(px(9.5))
                                    .py(px(7.5))
                                    .rounded(px(7.5))
                                    .cursor_pointer()
                                    .bg(if is_cur { p.accent_soft } else { p.bg_elevated })
                                    .border_1()
                                    .border_color(if is_cur { p.accent } else { transparent_black() })
                                    .hover(move |s| s.bg(if is_cur { p.accent_soft } else { p.bg_hover }))
                                    .flex()
                                    .flex_col()
                                    .gap(px(2.0))
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.learn.selected_act = idx;
                                        cx.notify();
                                    }))
                                    .child(
                                        div()
                                            .flex()
                                            .flex_wrap()
                                            .items_center()
                                            .justify_between()
                                            .gap(px(4.0))
                                            .child(
                                                div()
                                                    .text_size(px(9.0))
                                                    .font_weight(FontWeight::BOLD)
                                                    .text_color(if is_cur { p.accent } else { p.text_muted })
                                                    .child(a.code),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(9.0))
                                                    .font_weight(FontWeight::MEDIUM)
                                                    .text_color(if is_cur { p.accent } else { p.success })
                                                    .child(a.delta_badge),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(11.0))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(p.text_primary)
                                            .child(a.short_title),
                                    )
                            })),
                    ),
            )
            // Editorial Field Note (Lead Question -> Side-by-Side Broke vs Pivot -> Emerald Outcome Strip)
            .child(
                div()
                    .p(px(18.0))
                    .rounded(px(11.0))
                    .bg(p.bg_panel)
                    .border_1()
                    .border_color(p.border)
                    .flex()
                    .flex_col()
                    .gap(px(12.0))
                    .child(
                        div()
                            .w_full()
                            .flex()
                            .flex_wrap()
                            .items_start()
                            .justify_between()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w(px(280.0))
                                    .text_size(px(14.5))
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(p.text_primary)
                                    .child(format!("{} · {}", act.code, act.title)),
                            )
                            .child(
                                div()
                                    .max_w_full()
                                    .min_w_0()
                                    .px(px(8.0))
                                    .py(px(3.0))
                                    .rounded(px(5.0))
                                    .bg(p.bg_elevated)
                                    .text_size(px(10.0))
                                    .text_color(p.text_muted)
                                    .child(act.source_ref),
                            ),
                    )
                    // Lead Question Callout
                    .child(
                        div()
                            .pl(px(12.0))
                            .py(px(4.0))
                            .border_l_2()
                            .border_color(p.accent)
                            .text_size(px(12.5))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(p.text_primary)
                            .child(act.starting_question),
                    )
                    // Side-by-side: What Actually Broke vs Engineering Pivot
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .gap(px(14.0))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w(px(320.0))
                                    .overflow_hidden()
                                    .p(px(12.0))
                                    .rounded(px(8.0))
                                    .bg(p.bg_canvas)
                                    .flex()
                                    .flex_col()
                                    .gap(px(4.5))
                                    .child(
                                        div()
                                            .text_size(px(10.0))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(p.warning)
                                            .child("WHAT WE DISCOVERED / WHAT BROKE"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .text_color(p.text_secondary)
                                            .child(act.what_broke),
                                    ),
                            )
                            .child(
                                div()
                                    .flex_1()
                                    .min_w(px(320.0))
                                    .overflow_hidden()
                                    .p(px(12.0))
                                    .rounded(px(8.0))
                                    .bg(p.bg_canvas)
                                    .flex()
                                    .flex_col()
                                    .gap(px(4.5))
                                    .child(
                                        div()
                                            .text_size(px(10.0))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(p.accent)
                                            .child("THE PIVOT & TECHNOLOGY CHOICE"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .text_color(p.text_secondary)
                                            .child(act.engineering_pivot),
                                    ),
                            ),
                    )
                    // Verified Outcome Banner
                    .child(
                        div()
                            .w_full()
                            .px(px(12.0))
                            .py(px(9.0))
                            .rounded(px(8.0))
                            .bg(p.success_soft)
                            .flex()
                            .items_start()
                            .gap(px(8.0))
                            .child(div().flex_shrink_0().pt(px(1.0)).child(lucide_icon(LucideIcon::CircleCheck, 14.0, p.success)))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .text_size(px(11.5))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(p.text_primary)
                                    .child(format!("Verified outcome: {}", act.verified_outcome)),
                            ),
                    ),
            )
            // Compact Comparative Ledger: Technologies Surveyed, Measured & Explicitly Cut
            .child(
                div()
                    .w_full()
                    .overflow_hidden()
                    .p(px(15.0))
                    .rounded(px(11.0))
                    .bg(p.bg_panel)
                    .border_1()
                    .border_color(p.border)
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .child(
                        div()
                            .w_full()
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .justify_between()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(7.0))
                                    .child(lucide_icon(LucideIcon::GitBranch, 13.5, p.warning))
                                    .child(
                                        div()
                                            .text_size(px(12.5))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(p.text_primary)
                                            .child("Survey & Cut Ledger: Five Alternatives We Evaluated and Rejected"),
                                    ),
                            )
                            .child(
                                div()
                                    .text_size(px(10.0))
                                    .text_color(p.text_muted)
                                    .child("Why our stack looks the way it does today"),
                            ),
                    )
                    .child(
                        div()
                            .w_full()
                            .overflow_hidden()
                            .px(px(10.0))
                            .py(px(5.0))
                            .rounded(px(6.0))
                            .bg(p.bg_elevated)
                            .flex()
                            .items_center()
                            .gap(px(12.0))
                            .text_size(px(10.0))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(p.text_muted)
                            .child(div().w(px(195.0)).flex_shrink_0().min_w_0().child("Evaluated Alternative"))
                            .child(div().flex_1().min_w_0().child("Measured Failure / Limit"))
                            .child(div().flex_1().min_w_0().child("What We Shipped Instead"))
                            .child(div().w(px(145.0)).flex_shrink_0().min_w_0().child("Source")),
                    )
                    .children(REJECTED_PATHS.iter().map(|r| {
                        div()
                            .w_full()
                            .overflow_hidden()
                            .px(px(10.0))
                            .py(px(6.5))
                            .border_b_1()
                            .border_color(p.border_subtle)
                            .flex()
                            .items_start()
                            .gap(px(12.0))
                            .text_size(px(10.5))
                            .child(div().w(px(195.0)).flex_shrink_0().min_w_0().font_weight(FontWeight::SEMIBOLD).text_color(p.text_primary).child(r.approach))
                            .child(div().flex_1().min_w_0().text_color(p.warning).child(r.measured_evidence))
                            .child(div().flex_1().min_w_0().text_color(p.text_secondary).child(r.chosen_instead))
                            .child(div().w(px(145.0)).flex_shrink_0().min_w_0().text_color(p.text_muted).child(r.source_ref))
                    })),
            )
    }

    // =========================================================================
    // CHAPTER 2 — DEPLOYMENT MODES & 1-SHOT BENCHMARK (0.0% idle CPU)
    // =========================================================================
    fn render_learn_modes(&self, p: StudioPalette, cx: &mut Context<Self>) -> Div {
        let sel_mode = self.learn.selected_mode;
        let spec = sel_mode.spec();
        let active_mode = self.active_mode;

        let bench_rows = [
            ("1-Shot Raw Base (Natural)", "Sample A · 1 photo", "21.7 ms (46 FPS)", "87.5", "91.4", "0.749", "86.8%", "3/4 PASS", true),
            ("1-Shot Studio Photo (GFPGAN)", "Sample A · 1 photo", "112.6 ms (8.9 FPS)", "86.8", "89.0", "0.744", "81.6%", "4/4 PASS", true),
            ("1-Shot Fine-Tuned (FT + GFPGAN)", "Sample A · 1 + FT", "112.6 ms (8.9 FPS)", "88.4", "93.0", "0.749", "81.5%", "4/4 PASS", true),
            ("5-View PoseBank + FT (Natural)", "Sample A · 5 + FT", "21.7 ms (46 FPS)", "88.2", "94.3", "0.746", "86.4%", "3/4 PASS", true),
            ("5-View PoseBank + FT (High)", "Sample A · 5 + FT", "112.6 ms (8.9 FPS)", "88.0", "93.3", "0.744", "79.8%", "4/4 PASS", true),
            ("Unseen Subject 1-Shot (Natural)", "Sample B · 1 unseen", "21.7 ms (46 FPS)", "88.1", "84.5", "0.817", "69.3%", "1/4 (Age/Skin Δ)", false),
            ("Unseen Subject 1-Shot (GFPGAN)", "Sample B · 1 unseen", "112.6 ms (8.9 FPS)", "84.2", "78.2", "0.801", "60.0%", "0/4 (ViT drop)", false),
        ];

        div()
            .w_full()
            .max_w(px(1060.0))
            .mx_auto()
            .flex()
            .flex_col()
            .gap(px(16.0))
            .child(chapter_intro(
                "How Far Can One Photo Take You—And When Do You Need Five Views or Fine-Tuning?",
                "A single frontal portrait gets you live at 30 FPS in seconds, yet physical Nyquist resolution (256px vs 512px) and unseen side-profile geometry set hard ceilings. Below is the measured 28-run M3 Max ladder from zero-training 1-shot to Fine-Tuned Studio.",
                "research/261206-one-shot-modes-benchmark.md · scripts/bench_one_shot_modes.py · src/pose_bank.rs · PubMed 38948607 · MJMHS 22.s6.7",
                p,
            ))
            // Two Side-by-Side Grounded Data Figures
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap(px(12.0))
                    // Figure 1: Real Measured Latency (X) vs Frontal Score (Y) with 33.3 ms 30 FPS Budget Line
                    .child(
                        div()
                            .flex_1()
                            .min_w(px(360.0))
                            .overflow_hidden()
                            .p(px(14.0))
                            .rounded(px(11.0))
                            .bg(p.bg_panel)
                            .border_1()
                            .border_color(p.border)
                            .flex()
                            .flex_col()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .flex()
                                    .flex_wrap()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(8.0))
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(p.text_primary)
                                            .child("Figure 1 · Measured Speed vs. Frontal Score (Sample A)"),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(10.0))
                                            .child(swatch_label(p.accent, "Inspecting", p))
                                            .child(swatch_label(p.success, "Active Mode", p)),
                                    ),
                            )
                            .child(
                                div()
                                    .relative()
                                    .w_full()
                                    .h(px(184.0))
                                    .rounded(px(8.0))
                                    .bg(p.bg_canvas)
                                    .child(
                                        canvas(
                                            |bounds, _, _| bounds,
                                            move |bounds, _, window, _| {
                                                let ox = bounds.origin.x + px(36.0);
                                                let oy = bounds.origin.y + px(16.0);
                                                let w = (bounds.size.width - px(56.0)).max(px(120.0));
                                                let h = (bounds.size.height - px(44.0)).max(px(80.0));

                                                // Horizontal grid lines for Frontal Score 85, 90, 95
                                                for k in 0..=2 {
                                                    let fy = k as f32 / 2.0;
                                                    let mut gl = PathBuilder::stroke(px(1.0));
                                                    gl.move_to(point(ox, oy + h * fy));
                                                    gl.line_to(point(ox + w, oy + h * fy));
                                                    if let Ok(path) = gl.build() {
                                                        window.paint_path(path, p.border_subtle);
                                                    }
                                                }

                                                // Axes
                                                let mut ax = PathBuilder::stroke(px(1.2));
                                                ax.move_to(point(ox, oy));
                                                ax.line_to(point(ox, oy + h));
                                                ax.line_to(point(ox + w, oy + h));
                                                if let Ok(path) = ax.build() {
                                                    window.paint_path(path, p.border);
                                                }

                                                // Vertical dashed 33.3 ms (30 FPS) real-time budget boundary at fx = 0.34
                                                let budget_x = ox + w * 0.34;
                                                for s in 0..8 {
                                                    let y0 = oy + h * (s as f32 / 8.0);
                                                    let y1 = oy + h * ((s as f32 + 0.55) / 8.0).min(1.0);
                                                    let mut dash = PathBuilder::stroke(px(1.2));
                                                    dash.move_to(point(budget_x, y0));
                                                    dash.line_to(point(budget_x, y1));
                                                    if let Ok(path) = dash.build() {
                                                        window.paint_path(path, p.warning);
                                                    }
                                                }

                                                // Real measured coordinates:
                                                // X: 21.7 ms Natural -> fx=0.16..0.22; 112.6 ms GFPGAN -> fx=0.80..0.84
                                                // Y: Frontal Score in [85.0, 96.0]
                                                let map_y = |score: f32| {
                                                    let norm = ((score - 85.0) / 11.0).clamp(0.0, 1.0);
                                                    oy + h * (1.0 - norm)
                                                };
                                                let pts = [
                                                    (DeploymentMode::PoseBank3D, 0.21_f32, 94.3_f32),
                                                    (DeploymentMode::OneShotLive, 0.16_f32, 91.4_f32),
                                                    (DeploymentMode::PersonaStudio, 0.82_f32, 93.3_f32),
                                                    (DeploymentMode::OneShotPhoto, 0.78_f32, 89.0_f32),
                                                ];
                                                for (m, fx, score) in pts {
                                                    let pt = point(ox + w * fx, map_y(score));
                                                    let is_sel = m == sel_mode;
                                                    let is_act = m == active_mode;
                                                    if is_sel {
                                                        paint_circle_stroke(window, pt, px(11.0), px(1.5), p.accent_soft, 28);
                                                        paint_circle_fill(window, pt, px(6.5), p.accent);
                                                    } else if is_act {
                                                        paint_circle_fill(window, pt, px(6.0), p.success);
                                                    } else {
                                                        paint_circle_fill(window, pt, px(5.0), p.text_muted);
                                                    }
                                                }
                                            },
                                        )
                                        .size_full(),
                                    )
                                    // Y-axis score ticks (95 / 90 / 85)
                                    .child(div().absolute().top(px(12.0)).left(px(10.0)).text_size(px(9.0)).text_color(p.text_muted).child("96"))
                                    .child(div().absolute().top(px(76.0)).left(px(10.0)).text_size(px(9.0)).text_color(p.text_muted).child("90"))
                                    .child(div().absolute().top(px(142.0)).left(px(10.0)).text_size(px(9.0)).text_color(p.text_muted).child("85"))
                                    // Direct responsive labels positioned cleanly near each plotted cluster
                                    .child(div().absolute().top(px(18.0)).left(relative(0.24)).text_size(px(9.5)).font_weight(FontWeight::MEDIUM).text_color(p.text_primary).child("3D PoseBank · 94.3"))
                                    .child(div().absolute().top(px(64.0)).left(relative(0.20)).text_size(px(9.5)).text_color(p.text_secondary).child("1-Shot Live · 91.4"))
                                    .child(div().absolute().top(px(28.0)).left(relative(0.56)).text_size(px(9.5)).font_weight(FontWeight::MEDIUM).text_color(p.text_primary).child("Studio FT · 93.3 (4/4)"))
                                    .child(div().absolute().top(px(92.0)).left(relative(0.54)).text_size(px(9.5)).text_color(p.text_secondary).child("1-Shot Photo · 89.0 (4/4)"))
                                    // X-axis latency labels + 33.3ms cutoff note
                                    .child(
                                        div()
                                            .absolute()
                                            .bottom(px(6.0))
                                            .left(px(36.0))
                                            .right(px(16.0))
                                            .flex()
                                            .justify_between()
                                            .text_size(px(9.5))
                                            .child(div().text_color(p.success).child("21.7 ms (46 FPS Natural)"))
                                            .child(div().text_color(p.warning).child("33.3 ms (30 FPS)"))
                                            .child(div().text_color(p.accent).child("112.6 ms (GFPGAN 512)")),
                                    ),
                            ),
                    )
                    // Figure 2: The Sharpness Paradox (Nyquist Pore Visibility vs ViT Authenticity Drop)
                    .child(
                        div()
                            .flex_1()
                            .min_w(px(360.0))
                            .overflow_hidden()
                            .p(px(14.0))
                            .rounded(px(11.0))
                            .bg(p.bg_panel)
                            .border_1()
                            .border_color(p.border)
                            .flex()
                            .flex_col()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .flex()
                                    .flex_wrap()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(8.0))
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(p.text_primary)
                                            .child("Figure 2 · The Sharpness Paradox: Nyquist Gain vs. ViT Cost"),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(10.0))
                                            .child(swatch_label(p.success, "Natural 256px", p))
                                            .child(swatch_label(p.accent, "GFPGAN 512px", p)),
                                    ),
                            )
                            .child(
                                div()
                                    .w_full()
                                    .min_h(px(184.0))
                                    .p(px(11.0))
                                    .rounded(px(8.0))
                                    .bg(p.bg_canvas)
                                    .flex()
                                    .flex_col()
                                    .gap(px(9.0))
                                    // Half A: Nyquist Physical Pore Resolution Gain
                                    .child(
                                        div()
                                            .p(px(8.0))
                                            .rounded(px(6.5))
                                            .bg(p.bg_panel)
                                            .flex()
                                            .flex_col()
                                            .gap(px(4.0))
                                            .child(
                                                div()
                                                    .flex()
                                                    .flex_wrap()
                                                    .justify_between()
                                                    .gap(px(6.0))
                                                    .text_size(px(10.0))
                                                    .child(div().font_weight(FontWeight::SEMIBOLD).text_color(p.text_primary).child("A. Optical Nyquist Limit (250–500 µm pores / 133–143 mm face)"))
                                                    .child(div().flex_shrink_0().text_color(p.accent).child("Yaw 45°: 3/4 → 4/4 PASS")),
                                            )
                                            .child(
                                                div()
                                                    .flex()
                                                    .flex_col()
                                                    .gap(px(4.0))
                                                    .child(
                                                        div()
                                                            .flex()
                                                            .flex_wrap()
                                                            .justify_between()
                                                            .gap(px(6.0))
                                                            .text_size(px(9.5))
                                                            .child(div().text_color(p.text_muted).child("256px: 0.33–0.91 px (sub-Nyquist)"))
                                                            .child(div().text_color(p.accent).child("512px: 0.66–1.85 px (visible)")),
                                                    )
                                                    .child(
                                                        div()
                                                            .w_full()
                                                            .h(px(5.0))
                                                            .rounded_full()
                                                            .bg(p.bg_elevated)
                                                            .overflow_hidden()
                                                            .child(div().w(relative(0.46)).h_full().rounded_full().bg(p.warning)),
                                                    ),
                                            ),
                                    )
                                    // Half B: Measured ViT Spectrum Drop
                                    .child(
                                        div()
                                            .flex()
                                            .flex_col()
                                            .gap(px(5.0))
                                            .child(
                                                div()
                                                    .flex()
                                                    .justify_between()
                                                    .text_size(px(10.0))
                                                    .child(div().text_color(p.text_secondary).child("B. Sample A (1-Shot / 5-View) ViT Real %"))
                                                    .child(div().text_color(p.text_primary).child("86.8% → 81.6% (-5.2%)  ·  86.4% → 79.8% (-6.6%)")),
                                            )
                                            .child(div().w_full().h(px(5.0)).rounded_full().bg(p.bg_elevated).child(div().w(relative(0.868)).h_full().rounded_full().bg(p.success)))
                                            .child(div().w_full().h(px(5.0)).rounded_full().bg(p.bg_elevated).child(div().w(relative(0.816)).h_full().rounded_full().bg(p.accent))),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .flex_col()
                                            .gap(px(5.0))
                                            .child(
                                                div()
                                                    .flex()
                                                    .justify_between()
                                                    .text_size(px(10.0))
                                                    .child(div().text_color(p.text_secondary).child("Unseen Sample B ViT Real % (mean / frontal)"))
                                                    .child(div().text_color(p.warning).child("69.3% → 60.0% (-9.3% mean; -20.2% frontal)")),
                                            )
                                            .child(div().w_full().h(px(5.0)).rounded_full().bg(p.bg_elevated).child(div().w(relative(0.693)).h_full().rounded_full().bg(p.success)))
                                            .child(div().w_full().h(px(5.0)).rounded_full().bg(p.bg_elevated).child(div().w(relative(0.600)).h_full().rounded_full().bg(p.accent))),
                                    ),
                            ),
                    ),
            )
            // Single-Focus Interactive Mode Explorer
            .child(
                div()
                    .p(px(15.0))
                    .rounded(px(11.0))
                    .bg(p.bg_panel)
                    .border_1()
                    .border_color(p.border)
                    .flex()
                    .flex_col()
                    .gap(px(11.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .flex()
                                    .flex_wrap()
                                    .gap(px(6.0))
                                    .children(DeploymentMode::ALL.into_iter().map(|m| {
                                        let ms = m.spec();
                                        let is_cur = m == sel_mode;
                                        div()
                                            .id(SharedString::from(format!("learn-mode-tab-{:?}", m)))
                                            .px(px(10.0))
                                            .py(px(5.5))
                                            .rounded(px(7.0))
                                            .cursor_pointer()
                                            .bg(if is_cur { p.accent_soft } else { p.bg_elevated })
                                            .border_1()
                                            .border_color(if is_cur { p.accent } else { transparent_black() })
                                            .hover(move |s| s.bg(if is_cur { p.accent_soft } else { p.bg_hover }))
                                            .flex()
                                            .items_center()
                                            .gap(px(5.0))
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                this.learn.selected_mode = m;
                                                cx.notify();
                                            }))
                                            .child(lucide_icon(m.icon(), 12.0, if is_cur { p.accent } else { p.text_secondary }))
                                            .child(
                                                div()
                                                    .text_size(px(11.5))
                                                    .font_weight(if is_cur { FontWeight::SEMIBOLD } else { FontWeight::MEDIUM })
                                                    .text_color(if is_cur { p.accent } else { p.text_primary })
                                                    .child(ms.short_label),
                                            )
                                    })),
                            )
                            .child(
                                div()
                                    .id("learn-launch-selected-mode")
                                    .px(px(11.0))
                                    .py(px(5.5))
                                    .rounded(px(7.0))
                                    .cursor_pointer()
                                    .bg(p.primary_btn_bg)
                                    .flex()
                                    .items_center()
                                    .gap(px(5.0))
                                    .on_click(cx.listener(move |this, _, window, cx| {
                                        this.apply_deployment_mode(sel_mode, window, cx);
                                    }))
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(p.primary_btn_fg)
                                            .child(format!("Launch {}", spec.short_label)),
                                    )
                                    .child(lucide_icon(LucideIcon::ArrowRight, 12.0, p.primary_btn_fg)),
                            ),
                    )
                    .child(
                        div()
                            .p(px(14.0))
                            .rounded(px(9.0))
                            .bg(p.bg_canvas)
                            .flex()
                            .flex_col()
                            .gap(px(9.0))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(div().text_size(px(14.0)).font_weight(FontWeight::BOLD).text_color(p.text_primary).child(spec.title))
                                    .child(
                                        div()
                                            .px(px(7.5))
                                            .py(px(2.0))
                                            .rounded(px(5.0))
                                            .bg(p.accent_soft)
                                            .text_size(px(10.0))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(p.accent)
                                            .child(spec.badge),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_wrap()
                                    .items_center()
                                    .gap(px(4.5))
                                    .children(spec.pipeline_stages.iter().enumerate().map(|(i, st)| {
                                        div()
                                            .flex()
                                            .items_center()
                                            .gap(px(4.5))
                                            .when(i > 0, |d| d.child(div().text_size(px(10.0)).text_color(p.text_muted).child("→")))
                                            .child(
                                                div()
                                                    .px(px(6.5))
                                                    .py(px(2.0))
                                                    .rounded(px(4.5))
                                                    .bg(p.bg_panel)
                                                    .border_1()
                                                    .border_color(p.border_subtle)
                                                    .text_size(px(10.0))
                                                    .text_color(p.text_secondary)
                                                    .child(*st),
                                            )
                                    })),
                            )
                            .child(div().text_size(px(12.0)).text_color(p.text_secondary).child(spec.core_principle))
                            .child(
                                div()
                                    .flex()
                                    .flex_wrap()
                                    .gap(px(12.0))
                                    .pt(px(6.0))
                                    .border_t_1()
                                    .border_color(p.border_subtle)
                                    .child(
                                        div().flex_1().min_w(px(240.0)).flex().flex_col().gap(px(2.0))
                                            .child(div().text_size(px(9.5)).font_weight(FontWeight::SEMIBOLD).text_color(p.text_muted).child("INPUTS & BEST USE"))
                                            .child(div().text_size(px(11.0)).text_color(p.text_primary).child(format!("{} · {}", spec.inputs_required, spec.best_for))),
                                    )
                                    .child(
                                        div().flex_1().min_w(px(240.0)).flex().flex_col().gap(px(2.0))
                                            .child(div().text_size(px(9.5)).font_weight(FontWeight::SEMIBOLD).text_color(p.success).child("MEASURED BENCHMARK"))
                                            .child(div().text_size(px(11.0)).text_color(p.success).child(spec.measured_benchmark)),
                                    )
                                    .child(
                                        div().flex_1().min_w(px(240.0)).flex().flex_col().gap(px(2.0))
                                            .child(div().text_size(px(9.5)).font_weight(FontWeight::SEMIBOLD).text_color(p.warning).child("PHYSICAL LIMIT & NEXT STEP"))
                                            .child(div().text_size(px(11.0)).text_color(p.text_muted).child(format!("{} {}", spec.physical_limits, spec.upgrade_hint))),
                                    ),
                            ),
                    ),
            )
            // Proportional Flex 7-Row Benchmark Matrix (zero overflow at any width)
            .child(
                div()
                    .w_full()
                    .overflow_hidden()
                    .p(px(15.0))
                    .rounded(px(11.0))
                    .bg(p.bg_panel)
                    .border_1()
                    .border_color(p.border)
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .child(
                        div()
                            .w_full()
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .justify_between()
                            .gap(px(6.0))
                            .child(div().text_size(px(12.5)).font_weight(FontWeight::SEMIBOLD).text_color(p.text_primary).child("Measured M3 Max 4-Angle Stress Matrix (Frontal · Yaw 25° · Yaw 45° · Pitch +20°)"))
                            .child(div().text_size(px(10.0)).text_color(p.text_muted).child("silicon-face image + verify_suite/verifier.py")),
                    )
                    .child(
                        div()
                            .w_full()
                            .overflow_hidden()
                            .px(px(10.0))
                            .py(px(5.5))
                            .rounded(px(6.0))
                            .bg(p.bg_elevated)
                            .flex()
                            .items_center()
                            .gap(px(8.0))
                            .text_size(px(10.0))
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(p.text_muted)
                            .child(div().flex_1().min_w_0().child("Configuration"))
                            .child(div().w(px(86.0)).flex_shrink_0().child("Input"))
                            .child(div().w(px(108.0)).flex_shrink_0().child("Latency / FPS"))
                            .child(div().w(px(48.0)).flex_shrink_0().child("Mean"))
                            .child(div().w(px(50.0)).flex_shrink_0().child("Frontal"))
                            .child(div().w(px(54.0)).flex_shrink_0().child("ArcFace"))
                            .child(div().w(px(50.0)).flex_shrink_0().child("ViT"))
                            .child(div().w(px(112.0)).flex_shrink_0().child("4-Angle Verdict")),
                    )
                    .children(bench_rows.into_iter().map(
                        |(cfg, inp, lat, mean, front, arc, vit, pass, good)| {
                            div()
                                .w_full()
                                .overflow_hidden()
                                .px(px(10.0))
                                .py(px(6.0))
                                .border_b_1()
                                .border_color(p.border_subtle)
                                .flex()
                                .items_center()
                                .gap(px(8.0))
                                .text_size(px(10.5))
                                .child(div().flex_1().min_w_0().font_weight(FontWeight::MEDIUM).text_color(p.text_primary).child(cfg))
                                .child(div().w(px(86.0)).flex_shrink_0().text_color(p.text_secondary).child(inp))
                                .child(div().w(px(108.0)).flex_shrink_0().text_color(p.text_secondary).child(lat))
                                .child(div().w(px(48.0)).flex_shrink_0().font_weight(FontWeight::SEMIBOLD).text_color(p.text_primary).child(mean))
                                .child(div().w(px(50.0)).flex_shrink_0().text_color(p.text_secondary).child(front))
                                .child(div().w(px(54.0)).flex_shrink_0().text_color(p.text_secondary).child(arc))
                                .child(div().w(px(50.0)).flex_shrink_0().text_color(p.text_secondary).child(vit))
                                .child(div().w(px(112.0)).flex_shrink_0().font_weight(FontWeight::MEDIUM).text_color(if good { p.success } else { p.warning }).child(pass))
                        },
                    )),
            )
    }

    // =========================================================================
    // CHAPTER 3 — ENGINE PIPELINE & RUST/METAL OPTIMIZATIONS (20 Hz live DAG)
    // =========================================================================
    fn render_learn_engine_rust(&self, p: StudioPalette, cx: &mut Context<Self>) -> Div {
        let sel = self.learn.selected_stage.min(ENGINE_PIPELINE_STAGES.len() - 1);
        let stage = ENGINE_PIPELINE_STAGES[sel];
        let t = self.learn.anim_sec;

        div()
            .w_full()
            .max_w(px(1060.0))
            .mx_auto()
            .flex()
            .flex_col()
            .gap(px(16.0))
            .child(chapter_intro(
                "Living Inside a 33.3 ms Frame Budget on Apple Silicon",
                "CoreML neural inference already claims ~14.3 ms of every frame. To lock 30 FPS webcam + OBS Virtual Cam with zero WebKit freeze, everything around the models—camera conversion, alignment, semantic masks, CIE Lab blending, and UI—had to collapse into single-upload Metal shaders and ARM64 NEON Rust.",
                ".okf/decisions/004 · native/shaders.metal · native/apple_bridge.mm · src/pipeline.rs · src/color_blend.rs · src/ort_engine.rs · eiln.github.io (ANE DMA)",
                p,
            ))
            // Figure 3: True Parallel Apple Silicon DAG + Exact Reconciled 25.99 -> 21.42 ms Budget Ruler
            .child(
                div()
                    .p(px(15.0))
                    .rounded(px(11.0))
                    .bg(p.bg_panel)
                    .border_1()
                    .border_color(p.border)
                    .flex()
                    .flex_col()
                    .gap(px(12.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(10.0))
                            .child(
                                div()
                                    .flex()
                                    .flex_col()
                                    .gap(px(2.0))
                                    .child(div().text_size(px(12.5)).font_weight(FontWeight::SEMIBOLD).text_color(p.text_primary).child("Figure 3 · Upload Once to Unified Memory, Cut Non-CoreML Overhead by 38%"))
                                    .child(div().text_size(px(10.0)).text_color(p.text_muted).child("1440×960 40-iter engine bench on M3 Max: 25.99 ms (38.5 FPS) → 21.42 ms (46.7 FPS). Click any stage below.")),
                            )
                            .child(
                                div()
                                    .id("learn-goto-live-btn")
                                    .flex_shrink_0()
                                    .px(px(10.0))
                                    .py(px(5.0))
                                    .rounded(px(7.0))
                                    .cursor_pointer()
                                    .bg(p.primary_btn_bg)
                                    .flex()
                                    .items_center()
                                    .gap(px(5.0))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.switch_tab(StudioTab::Live, cx);
                                    }))
                                    .child(lucide_icon(LucideIcon::Camera, 12.0, p.primary_btn_fg))
                                    .child(div().text_size(px(11.0)).font_weight(FontWeight::SEMIBOLD).text_color(p.primary_btn_fg).child("Open Live Stage")),
                            ),
                    )
                    // Part A: True Parallel DAG Schematic (SCRFD -> PoseBank -> HyperSwap; Warp -> [HyperSwap GPU || BiSeNet ANE] -> NEON Lab)
                    .child(
                        div()
                            .relative()
                            .w_full()
                            .h(px(116.0))
                            .rounded(px(8.0))
                            .bg(p.bg_canvas)
                            .child(
                                canvas(
                                    |bounds, _, _| bounds,
                                    move |bounds, _, window, _| {
                                        let ox = bounds.origin.x + px(18.0);
                                        let w = (bounds.size.width - px(36.0)).max(px(240.0));
                                        let h = bounds.size.height;
                                        let y_top = bounds.origin.y + h * 0.25;
                                        let y_mid = bounds.origin.y + h * 0.52;
                                        let y_bot = bounds.origin.y + h * 0.78;

                                        // True pipeline topology anchor points matching src/pipeline.rs:
                                        let p_vimg = point(ox + w * 0.05, y_mid);
                                        let p_scrfd = point(ox + w * 0.19, y_mid);
                                        let p_pose = point(ox + w * 0.35, y_top);
                                        let p_warp = point(ox + w * 0.35, y_mid);
                                        let p_swap = point(ox + w * 0.54, y_top + px(6.0));
                                        let p_bise = point(ox + w * 0.54, y_bot);
                                        let p_neon = point(ox + w * 0.71, y_mid);
                                        let p_pyr = point(ox + w * 0.84, y_mid);
                                        let p_gpui = point(ox + w * 0.95, y_mid);

                                        let edges = [
                                            (p_vimg, p_scrfd, p.border),
                                            (p_scrfd, p_pose, p.accent_soft), // 5-pt landmarks -> PoseBank
                                            (p_pose, p_swap, p.accent_soft),  // 512-D emb -> HyperSwap
                                            (p_scrfd, p_warp, p.border),
                                            (p_warp, p_swap, p.accent),       // 256px crop -> HyperSwap (GPU)
                                            (p_warp, p_bise, p.success),      // 512px crop -> BiSeNet (ANE)
                                            (p_swap, p_neon, p.accent),
                                            (p_bise, p_neon, p.success),
                                            (p_neon, p_pyr, p.border),
                                            (p_pyr, p_gpui, p.border),
                                        ];
                                        for (a, b, col) in edges {
                                            let mut e = PathBuilder::stroke(px(1.6));
                                            e.move_to(a);
                                            e.line_to(b);
                                            if let Ok(path) = e.build() {
                                                window.paint_path(path, col);
                                            }
                                        }

                                        // Dual-branch animated frame packet that visibly forks across GPU || ANE!
                                        let u = (t * 0.28).fract();
                                        let lerp = |a: Point<Pixels>, b: Point<Pixels>, s: f32| {
                                            let sm = smoothstep(0.0, 1.0, s);
                                            point(a.x + (b.x - a.x) * sm, a.y + (b.y - a.y) * sm)
                                        };
                                        if u < 0.25 {
                                            let pt = if u < 0.125 {
                                                lerp(p_vimg, p_scrfd, u / 0.125)
                                            } else {
                                                lerp(p_scrfd, p_warp, (u - 0.125) / 0.125)
                                            };
                                            paint_circle_fill(window, pt, px(5.5), p.accent_soft);
                                            paint_circle_fill(window, pt, px(2.8), p.accent);
                                        } else if u < 0.72 {
                                            // Parallel fork (proportional dwell reflecting ~14.3 ms CoreML floor!)
                                            let f = (u - 0.25) / 0.47;
                                            let (pt_gpu, pt_ane) = if f < 0.5 {
                                                (lerp(p_warp, p_swap, f * 2.0), lerp(p_warp, p_bise, f * 2.0))
                                            } else {
                                                (lerp(p_swap, p_neon, (f - 0.5) * 2.0), lerp(p_bise, p_neon, (f - 0.5) * 2.0))
                                            };
                                            paint_circle_fill(window, pt_gpu, px(5.5), p.accent_soft);
                                            paint_circle_fill(window, pt_gpu, px(2.8), p.accent);
                                            paint_circle_fill(window, pt_ane, px(5.5), p.success_soft);
                                            paint_circle_fill(window, pt_ane, px(2.8), p.success);
                                        } else {
                                            let f = (u - 0.72) / 0.28;
                                            let pt = if f < 0.5 {
                                                lerp(p_neon, p_pyr, f * 2.0)
                                            } else {
                                                lerp(p_pyr, p_gpui, (f - 0.5) * 2.0)
                                            };
                                            paint_circle_fill(window, pt, px(5.5), p.success_soft);
                                            paint_circle_fill(window, pt, px(2.8), p.success);
                                        }

                                        // Highlight anchor dots
                                        for (pt, st_idx) in [
                                            (p_vimg, 0),
                                            (p_scrfd, 1),
                                            (p_warp, 2),
                                            (p_pose, 3),
                                            (p_swap, 4),
                                            (p_bise, 4),
                                            (p_neon, 5),
                                            (p_pyr, 6),
                                            (p_gpui, 7),
                                        ] {
                                            let active = st_idx == sel;
                                            paint_circle_fill(window, pt, if active { px(5.0) } else { px(3.5) }, if active { p.accent } else { p.text_muted });
                                        }
                                    },
                                )
                                .size_full(),
                            )
                            // Responsive proportional labels aligned directly to the DAG anchors at every window width
                            .child(div().absolute().top(px(74.0)).left(relative(0.02)).text_size(px(9.5)).text_color(p.text_secondary).child("01 vImage"))
                            .child(div().absolute().top(px(74.0)).left(relative(0.15)).text_size(px(9.5)).text_color(p.text_secondary).child("02 SCRFD 4.9ms"))
                            .child(div().absolute().top(px(6.0)).left(relative(0.29)).text_size(px(9.5)).text_color(p.accent).child("04 PoseBank 512-D (0.01ms)"))
                            .child(div().absolute().top(px(74.0)).left(relative(0.30)).text_size(px(9.5)).text_color(p.text_secondary).child("03 Dual Warp 0.8ms"))
                            .child(div().absolute().top(px(6.0)).left(relative(0.50)).text_size(px(9.5)).font_weight(FontWeight::SEMIBOLD).text_color(p.accent).child("05a HyperSwap (GPU)"))
                            .child(div().absolute().bottom(px(5.0)).left(relative(0.50)).text_size(px(9.5)).font_weight(FontWeight::SEMIBOLD).text_color(p.success).child("05b BiSeNet-R18 (ANE)"))
                            .child(div().absolute().top(px(74.0)).left(relative(0.67)).text_size(px(9.5)).text_color(p.text_secondary).child("06 NEON Lab"))
                            .child(div().absolute().top(px(74.0)).left(relative(0.80)).text_size(px(9.5)).text_color(p.text_secondary).child("07 Metal Pyr"))
                            .child(div().absolute().top(px(74.0)).left(relative(0.91)).text_size(px(9.5)).text_color(p.text_secondary).child("08 GPUI")),
                    )
                    // Part B: Exact Reconciled Frame-Budget Ruler (scale_max = 35.0 ms + 33.3 ms deadline!)
                    .child(
                        div()
                            .p(px(11.0))
                            .rounded(px(8.0))
                            .bg(p.bg_canvas)
                            .flex()
                            .flex_col()
                            .gap(px(7.0))
                            .child(
                                div()
                                    .relative()
                                    .w_full()
                                    .h(px(48.0))
                                    .child(
                                        canvas(
                                            |bounds, _, _| bounds,
                                            move |bounds, _, window, _| {
                                                let ox = bounds.origin.x + px(108.0);
                                                let w = (bounds.size.width - px(120.0)).max(px(160.0));
                                                let scale_max = 35.0_f32; // includes 33.3 ms (30 FPS) deadline!

                                                // Exact sums: Before = 6.61 + 1.80 + 12.97 + 3.01 + 1.60 = 25.99 ms
                                                let before_segs = [
                                                    (6.61_f32, p.warning),
                                                    (1.80, p.accent),
                                                    (12.97, p.text_muted),
                                                    (3.01, p.danger),
                                                    (1.60, p.accent_soft),
                                                ];
                                                // Exact sums: After = 4.90 + 0.81 + 14.34 + 0.76 + 0.61 = 21.42 ms
                                                let after_segs = [
                                                    (4.90_f32, p.warning),
                                                    (0.81, p.accent),
                                                    (14.34, p.text_muted),
                                                    (0.76, p.success),
                                                    (0.61, p.accent_soft),
                                                ];

                                                let mut bx = ox;
                                                for (ms, col) in before_segs {
                                                    let sw = w * (ms / scale_max);
                                                    paint_rounded_rect(window, bx, bounds.origin.y + px(4.0), (sw - px(1.5)).max(px(2.0)), px(14.0), px(3.0), col, transparent_black());
                                                    bx += sw;
                                                }
                                                let mut ax = ox;
                                                for (ms, col) in after_segs {
                                                    let sw = w * (ms / scale_max);
                                                    paint_rounded_rect(window, ax, bounds.origin.y + px(26.0), (sw - px(1.5)).max(px(2.0)), px(14.0), px(3.0), col, transparent_black());
                                                    ax += sw;
                                                }

                                                // 33.3 ms (30 FPS) budget marker
                                                let dl_x = ox + w * (33.3 / scale_max);
                                                let mut dl = PathBuilder::stroke(px(1.5));
                                                dl.move_to(point(dl_x, bounds.origin.y));
                                                dl.line_to(point(dl_x, bounds.origin.y + bounds.size.height));
                                                if let Ok(path) = dl.build() {
                                                    window.paint_path(path, p.warning);
                                                }
                                            },
                                        )
                                        .size_full(),
                                    )
                                    .child(div().absolute().top(px(5.0)).left(px(0.0)).text_size(px(10.0)).text_color(p.text_muted).child("Before · 25.99 ms"))
                                    .child(div().absolute().top(px(27.0)).left(px(0.0)).text_size(px(10.0)).font_weight(FontWeight::SEMIBOLD).text_color(p.success).child("After · 21.42 ms")),
                            )
                            // Dedicated 5-swatch legend cleanly OUTSIDE the canvas
                            .child(
                                div()
                                    .flex()
                                    .flex_wrap()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(10.0))
                                    .child(
                                        div()
                                            .flex()
                                            .flex_wrap()
                                            .gap(px(12.0))
                                            .child(swatch_label(p.warning, "SCRFD (6.61→4.90 ms)", p))
                                            .child(swatch_label(p.accent, "Metal Warp (1.80→0.81 ms)", p))
                                            .child(swatch_label(p.text_muted, "CoreML Floor (~14.3 ms)", p))
                                            .child(swatch_label(p.success, "Mask+Lab (3.01→0.76 ms, 4×)", p))
                                            .child(swatch_label(p.accent_soft, "Metal Pyr+ROI (1.60→0.61 ms)", p)),
                                    )
                                    .child(div().text_size(px(10.0)).text_color(p.warning).child("Right amber line = 33.3 ms (30 FPS)")),
                            ),
                    )
                    // Interactive 8-Stage Chips
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .gap(px(6.0))
                            .children(ENGINE_PIPELINE_STAGES.iter().map(|st| {
                                let idx = st.index;
                                let is_cur = idx == sel;
                                div()
                                    .id(SharedString::from(format!("pipe-node-{idx}")))
                                    .px(px(8.5))
                                    .py(px(4.5))
                                    .rounded(px(6.0))
                                    .cursor_pointer()
                                    .bg(if is_cur { p.accent_soft } else { p.bg_elevated })
                                    .border_1()
                                    .border_color(if is_cur { p.accent } else { transparent_black() })
                                    .hover(move |s| s.bg(if is_cur { p.accent_soft } else { p.bg_hover }))
                                    .flex()
                                    .items_center()
                                    .gap(px(5.0))
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.learn.selected_stage = idx;
                                        cx.notify();
                                    }))
                                    .child(div().text_size(px(10.5)).font_weight(FontWeight::SEMIBOLD).text_color(if is_cur { p.accent } else { p.text_primary }).child(st.short_code))
                                    .child(div().text_size(px(10.0)).text_color(if is_cur { p.accent } else { p.text_muted }).child(st.latency_ms))
                            })),
                    )
                    // Selected Stage Inspector
                    .child(
                        div()
                            .p(px(12.0))
                            .rounded(px(8.0))
                            .bg(p.bg_canvas)
                            .flex()
                            .flex_col()
                            .gap(px(5.0))
                            .child(
                                div()
                                    .flex()
                                    .flex_wrap()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(8.0))
                                    .child(div().min_w_0().text_size(px(12.5)).font_weight(FontWeight::SEMIBOLD).text_color(p.text_primary).child(format!("Stage 0{} · {} ({})", stage.index + 1, stage.name, stage.runtime)))
                                    .child(div().flex_shrink_0().text_size(px(10.5)).font_weight(FontWeight::SEMIBOLD).text_color(p.success).child(format!("{}  ·  {}", stage.latency_ms, stage.io_shape))),
                            )
                            .child(div().text_size(px(11.5)).text_color(p.text_secondary).child(format!("{} {}", stage.summary, stage.deep_dive))),
                    ),
            )
            // 6 Rust & Apple Silicon Optimizations (renders BOTH Bottleneck & Fix!)
            .child(
                div()
                    .p(px(15.0))
                    .rounded(px(11.0))
                    .bg(p.bg_panel)
                    .border_1()
                    .border_color(p.border)
                    .flex()
                    .flex_col()
                    .gap(px(11.0))
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .justify_between()
                            .gap(px(6.0))
                            .child(div().text_size(px(12.5)).font_weight(FontWeight::SEMIBOLD).text_color(p.text_primary).child("Six Systems-Level Rust, Metal & Accelerate Optimizations"))
                            .child(div().text_size(px(10.0)).text_color(p.text_muted).child("46.7 FPS peak · 0.0–0.3% idle CPU · 17 MB ARM64 binary / 48 MB .app")),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .gap(px(10.0))
                            .children(RUST_OPTIMIZATIONS.iter().map(|opt| {
                                div()
                                    .flex_1()
                                    .min_w(px(340.0))
                                    .overflow_hidden()
                                    .p(px(13.0))
                                    .rounded(px(9.0))
                                    .bg(p.bg_canvas)
                                    .flex()
                                    .flex_col()
                                    .gap(px(6.5))
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .justify_between()
                                            .gap(px(8.0))
                                            .child(div().flex_1().min_w_0().text_size(px(12.0)).font_weight(FontWeight::SEMIBOLD).text_color(p.text_primary).child(opt.title))
                                            .child(
                                                div()
                                                    .flex_shrink_0()
                                                    .px(px(6.5))
                                                    .py(px(2.0))
                                                    .rounded(px(4.5))
                                                    .bg(p.success_soft)
                                                    .text_size(px(10.0))
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(p.success)
                                                    .child(opt.speedup_badge),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .flex()
                                            .flex_col()
                                            .gap(px(4.0))
                                            .child(
                                                div()
                                                    .flex()
                                                    .items_center()
                                                    .gap(px(8.0))
                                                    .child(div().w(px(42.0)).flex_shrink_0().text_size(px(9.5)).text_color(p.text_muted).child("BEFORE"))
                                                    .child(div().flex_1().min_w(px(40.0)).h(px(4.5)).rounded_full().bg(p.bg_elevated).overflow_hidden().child(div().w(relative(opt.before_ratio)).h_full().rounded_full().bg(p.warning)))
                                                    .child(div().flex_shrink_0().text_size(px(10.0)).text_color(p.warning).child(opt.before_metric)),
                                            )
                                            .child(
                                                div()
                                                    .flex()
                                                    .items_center()
                                                    .gap(px(8.0))
                                                    .child(div().w(px(42.0)).flex_shrink_0().text_size(px(9.5)).text_color(p.text_muted).child("AFTER"))
                                                    .child(div().flex_1().min_w(px(40.0)).h(px(4.5)).rounded_full().bg(p.bg_elevated).overflow_hidden().child(div().w(relative(opt.after_ratio)).h_full().rounded_full().bg(p.success)))
                                                    .child(div().flex_shrink_0().text_size(px(10.0)).font_weight(FontWeight::SEMIBOLD).text_color(p.success).child(opt.after_metric)),
                                            ),
                                    )
                                    .child(div().text_size(px(10.5)).text_color(p.text_muted).child(format!("Bottleneck: {}", opt.problem)))
                                    .child(div().text_size(px(11.0)).text_color(p.text_secondary).child(format!("Fix: {}", opt.rust_solution)))
                                    .child(
                                        div()
                                            .flex()
                                            .flex_wrap()
                                            .justify_between()
                                            .gap(px(6.0))
                                            .text_size(px(9.5))
                                            .text_color(p.text_muted)
                                            .child(opt.category)
                                            .child(opt.file_ref),
                                    )
                            })),
                    ),
            )
    }

    // =========================================================================
    // CHAPTER 4 — DEFENSIVE KYC v2 ARCHITECTURE (20 Hz live optics + rings)
    // =========================================================================
    fn render_learn_kyc(&self, p: StudioPalette, cx: &mut Context<Self>) -> Div {
        let sel = self.learn.selected_kyc_step.min(5);
        let step = kyc_step_principle(sel);
        let t = self.learn.anim_sec;

        // Exact weights verified in verify_suite/kyc_worker.py (raw sum 105 Full / 77 Photo -> normalized to 100)
        let nine_gates = [
            ("identity", "1. Dual 1:1 Identity (ArcFace + AdaFace)", "28 pts"),
            ("fiqa", "2. ISO/IEC 29794-5 FIQA Quality", "8 pts"),
            ("pad", "3. Multi-Scale PAD + 2D FFT Moiré", "14 pts"),
            ("deepfake", "4. Anti-Deepfake ViT + CVPR-24 NPR", "12 pts"),
            ("zoom_3d", "5. Active 3D Pinhole Proximity", "10 pts (active)"),
            ("flash", "6. Active 3D Color Flash (NDSS 2018)", "10 pts (active)"),
            ("challenge", "7. Server-Verified Randomized Poses", "8 pts (active)"),
            ("demographics", "8. Age & Gender Consistency", "5 pts"),
            ("ocular_skin", "9. FISWG Ocular, Skin & Neck Seam", "10 pts"),
        ];

        div()
            .w_full()
            .max_w(px(1060.0))
            .mx_auto()
            .flex()
            .flex_col()
            .gap(px(16.0))
            .child(chapter_intro(
                "How Modern Liveness Systems Catch Synthetic Video With Physics, Not Just AI",
                "A single deepfake detector is brittle and sensitive to lighting or framing. Real defensive evaluation stacks three independent layers—camera-stream sensor forensics, active 3D geometry and unpredictable color-flash physics, and dual-model identity scoring—so synthetic artifacts missed by one signal are still flagged by independent physics and sensor checks.",
                "verify_suite/verifier.py · verify_suite/run_self_tests.py (22/22 PASS) · ISO 30107-3 · ISO 29794-5 · CEN/TS 18099 · NDSS 2018 · CVPR 2024",
                p,
            ))
            // Two Side-by-Side Zero-Overlap Physics Diagrams
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap(px(12.0))
                    // Figure 4: 2-Column 3-Layer Defense Ring (Outside-In Scan Wave, Zero Overlap)
                    .child(
                        div()
                            .flex_1()
                            .min_w(px(360.0))
                            .overflow_hidden()
                            .p(px(14.0))
                            .rounded(px(11.0))
                            .bg(p.bg_panel)
                            .border_1()
                            .border_color(p.border)
                            .flex()
                            .flex_col()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .flex()
                                    .flex_wrap()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(8.0))
                                    .child(div().flex_1().min_w(px(200.0)).text_size(px(11.5)).font_weight(FontWeight::SEMIBOLD).text_color(p.text_primary).child("Figure 4 · Three Independent Rings (Outside-In Screening)"))
                                    .child(
                                        div()
                                            .id("learn-goto-kyc-btn")
                                            .flex_shrink_0()
                                            .px(px(8.5))
                                            .py(px(3.5))
                                            .rounded(px(6.0))
                                            .cursor_pointer()
                                            .bg(p.primary_btn_bg)
                                            .text_size(px(10.5))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(p.primary_btn_fg)
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.switch_tab(StudioTab::Kyc, cx);
                                            }))
                                            .child("Open Anti-Deepfake Lab →"),
                                    ),
                            )
                            .child(
                                div()
                                    .w_full()
                                    .p(px(10.0))
                                    .rounded(px(8.0))
                                    .bg(p.bg_canvas)
                                    .flex()
                                    .items_center()
                                    .gap(px(12.0))
                                    // Left: dedicated 152x152 canvas
                                    .child(
                                        div()
                                            .w(px(152.0))
                                            .h(px(152.0))
                                            .flex_shrink_0()
                                            .child(
                                                canvas(
                                                    |bounds, _, _| bounds,
                                                    move |bounds, _, window, _| {
                                                        let cx_p = bounds.origin.x + bounds.size.width * 0.5;
                                                        let cy_p = bounds.origin.y + bounds.size.height * 0.5;
                                                        let c = point(cx_p, cy_p);

                                                        paint_circle_stroke(window, c, px(64.0), px(1.8), p.warning, 48);
                                                        paint_circle_stroke(window, c, px(44.0), px(1.8), p.accent, 40);
                                                        paint_circle_stroke(window, c, px(24.0), px(1.8), p.success, 32);
                                                        paint_circle_fill(window, c, px(5.5), p.success);

                                                        // Outside-in screening wave (Layer 1 -> Layer 2 -> Layer 3)
                                                        let wave = (t * 0.30).fract();
                                                        let wr = px(64.0 - 40.0 * smoothstep(0.0, 1.0, wave));
                                                        paint_circle_stroke(window, c, wr, px(1.4), p.accent_soft, 40);
                                                    },
                                                )
                                                .size_full(),
                                            ),
                                    )
                                    // Right: flex_1 min_w_0 legend (zero overlap at any width!)
                                    .child(
                                        div()
                                            .flex_1()
                                            .min_w_0()
                                            .flex()
                                            .flex_col()
                                            .gap(px(8.5))
                                            .child(
                                                div().flex().flex_col().gap(px(1.5))
                                                    .child(div().text_size(px(10.0)).font_weight(FontWeight::BOLD).text_color(p.warning).child("LAYER 1 · OUTER RING (IAD + FIQA)"))
                                                    .child(div().text_size(px(10.0)).text_color(p.text_secondary).child("Camera sensor metadata, cadence, zero-diff loop veto & ISO 29794-5 baseline quality.")),
                                            )
                                            .child(
                                                div().flex().flex_col().gap(px(1.5))
                                                    .child(div().text_size(px(10.0)).font_weight(FontWeight::BOLD).text_color(p.accent).child("LAYER 2 · ACTIVE + PASSIVE PAD"))
                                                    .child(div().text_size(px(10.0)).text_color(p.text_secondary).child("3D zoom, random poses, 5-color flash, MiniFASNet + FFT moiré, ViT/NPR & POS-rPPG.")),
                                            )
                                            .child(
                                                div().flex().flex_col().gap(px(1.5))
                                                    .child(div().text_size(px(10.0)).font_weight(FontWeight::BOLD).text_color(p.success).child("LAYER 3 · CORE IDENTITY & RISK"))
                                                    .child(div().text_size(px(10.0)).text_color(p.text_secondary).child("Dual ArcFace + AdaFace (worst pose), FISWG seam audit & 3-tier verdict.")),
                                            ),
                                    ),
                            ),
                    )
                    // Figure 5: Physically Accurate Far↔Near Rigid Head vs Flat Plane + 5-Color Lambertian Flash
                    .child(
                        div()
                            .flex_1()
                            .min_w(px(360.0))
                            .overflow_hidden()
                            .p(px(14.0))
                            .rounded(px(11.0))
                            .bg(p.bg_panel)
                            .border_1()
                            .border_color(p.border)
                            .flex()
                            .flex_col()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .flex()
                                    .flex_wrap()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(6.0))
                                    .child(div().text_size(px(11.5)).font_weight(FontWeight::SEMIBOLD).text_color(p.text_primary).child("Figure 5 · Pinhole Foreshortening & 5-Color Flash Optics"))
                                    .child(div().text_size(px(10.0)).text_color(p.text_muted).child("Live Far ↔ Near + RGB flash cycle")),
                            )
                            .child(
                                div()
                                    .w_full()
                                    .rounded(px(8.0))
                                    .bg(p.bg_canvas)
                                    .flex()
                                    .flex_col()
                                    .child(
                                        div()
                                            .relative()
                                            .w_full()
                                            .h(px(140.0))
                                            .child(
                                                canvas(
                                                    |bounds, _, _| bounds,
                                                    move |bounds, _, window, _| {
                                                        let w = bounds.size.width;
                                                        let h = bounds.size.height;
                                                        let mid_x = bounds.origin.x + w * 0.5;
                                                        let cy = bounds.origin.y + h * 0.52;

                                                        // Actual NDSS 2018 5-color flash palette cycling calmly every 1.4s
                                                        let flash_colors: [Hsla; 5] = [
                                                            rgb(0xEF4444).into(), // Red
                                                            rgb(0x22C55E).into(), // Green
                                                            rgb(0x3B82F6).into(), // Blue
                                                            rgb(0x06B6D4).into(), // Cyan
                                                            rgb(0xD946EF).into(), // Magenta
                                                        ];
                                                        let flash_col = flash_colors[((t / 1.4) as usize) % flash_colors.len()];
                                                        let flash_ray = hsla(flash_col.h, flash_col.s, flash_col.l, 0.36);

                                                        // Synchronized rigid Far <-> Near translation (0 = far, 1 = near)
                                                        let near_u = 0.5 - 0.5 * (t * 1.15).cos();
                                                        let travel_px = 28.0 * near_u;

                                                        // Center divider
                                                        let mut dv = PathBuilder::stroke(px(1.0));
                                                        dv.move_to(point(mid_x, bounds.origin.y + px(10.0)));
                                                        dv.line_to(point(mid_x, bounds.origin.y + h - px(8.0)));
                                                        if let Ok(path) = dv.build() {
                                                            window.paint_path(path, p.border_subtle);
                                                        }

                                                        // === LEFT: 3D RIGID HEAD (constant nose relief dz = 18px) ===
                                                        let lens_l = point(bounds.origin.x + px(22.0), cy);
                                                        let plane_l_x = bounds.origin.x + px(54.0);
                                                        let base_l = bounds.origin.x + w * 0.39 - px(travel_px);
                                                        let nose_l = base_l - px(18.0); // rigid constant dz!

                                                        // Virtual camera sensor plane
                                                        let mut sl = PathBuilder::stroke(px(1.2));
                                                        sl.move_to(point(plane_l_x, cy - px(42.0)));
                                                        sl.line_to(point(plane_l_x, cy + px(42.0)));
                                                        if let Ok(path) = sl.build() {
                                                            window.paint_path(path, p.border);
                                                        }

                                                        // 3D curved head profile (forehead -> brow -> nose tip -> lip -> chin)
                                                        let mut head = PathBuilder::stroke(px(2.2));
                                                        head.move_to(point(base_l, cy - px(34.0)));
                                                        head.line_to(point(base_l - px(6.0), cy - px(14.0)));
                                                        head.line_to(point(nose_l, cy));
                                                        head.line_to(point(base_l - px(6.0), cy + px(14.0)));
                                                        head.line_to(point(base_l, cy + px(34.0)));
                                                        if let Ok(path) = head.build() {
                                                            window.paint_path(path, p.success);
                                                        }

                                                        // Flash emitter + pinhole rays + uneven Lambertian n·l bounce spots
                                                        paint_circle_fill(window, lens_l, px(4.5), flash_col);
                                                        let pts_3d = [
                                                            (point(base_l, cy - px(30.0)), 0.40_f32), // angled forehead (dimmer)
                                                            (point(nose_l, cy - px(9.0)), 0.95_f32),  // nose top (bright n·l!)
                                                            (point(nose_l, cy + px(9.0)), 0.95_f32),  // nose base
                                                            (point(base_l, cy + px(30.0)), 0.40_f32), // angled chin (dimmer)
                                                        ];
                                                        for (pt, nl) in pts_3d {
                                                            let mut ray = PathBuilder::stroke(px(1.1));
                                                            ray.move_to(lens_l);
                                                            ray.line_to(pt);
                                                            if let Ok(path) = ray.build() {
                                                                window.paint_path(path, flash_ray);
                                                            }
                                                            // Colored Lambertian bounce scaled by max(n·l, 0)
                                                            paint_circle_fill(window, pt, px(2.0 + 2.8 * nl), hsla(flash_col.h, flash_col.s, flash_col.l, 0.25 + 0.70 * nl));
                                                            // Exact pinhole projection onto sensor plane
                                                            let frac = (plane_l_x - lens_l.x) / (pt.x - lens_l.x).max(px(6.0));
                                                            let py = cy + (pt.y - cy) * frac;
                                                            paint_circle_fill(window, point(plane_l_x, py), px(2.3), if nl > 0.7 { p.success } else { p.text_muted });
                                                        }

                                                        // === RIGHT: FLAT 2D SCREEN (dz = 0 everywhere!) ===
                                                        let lens_r = point(mid_x + px(22.0), cy);
                                                        let plane_r_x = mid_x + px(54.0);
                                                        let screen_r = mid_x + w * 0.39 - px(travel_px);

                                                        let mut sr = PathBuilder::stroke(px(1.2));
                                                        sr.move_to(point(plane_r_x, cy - px(42.0)));
                                                        sr.line_to(point(plane_r_x, cy + px(42.0)));
                                                        if let Ok(path) = sr.build() {
                                                            window.paint_path(path, p.border);
                                                        }

                                                        let mut flat = PathBuilder::stroke(px(2.4));
                                                        flat.move_to(point(screen_r, cy - px(34.0)));
                                                        flat.line_to(point(screen_r, cy + px(34.0)));
                                                        if let Ok(path) = flat.build() {
                                                            window.paint_path(path, p.danger);
                                                        }
                                                        paint_circle_fill(window, lens_r, px(4.5), flash_col);
                                                        for (dy, is_nose) in [(-30.0_f32, false), (-9.0, true), (9.0, true), (30.0, false)] {
                                                            let pt = point(screen_r, cy + px(dy));
                                                            let mut ray = PathBuilder::stroke(px(1.1));
                                                            ray.move_to(lens_r);
                                                            ray.line_to(pt);
                                                            if let Ok(path) = ray.build() {
                                                                window.paint_path(path, flash_ray);
                                                            }
                                                            // Identical uniform flat reflection everywhere (CV ≈ 0!)
                                                            paint_circle_fill(window, pt, px(3.2), hsla(flash_col.h, flash_col.s, flash_col.l, 0.55));
                                                            let frac = (plane_r_x - lens_r.x) / (pt.x - lens_r.x).max(px(6.0));
                                                            let py = cy + (pt.y - cy) * frac;
                                                            paint_circle_fill(window, point(plane_r_x, py), px(2.3), if is_nose { p.danger } else { p.text_muted });
                                                        }
                                                    },
                                                )
                                                .size_full(),
                                            )
                                            .child(div().absolute().top(px(6.0)).left(px(12.0)).text_size(px(9.5)).font_weight(FontWeight::SEMIBOLD).text_color(p.success).child("3D Head (z_nose < z_cheek)"))
                                            .child(div().absolute().top(px(6.0)).right(px(12.0)).text_size(px(9.5)).font_weight(FontWeight::SEMIBOLD).text_color(p.danger).child("2D Screen / Print (flat z)")),
                                    )
                                    // Clean 2-column caption footer OUTSIDE canvas (min_w_0 prevents horizontal overflow!)
                                    .child(
                                        div()
                                            .w_full()
                                            .overflow_hidden()
                                            .px(px(10.0))
                                            .py(px(7.0))
                                            .border_t_1()
                                            .border_color(p.border_subtle)
                                            .flex()
                                            .gap(px(12.0))
                                            .text_size(px(10.0))
                                            .child(div().flex_1().min_w_0().text_color(p.success).child("3D: projected nose span grows faster than cheeks + bright/dim n·l flash spread (CV >= 0.22)"))
                                            .child(div().flex_1().min_w_0().text_color(p.danger).child("2D: projected ratio stays frozen (Δ ≈ 0) + uniform flat flash bounce (CV ≈ 0)")),
                                    ),
                            ),
                    ),
            )
            // Interactive 6-Step Protocol Blueprint
            .child(
                div()
                    .p(px(15.0))
                    .rounded(px(11.0))
                    .bg(p.bg_panel)
                    .border_1()
                    .border_color(p.border)
                    .flex()
                    .flex_col()
                    .gap(px(11.0))
                    .child(div().text_size(px(11.5)).font_weight(FontWeight::SEMIBOLD).text_color(p.text_secondary).child("STEP-BY-STEP ANTI-DEEPFAKE PROTOCOL — CLICK ANY STEP TO INSPECT VERIFIED FORMULAS & THRESHOLDS"))
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .gap(px(6.0))
                            .children((0..6).map(|idx| {
                                let st = kyc_step_principle(idx);
                                let is_cur = idx == sel;
                                div()
                                    .id(SharedString::from(format!("learn-kyc-step-{idx}")))
                                    .px(px(10.0))
                                    .py(px(5.0))
                                    .rounded(px(7.0))
                                    .cursor_pointer()
                                    .bg(if is_cur { p.accent_soft } else { p.bg_elevated })
                                    .border_1()
                                    .border_color(if is_cur { p.accent } else { transparent_black() })
                                    .hover(move |s| s.bg(if is_cur { p.accent_soft } else { p.bg_hover }))
                                    .text_size(px(11.0))
                                    .font_weight(if is_cur { FontWeight::SEMIBOLD } else { FontWeight::MEDIUM })
                                    .text_color(if is_cur { p.accent } else { p.text_primary })
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.learn.selected_kyc_step = idx;
                                        cx.notify();
                                    }))
                                    .child(st.short_name)
                            })),
                    )
                    .child(
                        div()
                            .p(px(13.0))
                            .rounded(px(9.0))
                            .bg(p.bg_canvas)
                            .flex()
                            .flex_col()
                            .gap(px(9.0))
                            .child(
                                div()
                                    .flex()
                                    .flex_wrap()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(8.0))
                                    .child(div().flex_1().min_w(px(220.0)).text_size(px(13.5)).font_weight(FontWeight::BOLD).text_color(p.text_primary).child(step.title))
                                    .child(
                                        div()
                                            .flex_shrink_0()
                                            .px(px(7.5))
                                            .py(px(2.0))
                                            .rounded(px(5.0))
                                            .bg(p.accent_soft)
                                            .text_size(px(10.0))
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(p.accent)
                                            .child(step.standard),
                                    ),
                            )
                            .child(div().text_size(px(12.0)).text_color(p.text_secondary).child(step.mechanism))
                            .child(
                                div()
                                    .flex()
                                    .flex_wrap()
                                    .gap(px(10.0))
                                    .child(
                                        div().flex_1().min_w(px(230.0)).p(px(10.0)).rounded(px(7.0)).bg(p.bg_panel)
                                            .flex().flex_col().gap(px(3.0))
                                            .child(div().text_size(px(9.5)).font_weight(FontWeight::SEMIBOLD).text_color(p.accent).child("SIGNAL & MATH"))
                                            .child(div().text_size(px(11.0)).text_color(p.text_primary).child(step.formula_or_signal)),
                                    )
                                    .child(
                                        div().flex_1().min_w(px(230.0)).p(px(10.0)).rounded(px(7.0)).bg(p.bg_panel)
                                            .flex().flex_col().gap(px(3.0))
                                            .child(div().text_size(px(9.5)).font_weight(FontWeight::SEMIBOLD).text_color(p.warning).child("ARTIFACTS & SPOOFS DETECTED"))
                                            .child(div().text_size(px(11.0)).text_color(p.text_secondary).child(step.attack_blocked)),
                                    )
                                    .child(
                                        div().flex_1().min_w(px(210.0)).p(px(10.0)).rounded(px(7.0)).bg(p.bg_panel)
                                            .flex().flex_col().gap(px(3.0))
                                            .child(div().text_size(px(9.5)).font_weight(FontWeight::SEMIBOLD).text_color(p.success).child("VERIFIED THRESHOLDS"))
                                            .child(div().text_size(px(11.0)).text_color(p.text_secondary).child(step.thresholds)),
                                    ),
                            ),
                    ),
            )
            // Dedicated Layer 0 IAD Veto Callout + Symmetric 3x3 9-Gate Matrix (zero orphan card!)
            .child(
                div()
                    .p(px(15.0))
                    .rounded(px(11.0))
                    .bg(p.bg_panel)
                    .border_1()
                    .border_color(p.border)
                    .flex()
                    .flex_col()
                    .gap(px(10.0))
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .justify_between()
                            .gap(px(6.0))
                            .child(div().text_size(px(12.5)).font_weight(FontWeight::SEMIBOLD).text_color(p.text_primary).child("9-Gate Biometric Scoring Matrix (105 pts Full / 77 pts Photo → Normalized to 100)"))
                            .child(div().text_size(px(10.0)).text_color(p.success).child("22/22 E2E Tests PASS")),
                    )
                    // Layer 0 Hard Veto entry strip
                    .child(
                        div()
                            .w_full()
                            .overflow_hidden()
                            .px(px(11.0))
                            .py(px(8.0))
                            .rounded(px(7.5))
                            .bg(p.warning_soft)
                            .flex()
                            .items_start()
                            .justify_between()
                            .gap(px(10.0))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .flex()
                                    .items_start()
                                    .gap(px(8.0))
                                    .child(div().flex_shrink_0().pt(px(1.5)).child(lucide_icon(LucideIcon::TriangleAlert, 13.5, p.warning)))
                                    .child(
                                        div()
                                            .flex_1()
                                            .min_w_0()
                                            .flex()
                                            .flex_col()
                                            .gap(px(2.0))
                                            .child(div().text_size(px(11.0)).font_weight(FontWeight::SEMIBOLD).text_color(p.text_primary).child("Layer 0 · CEN/TS 18099 Sensor IAD Hard Veto"))
                                            .child(div().text_size(px(10.5)).text_color(p.text_secondary).child(kyc_gate_principle("iad"))),
                                    ),
                            )
                            .child(div().flex_shrink_0().pt(px(1.0)).text_size(px(10.0)).font_weight(FontWeight::BOLD).text_color(p.warning).child("HARD VETO")),
                    )
                    // Symmetric 3x3 grid of the 9 scored gates
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .gap(px(8.0))
                            .children(nine_gates.into_iter().map(|(gid, title, weight)| {
                                div()
                                    .flex_1()
                                    .min_w(px(260.0))
                                    .overflow_hidden()
                                    .p(px(10.0))
                                    .rounded(px(7.5))
                                    .bg(p.bg_canvas)
                                    .flex()
                                    .flex_col()
                                    .gap(px(3.5))
                                    .child(
                                        div()
                                            .flex()
                                            .items_center()
                                            .justify_between()
                                            .gap(px(6.0))
                                            .child(div().flex_1().min_w_0().text_size(px(11.0)).font_weight(FontWeight::SEMIBOLD).text_color(p.text_primary).child(title))
                                            .child(div().flex_shrink_0().text_size(px(9.5)).font_weight(FontWeight::MEDIUM).text_color(p.accent).child(weight)),
                                    )
                                    .child(div().text_size(px(10.0)).text_color(p.text_secondary).child(kyc_gate_principle(gid)))
                            })),
                    ),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[::core::prelude::v1::test]
    fn learn_chapters_cover_origin_modes_engine_and_kyc() {
        assert_eq!(LearnChapter::ALL.len(), 4);
        assert_eq!(LearnStageState::default().chapter, LearnChapter::Story);
        assert!(!LearnStageState::default().sources_expanded);
        assert!(!LearnChapter::Story.has_live_diagram());
        assert!(!LearnChapter::Modes.has_live_diagram());
        assert!(LearnChapter::EngineRust.has_live_diagram());
        assert!(LearnChapter::KycDefense.has_live_diagram());
        let labels: Vec<&str> = LearnChapter::ALL.into_iter().map(|c| c.label()).collect();
        assert!(labels.iter().any(|l| l.contains("Origin")));
        assert!(labels.iter().any(|l| l.contains("Modes")));
        assert!(labels.iter().any(|l| l.contains("Rust")));
        assert!(labels.iter().any(|l| l.contains("Anti-Deepfake")));
        let banned = [
            "kyc",
            "passport",
            "withpersona",
            "between id",
            "target 1",
            "target 2",
            "target 3",
            "target_user",
            "blue-eye",
            "41-year",
            "41y",
            "onboarding",
            "portrait transplant",
        ];
        let check_clean = |ctx: &str, text: &str| {
            let low = text.to_ascii_lowercase();
            for term in banned {
                assert!(!low.contains(term), "{ctx} leaked sensitive term '{term}': {text}");
            }
        };
        for l in &labels {
            check_clean("LearnChapter", l);
        }
        for tab in crate::gui::StudioTab::ALL {
            check_clean("StudioTab", tab.label());
        }
        for mode in DeploymentMode::ALL {
            let s = mode.spec();
            for txt in [s.short_label, s.title, s.inputs_required, s.latency_note, s.best_for, s.core_principle, s.measured_benchmark, s.physical_limits, s.upgrade_hint] {
                check_clean("DeploymentMode", txt);
            }
        }
        for src in PROVENANCE_SOURCES {
            check_clean("Provenance.tag", src.tag);
            check_clean("Provenance.citation", src.citation);
            check_clean("Provenance.scope", src.scope);
        }
        for act in RESEARCH_ACTS {
            for txt in [act.title, act.source_ref, act.starting_question, act.what_broke, act.engineering_pivot, act.verified_outcome] {
                check_clean(act.code, txt);
            }
        }
        for rp in REJECTED_PATHS {
            for txt in [rp.approach, rp.measured_evidence, rp.chosen_instead, rp.source_ref] {
                check_clean("RejectedPath", txt);
            }
        }
        for idx in 0..6 {
            let st = kyc_step_principle(idx);
            for txt in [st.title, st.standard, st.mechanism, st.formula_or_signal, st.attack_blocked, st.thresholds] {
                check_clean(st.short_name, txt);
            }
        }
        for gid in ["identity", "fiqa", "pad", "deepfake", "zoom_3d", "flash", "challenge", "demographics", "ocular_skin", "iad"] {
            check_clean(gid, kyc_gate_principle(gid));
        }
    }
}
