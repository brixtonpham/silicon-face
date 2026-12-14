use crate::gui::helpers::{StudioPalette, lucide_icon};
use crate::gui::StudioTab;
use gpui_kit::assets::IconName as LucideIcon;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

/// The 4 deployable operating modes of Silicon-Face Studio, progressing from zero-training
/// 1-shot photography up to multi-view 3D PoseBank and fine-tuned real-time Studio personas.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DeploymentMode {
    OneShotPhoto,
    OneShotLive,
    PoseBank3D,
    PersonaStudio,
}

#[derive(Clone, Copy, Debug)]
pub struct ModeSpec {
    pub short_label: &'static str,
    pub title: &'static str,
    pub badge: &'static str,
    pub inputs_required: &'static str,
    pub latency_note: &'static str,
    pub best_for: &'static str,
    pub pipeline_stages: &'static [&'static str],
    pub core_principle: &'static str,
    pub measured_benchmark: &'static str,
    pub physical_limits: &'static str,
    pub upgrade_hint: &'static str,
    pub recommended_tab: StudioTab,
}

impl DeploymentMode {
    pub const ALL: [DeploymentMode; 4] = [
        DeploymentMode::OneShotPhoto,
        DeploymentMode::OneShotLive,
        DeploymentMode::PoseBank3D,
        DeploymentMode::PersonaStudio,
    ];

    pub fn icon(self) -> LucideIcon {
        match self {
            Self::OneShotPhoto => LucideIcon::Image,
            Self::OneShotLive => LucideIcon::Zap,
            Self::PoseBank3D => LucideIcon::Layers,
            Self::PersonaStudio => LucideIcon::Sparkles,
        }
    }

    pub fn spec(self) -> ModeSpec {
        match self {
            Self::OneShotPhoto => ModeSpec {
                short_label: "1-Shot Photo",
                title: "1-Shot Studio Photo (Zero-Training Still)",
                badge: "1 Source + 1 Target",
                inputs_required: "1 frontal source portrait + 1 target image (zero fine-tuning)",
                latency_note: "112.6 ms/photo (High + GFPGAN 1.4 512px) · 21.7 ms (Natural)",
                best_for: "Instant high-res portrait swaps, before/after wipe inspection, and 1-click Anti-Deepfake scoring",
                pipeline_stages: &[
                    "SCRFD 640",
                    "Umeyama 5-pt",
                    "ArcFace 512-D",
                    "HyperSwap 1c",
                    "BiSeNet 19-cls",
                    "CIE Lab + 4-Lvl Pyr",
                    "GFPGAN 512",
                ],
                core_principle: "A zero-training single-image synthesis pass from one frontal photo. The engine compresses one source face into a 512-number ArcFace vector, injects facial geometry via HyperSwap 1c AdaIN layers, matches lighting with a 4-level Metal Laplacian pyramid plus CIE Lab skin transfer, and optionally upscales detail to 512px via GFPGAN 1.4.",
                measured_benchmark: "M3 Max (local portrait bench): 4/4 PASS across frontal, 25°/45° yaw, and +20° pitch on Sample A (86.8 mean, 89.0 frontal). Unseen Sample B (zero FT): 0.801 ArcFace (GFPGAN) / 0.817 (Natural). Trade-off: GFPGAN sharpens 45° yaw but drops ViT realism 5.2–9.3 pts.",
                physical_limits: "One frontal 512-D vector encodes global bone structure well, but has to guess unseen profile geometry past 45° yaw and exact iris chroma; large age or skin-tone deltas widen color gaps.",
                upgrade_hint: "Want 30 FPS live webcam motion? Switch to 1-Shot Live. Seeing side-angle drift? Move up to 3D PoseBank.",
                recommended_tab: StudioTab::Photo,
            },
            Self::OneShotLive => ModeSpec {
                short_label: "1-Shot Live",
                title: "1-Shot Instant Live (Zero-Training 30 FPS)",
                badge: "1 Photo → 30 FPS",
                inputs_required: "1 frontal source portrait + live macOS webcam",
                latency_note: "21.7 ms/frame (720p webcam bench · 46.0 FPS peak · locked 30 FPS Virtual Cam)",
                best_for: "Instant real-time experiments with any consenting reference photo at locked 30 FPS and natural sensor texture",
                pipeline_stages: &[
                    "AVFoundation vImage",
                    "Single Metal Upload",
                    "GPU SCRFD",
                    "One-Euro Filter",
                    "HyperSwap ∥ BiSeNet",
                    "NEON Mask + Lab",
                    "Zero-Copy Metal UI",
                ],
                core_principle: "Built for instant 30 FPS live video with zero setup time. Base HyperSwap 1c runs on GPU in parallel with BiSeNet-R18 on ANE while a velocity-adaptive One-Euro filter kills landmark jitter when still without lagging behind head turns; leaving GFPGAN off stays inside the 33.3 ms budget and preserves natural camera noise.",
                measured_benchmark: "M3 Max measured: 21.72 ms steady latency (46.0 FPS peak), locked 30.0 FPS 720p webcam + OBS Virtual Cam, 86.8% mean ViT realism (91.4 frontal on Sample A; 0.817 mean ArcFace on unseen Sample B).",
                physical_limits: "A single frontal embedding starts drifting past ~30° yaw or steep pitch because the network never saw a side profile, and 256px sits below the Nyquist limit for 250–500 µm pores.",
                upgrade_hint: "Load 4+ head angles—or lift 1 photo into 7 views via FaceLift 3DGS—in 3D PoseBank to lock side poses.",
                recommended_tab: StudioTab::Live,
            },
            Self::PoseBank3D => ModeSpec {
                short_label: "3D PoseBank",
                title: "Multi-Angle 3D PoseBank (Anchor-Locked RBF)",
                badge: "5–7 Views · 0.01 ms",
                inputs_required: "5+ multi-angle photos (or 1 photo lifted to 7 views via FaceLift 3DGS)",
                latency_note: "0.01 ms/frame embedding mix · 21.7 ms Natural / 112.6 ms High",
                best_for: "Eliminating identity drift across left/right head turns and chin tilt without waiting for retraining",
                pipeline_stages: &[
                    "SCRFD 5-pt Pose",
                    "Quality Gate cos>=0.48",
                    "Gaussian RBF σ=0.35",
                    "65/35 Anchor Mix",
                    "HyperSwap ∥ BiSeNet",
                    "Laplacian Composite",
                ],
                core_principle: "A flat frontal photo cannot tell a generator what your jawline looks like at 45° yaw. PoseBank maps loaded views onto a (Yaw, Pitch) plane, gates noisy angles by anchor cosine similarity, blends neighbors via Gaussian RBF (σ = 0.35), and locks 65% primary anchor + 35% pose bank (L2-normalized) in 0.01 ms/frame. FaceLift 3DGS lifts even 1 frontal photo into 7 views in 5.5 s on H100.",
                measured_benchmark: "M3 Max measured: Lifts Sample A Natural frontal score to 94.3 / 100 (87.1% ViT) at 21.7 ms live speed. On Sample C, 1-photo FaceLift 7-view PoseBank matches manually shot banks at 95.6 / 96.6.",
                physical_limits: "Locks 3D facial proportions across head turns immediately, but swapping embeddings alone cannot teach frozen generator weights subject-specific iris hue or eyelid crease geometry.",
                upgrade_hint: "Need calibrated iris pigment and minimal eyelid halo under harsh directional lighting? Switch to Fine-Tuned Studio (v10.4).",
                recommended_tab: StudioTab::PoseBank,
            },
            Self::PersonaStudio => ModeSpec {
                short_label: "Fine-Tuned",
                title: "Fine-Tuned Studio (v10.4 + 5-View + High)",
                badge: "FT v10.4 + 512px",
                inputs_required: "Fine-tuned HyperSwap v10.4 checkpoint + 5-view PoseBank + Capture sweep",
                latency_note: "112.6 ms (High + GFPGAN 512 default) · 21.7 ms (Natural 30 FPS live)",
                best_for: "Studying fine-tuned color accuracy, eyelid shading, iris consistency, and repeatable research demos",
                pipeline_stages: &[
                    "12-Sector Sweep",
                    "Ephemeral H100 FT",
                    "5-View PoseBank",
                    "FT v10.4 CoreML",
                    "Neck/Ear Lab Match",
                    "GFPGAN 1.4 512px",
                    "OBS Virtual Cam",
                ],
                core_principle: "Designed for studying fine-tuned consistency under harsh directional lighting and high-resolution inspection. Combines a 5-view PoseBank with a HyperSwap 1c checkpoint fine-tuned strictly on real camera frames (zero synthetic PatchGAN poisoning), finished with upper-neck/ear CIE Lab matching, 68% craniofacial warp, and optional GFPGAN 1.4 512px restoration (55% blend). Streaming SHA-256 caching auto-recompiles updated CoreML weights.",
                measured_benchmark: "M3 Max measured: 5-View FT High scores 88.0 mean (93.3 frontal, 93.5 pitch, 4/4 PASS); 1-Shot FT High scores 88.4 mean (93.0 frontal, 4/4 PASS). Eliminates EYELID_HALO and compresses signed iris Lab (-b*) drift from -10.3 to -3.1.",
                physical_limits: "Requires a 12-sector capture sweep plus an ephemeral cloud GPU fine-tune per reference subject; leaving GFPGAN 512 on caps live webcam speed to ~9 FPS unless you toggle Inspector Preset to Natural.",
                upgrade_hint: "Toggle Inspector Preset → Natural for locked 30 FPS Virtual Cam, or High for crisp 512px portrait detail.",
                recommended_tab: StudioTab::Live,
            },
        }
    }
}

/// Educational principle specification for each of the 6 steps in the Defensive KYC v2 flow.
/// All formulas and thresholds are verified directly against verify_suite/verifier.py and kyc_worker.py.
#[derive(Clone, Copy, Debug)]
pub struct KycStepPrinciple {
    pub step_index: usize,
    pub short_name: &'static str,
    pub title: &'static str,
    pub standard: &'static str,
    pub mechanism: &'static str,
    pub formula_or_signal: &'static str,
    pub attack_blocked: &'static str,
    pub thresholds: &'static str,
}

pub fn kyc_step_principle(step_idx: usize) -> KycStepPrinciple {
    match step_idx {
        0 => KycStepPrinciple {
            step_index: 0,
            short_name: "1. Center & FIQA",
            title: "Baseline Framing & ISO/IEC 29794-5 Face Image Quality (FIQA)",
            standard: "ISO/IEC 29794-5 · BSI OFIQ",
            mechanism: "Before any security test can be trusted, the camera needs an honest baseline—otherwise dark lighting or motion blur can hide synthetic seams. This step captures a neutral frontal anchor and audits CIE luminance, cheek shadow symmetry, specular glare, Laplacian focus, open eyes (EAR), closed neutral mouth (MAR), and face occlusions.",
            formula_or_signal: "CIE L* ∈ [26, 86] (0–100 scale) · Cheek |ΔL*| <= 16.0 · Glare <= 5.5% (L*>95 or RGB>=250) · Focus >= 22 · EAR >= 0.13 · MAR <= 0.38",
            attack_blocked: "Dark concealment, intentional motion blur or blown-out glare masking synthetic borders, sunglasses/masks, and distorted expressions.",
            thresholds: "FIQA >= 80 with < 2 flags PASS · 55–79 (or >= 2 flags) REVIEW · < 55 FAIL.",
        },
        1 => KycStepPrinciple {
            step_index: 1,
            short_name: "2. 3D Zoom",
            title: "Active 3D Proximity & Pinhole Perspective Depth",
            standard: "ISO/IEC 30107-3 Level 2b · Active Geometry",
            mechanism: "Hold a printed photo or phone screen closer to a lens and the whole face scales evenly like a flat poster. Lean a real 3D head closer and perspective foreshortening kicks in: because your nose sits closer to the glass than your ears, nose width swells faster than cheek width.",
            formula_or_signal: "Scale growth >= +8% (live prompt +18%) AND Δ(nose_w / cheek_w) >= 0.008; 1k3d68 nose Z-relief logged as 3D depth telemetry",
            attack_blocked: "Flat 2D photo printouts, phone/tablet screen replays, and 2D affine-zoomed video injections.",
            thresholds: "scale_change >= +8% (full score at +16%) AND persp_delta >= 0.008 (full at 0.022) PASS; flat zoom (< 0.004) FAIL.",
        },
        2 => KycStepPrinciple {
            step_index: 2,
            short_name: "3. Random Poses",
            title: "Server-Verified Randomized 4-Sector Pose Challenge",
            standard: "ISO/IEC 30107-3 L2d · Anti-Replay Challenge",
            mechanism: "A pre-recorded video loop can easily nod on a fixed script—and a weak 1-shot swap often looks convincing straight-on before collapsing in profile. Each session shuffles [Left, Right, Up, Down] via Fisher-Yates, stamps monotonic capture times, and scores ArcFace, AdaFace, and ViT on every angle—judging by the worst pose, not just a flattering frontal mean.",
            formula_or_signal: "Exact shuffled order + monotonic t_i < t_{i+1} + |yaw| >= 9° · |pitch| >= 3° · Left↔Right yaw span >= 18° · max(dt) >= 120 ms",
            attack_blocked: "Pre-recorded looping face videos, scripted fixed-order replays, and single-angle face swaps that break under yaw or pitch.",
            thresholds: "4/4 sectors in issued order + yaw span >= 18° + worst-pose identity >= 0.45 ArcFace / 0.40 AdaFace (PASS >= 0.62 / 0.56).",
        },
        3 => KycStepPrinciple {
            step_index: 3,
            short_name: "4. 3D Flash",
            title: "Randomized 5-Color 3D Lambertian Reflectance Flash",
            standard: "NDSS 2018 · Active Photometric Liveness (L2a)",
            mechanism: "A pre-recorded video cannot guess what color your screen will flash half a second from now—and a flat display bounces light back uniformly. Flashing an unpredictable 5-color RGB sequence lets us verify both synchronized color bounce on skin and uneven 3D Lambertian shading across curved forehead, nose, and cheek planes.",
            formula_or_signal: "ΔI_c = ΔE_c · R_c · max(n·l, 0) · Pearson r(screen_RGB, Δface_RGB) + spatial coefficient of variation CV = std(||ΔI||) / mean(||ΔI||)",
            attack_blocked: "Pre-recorded virtual-camera video injection, flat monitor replays, and rigid masks lacking curved 3D shading falloff.",
            thresholds: "Reflected ||ΔI|| >= 1.5, r >= 0.45, and 3D spatial CV >= 0.22 PASS (0.14–0.22 REVIEW if r >= 0.70; < 0.14 FAIL).",
        },
        4 => KycStepPrinciple {
            step_index: 4,
            short_name: "5. 9-Algo Analyze",
            title: "Multi-Layer Forensic, Sensor IAD & Biological Signal Scoring",
            standard: "CEN/TS 18099 IAD · CVPR-24 NPR · IEEE TBME POS-rPPG",
            mechanism: "Instead of trusting one deepfake model, the warm local worker interrogates the capture sequentially across nine independent checks (~2.4–3.6 s): sensor cadence and virtual-cam metadata (IAD), dual-scale MiniFASNetV2 PAD (2.7× + 4.0×), radial-detrended 2D FFT screen moiré, calibrated ViT plus CVPR-24 2×2 pixel-seam NPR (face vs. real neck skin), dual ArcFace + AdaFace, FISWG eye/jaw/neck color transitions, and optional POS-rPPG cardiac pulse.",
            formula_or_signal: "Moiré radial FFT peak z · NPR = median(|I - up2(down2(I))|)_face / neck · POS-rPPG s1=G-B, s2=G+B-2R (0.75–3.2 Hz, Hann SNR >= 1.5 dB)",
            attack_blocked: "LCD/OLED moiré grids (z > 9.5), GAN/diffusion upsampling seams (ViT + NPR mismatch), blended neck halos (ΔLab), and zero-diff frame loops.",
            thresholds: "PAD >= 78% PASS (<55% FAIL) · Moiré flag > 9.5 (real cams 4.0–6.5) · ViT >= 58% (<35% FAIL) · NPR [0.32, 3.5] · ID FAIL < 0.48 AF / 0.42 Ada.",
        },
        _ => KycStepPrinciple {
            step_index: 5,
            short_name: "6. Verdict",
            title: "Defense-in-Depth Risk-Tiered Verdict & Dynamic Policy",
            standard: "Multi-Gate Defense-in-Depth · 3-Tier Risk Policy",
            mechanism: "Defensive evaluation should never hinge on a single brittle threshold that is easy to saturate. Raw gate scores sum to 105 pts in Full Guided Detection (77 pts in Static Photo when active checks are skipped), normalize dynamically to 100, enforce hard vetoes for stream injection, screen spoof, deepfake, or replay order mismatch, and check a local SQLite 5-minute velocity log.",
            formula_or_signal: "Score = clamp(sum(gate_i) / raw_max × 100, 0, 100) + hard vetoes + SQLite 1:N dedupe & 5-min velocity → LOW / MEDIUM / HIGH",
            attack_blocked: "Single-metric blind spots (high 1:1 ArcFace similarity despite failing flash reflectance or screen moiré) and automated multi-session replay bursts.",
            thresholds: "LOW (>= 76, 0 flags → PASS) · MEDIUM (60–75.9 or soft flag → REVIEW) · HIGH (< 60 or hard veto → FAIL).",
        },
    }
}

/// Concise 1-line educational principle shown on each of the 9 Verdict Gate cards when Learn Mode is ON.
pub fn kyc_gate_principle(gate_id: &str) -> &'static str {
    match gate_id {
        "identity" => "Principle: Dual 512-D identity match (ArcFace + quality-adaptive AdaFace) scored on both mean and worst head pose.",
        "fiqa" => "Principle: ISO 29794-5 / BSI OFIQ blocks dark, blurry, glared, or occluded frames that could hide synthetic seams.",
        "pad" => "Principle: Dual-scale MiniFASNetV2 (2.7×/4.0×) plus 2D FFT catches printed photos and screen pixel-grid moiré (z > 9.5).",
        "deepfake" => "Principle: Calibrated ViT plus CVPR-24 2×2 pixel-neighbor ratios expose generator upsampling against real neck skin.",
        "zoom_3d" => "Principle: Near a webcam lens, a real 3D nose swells faster than the cheeks; flat screens and prints scale uniformly.",
        "flash" => "Principle: NDSS 2018 unpredictable 5-color RGB flashes defeat pre-recorded replays and prove curved 3D skin bounce.",
        "challenge" => "Principle: Fresh Fisher-Yates pose order plus monotonic capture timestamps detect pre-recorded video loops.",
        "demographics" => "Principle: Flags synthetic over-smoothing by cross-checking apparent age and gender consistency between reference and probe frames.",
        "ocular_skin" => "Principle: FISWG audit catches mismatched iris Lab hue, dark eyelid halos (Δb*), and jaw-to-neck color seams.",
        "iad" => "Principle: CEN/TS 18099 sensor forensics catch virtual cameras, zero-diff looped frames, and unnatural frame cadence.",
        _ => "Principle: Multi-signal biometric defense-in-depth gate.",
    }
}

/// Upfront provenance citation shown in the Sources & Evidence Ledger before any technical claim.
#[derive(Clone, Copy, Debug)]
pub struct ProvenanceSource {
    pub tag: &'static str,
    pub citation: &'static str,
    pub scope: &'static str,
}

pub const PROVENANCE_SOURCES: [ProvenanceSource; 5] = [
    ProvenanceSource {
        tag: "Architecture Decisions",
        citation: ".okf/decisions/001–004 · .okf/architecture.md",
        scope: "Why local Rust+Metal+CoreML, REAL_POOL purge, v10.4 3D arena (E1–E8), 786/786 WebKit profiler trace & GPUI rewrite",
    },
    ProvenanceSource {
        tag: "15-Agent EN+ZH Research",
        citation: "research/261205-non-plastic-relighting-finetune/report.md",
        scope: "100+ verified sources: Nyquist pore physics, Blau-Michaeli variance, IC-Light failure, DreamID/FFL/DeBaT/DINOv2 & ZH dfldata.cc craft",
    },
    ProvenanceSource {
        tag: "Measured Benchmarks",
        citation: "research/261206-one-shot-modes-benchmark.md · scripts/bench_one_shot_modes.py",
        scope: "Apple M3 Max · dist/Silicon-Face.app ARM64 (1440×960 bench 21.42 ms; 28-run 1-shot vs PoseBank matrix)",
    },
    ProvenanceSource {
        tag: "Anti-Deepfake Lab",
        citation: "verify_suite/verifier.py · verify_suite/run_self_tests.py (22/22 PASS)",
        scope: "Exact 9-gate thresholds, weights (28/8/14/12/10/10/8/5/10 → 100), and 22/22 E2E forensic self-tests (T01–T22)",
    },
    ProvenanceSource {
        tag: "Standards & Papers",
        citation: "ISO 30107-3 · ISO 29794-5 (BSI OFIQ) · CEN/TS 18099 · NDSS 2018 · CVPR 2024 (NPR) · IEEE TBME 2017 (POS-rPPG)",
        scope: "Multi-layer biometric defense-in-depth, PubMed 38948607, arXiv:2504.14509/2012.12821/2609.38170/2610.37503, FaceLift 3DGS, Zed GPUI",
    },
];

/// Chronological research chronicle explaining why each major technical bet was made,
/// what our EN+ZH literature sweeps and local experiments discovered, and what broke.
#[derive(Clone, Copy, Debug)]
pub struct ResearchAct {
    pub index: usize,
    pub code: &'static str,
    pub short_title: &'static str,
    pub delta_badge: &'static str,
    pub title: &'static str,
    pub source_ref: &'static str,
    pub starting_question: &'static str,
    pub what_broke: &'static str,
    pub engineering_pivot: &'static str,
    pub verified_outcome: &'static str,
}

pub const RESEARCH_ACTS: [ResearchAct; 5] = [
    ResearchAct {
        index: 0,
        code: "ACT 01",
        short_title: "Zero Cloud, Zero Python",
        delta_badge: "30+ FPS Local",
        title: "Leaving Python, Cloud GPUs & Diffusion Swappers Behind for ARM64 Rust",
        source_ref: "Extracted from .okf/decisions/001 + research/261205-non-plastic-relighting-finetune/report.md",
        starting_question: "Can an everyday MacBook run real-time face swapping completely offline—zero cloud GPUs, zero subscription bill, and zero camera frames ever leaving the device?",
        what_broke: "Our web and repo survey eliminated every mainstream alternative immediately: 1-step diffusion swappers were ~10× too slow for a 33.3 ms frame budget (ALADDIN takes 292 ms on an H100; DreamID takes 600 ms on an A100, arXiv:2610.37503), DeepFaceLive lacked Apple M-series support (GitHub #136), DeepFaceLab_MacOS crashed on TF-Metal Conv2D init (#134), and Python/PyTorch wrappers burned milliseconds on GIL contention and 6-socket localhost MJPEG stalls.",
        engineering_pivot: "Built the live capture, alignment, static-shape FP16 CoreML inference (avoiding CoreML INT8 CPU fallback and the D=2048 ANE DMA 62% cliff documented by eiln.github.io), and Metal shaders directly in compiled ARM64 Rust—isolating heavy forensic models in an optional lazy-spawned Anti-Deepfake worker (verify_suite/).",
        verified_outcome: "Locked a single-machine local pipeline above 30 FPS on Apple Silicon with zero cloud calls, lock-free CachedPipeMeta telemetry, and full offline privacy.",
    },
    ResearchAct {
        index: 1,
        code: "ACT 02",
        short_title: "The Poisoned Skin Pool",
        delta_badge: "lidDB -55%",
        title: "15 EN+ZH Research Agents, Nyquist Pore Physics & Purging Our Own Poisoned Discriminator",
        source_ref: "Extracted from .okf/decisions/002–003 + research/261205-non-plastic-relighting-finetune/report.md (100+ sources)",
        starting_question: "Why did our v9 checkpoints pass internal checks yet turn waxy under bright directional light and leave dark eyelid halos (lidDB 1.79–2.00)?",
        what_broke: "A 15-agent EN+ZH research sweep (100+ papers, GitHub repos, and Chinese dfldata.cc practitioner threads) plus code audit uncovered six root causes: (1) mixing Gemini AI images and ~50% stock waxy HyperSwap (U_FROZEN) into PatchGAN REAL_POOL taught the discriminator plastic skin; (2) regressing cheek HF to U_FROZEN triggered Blau & Michaeli's -3.01 dB conditional-mean blur; (3) backpropagating df2_realism_hinge_loss Goodharted our own ViT judge while a 1.45× crop falsely flagged real humans ~45%; (4) asymmetric jitter on x-only plus static studio (a*,b*) taught lighting blindness; (5) frozen high-res layers.6/7 3×3 convs starved cheek pores; and (6) physical Nyquist analysis (PubMed 38948607, MJMHS 22.s6.7) proved 250–500 µm pores span only 0.33–0.91 px at 256px (strictly sub-Nyquist).",
        engineering_pivot: "Purged REAL_POOL to 100% real camera crops, deleted df2_realism_hinge_loss so Deep-Fake-Detector-v2 stayed 100% held-out, calibrated ViT to avg(1.15×, 1.25×), and implemented the exact literature-backed v10 stack: DreamID reverse-swap triplets (arXiv:2504.14509), Focal Frequency Loss (α=1.0, p=4, arXiv:2012.12821), DeBaT Haar-DWT HF decoupling (arXiv:2509.05441), native-res frozen DINOv2 adversarial critic (shifting power slope α: 2.59 → 2.24 vs real 2.19, arXiv:2609.38170), SwitchLight/POLAR bright-skin weighting (L*>62), GFPGAN grayscale ArcFace ID, ZH dfldata.cc Stage-1 warmup + Stage-2 layers.6/7 unfreeze with EMP=False, and Metal v2 full-res grain + 28% CMOS chroma-speckle parity.",
        verified_outcome: "On held-out bright 1080p tests, Sample A v10.2 cut luminance error L_mae by 43% (2.24) and lidDB by 39% (1.10) at 88.6% honest held-out ViT authenticity. Sample C v10.2 cut lidDB by 55% (2.00 → 0.90) at 81.2% honest held-out ViT authenticity.",
    },
    ResearchAct {
        index: 2,
        code: "ACT 03",
        short_title: "The 4-Way H100 Race",
        delta_badge: "Jaw -55%",
        title: "Racing Four Rival Architectures (Dir A–D), E1–E8 Ablations & FaceLift 3DGS",
        source_ref: "Extracted from .okf/decisions/003 (v10.3–v10.4 Arena)",
        starting_question: "Should we replace 256px HyperSwap with a custom 384px per-pair network (Dir B), intrinsic de-lighting (Dir C), baked 1024px UV pore maps (Dir D), or 3D-supervised curriculum fine-tuning (Dir A)?",
        what_broke: "Racing all four head-to-head on Modal H100 killed our favorite assumptions. Our 384px per-pair network (PairNet-384) ran fast at 31.6 FPS with 0.889 ArcFace identity—yet lost the Anti-Deepfake audit at 83.15 (REVIEW), over-smoothing skin texture and shifting estimated age by ~10 years because 112 frames from random weights could not reinvent a pretrained age and iris prior. Meanwhile, aggressive 3D normal loss (E2) triggered a +16.7 skin-tone gap and aggressive UV loss (E3) dropped DF2 authenticity from 88.9% to 87.7%.",
        engineering_pivot: "Promoted v10.4 (Dir A): a synthetic-to-real DreamID-V curriculum paired with continuous 3D PoseBank embedding alignment and gentle 0.25× 3D flash and reference-UV supervision. Validated weijielyu/FaceLift 3DGS (eval_facelift_3dgs.py, 5.5 s on H100) to lift any single frontal photo into 7 view-consistent PoseBank angles.",
        verified_outcome: "Added 0.00 ms of inference latency while cutting Sample A bright jaw error by 55% (0.098 → 0.044) and lifting its bright score from 88.3 to 90.3. Sample C hit 95.7 normal / 96.4 bright, and 1-photo FaceLift matched manually shot multi-angle banks (95.6 / 96.6).",
    },
    ResearchAct {
        index: 3,
        code: "ACT 04",
        short_title: "786/786 in WebKit",
        delta_badge: "95.7→0.1% CPU",
        title: "Zero Lines of JavaScript on the Stack—Why We Deleted WKWebView for Metal GPUI",
        source_ref: "Extracted from .okf/decisions/004-native-rust-gpui-studio-and-engine-optimizations.md",
        starting_question: "We stripped out every JavaScript MutationObserver and requestAnimationFrame loop in our React/Astryx desktop shell—so why was the app still freezing solid at 95.7% CPU on macOS 26?",
        what_broke: "Attaching macOS's native sample profiler to the frozen WebKit.WebContent process revealed the twist: zero lines of our JavaScript were running. All 786 out of 786 stack samples were trapped inside Apple's native C++ style resolver (WebKit::RemoteLayerTreeDrawingArea -> Document::resolveStyle -> SelectorFilter::pushParent). Wrapping a GPU studio inside a browser DOM was an unfixable operational liability.",
        engineering_pivot: "Deleted WKWebView from desktop mode and rewrote the entire Studio natively in Rust on gpui-kit (Zed's Apple Metal GPUI) calling Arc<AppState> directly in-process. Built zero-copy DirectFrameSlot (Accelerate vImage RGB→BGRA), enforced window.drop_image O(1) VRAM cleanup on every frame, and bypassed JPEG encoding whenever HTTP viewers = 0.",
        verified_outcome: "Idle CPU dropped from 95.7% frozen to 0.0–0.3% with 0 WebKit processes, and the whole Studio shrank into a single 17 MB ARM64 binary inside a 48 MB signed .app bundle.",
    },
    ResearchAct {
        index: 4,
        code: "ACT 05",
        short_title: "21.4 ms & Honest Proof",
        delta_badge: "21.42 ms · 22/22",
        title: "Squeezing Non-CoreML Overhead by 38%—Then Measuring Ourselves Against 9 Anti-Deepfake Gates",
        source_ref: "Extracted from .okf/decisions/004 + verify_suite/verifier.py + research/261206-one-shot-modes-benchmark.md",
        starting_question: "With CoreML setting a ~14.3 ms neural floor, where were the other 11.7 ms going—and how far can pure 1-shot really go when tested against a real multi-layer biometric defense?",
        what_broke: "Profiling our 1440×960 benchmark (25.99 ms) caught 4.92 MB/frame of wasted CPU SCRFD allocations, 4 full-frame GPU memcpys, scalar powf(2.4) gamma loops, and a cache-thrashing 19-way BiSeNet argmax. Meanwhile, our initial 3-step fixed-order liveness check could not detect pre-recorded loops, flat 2D zooms, screen moiré, or GAN seam residuals.",
        engineering_pivot: "Shipped single-upload Metal + GPU SCRFD letterboxing (-25.9%), a 4.0× faster NEON/LUT/separable Mask+Lab pass (3.01 → 0.76 ms), and fat-LTO native ARM64 codegen (21.42 ms / 46.7 FPS). Researched ISO 30107-3, ISO 29794-5 (BSI OFIQ), CEN/TS 18099, NDSS 2018, and CVPR-24 NPR to ship a strictly local 9-gate forensic verifier (22/22 E2E) and run a 28-output 1-shot matrix.",
        verified_outcome: "Proved 1-shot works out of the box (0.817 ArcFace on unseen Sample B; 4/4 angle PASS on Sample A with GFPGAN 512) while uncovering the exact Sharpness Paradox: GFPGAN 1.4's StyleGAN2 prior drops ViT authenticity by 5.2 to 9.3 percentage points (up to 20.2 pts on unseen frontal faces).",
    },
];

/// Compact comparative ledger of external & internal approaches surveyed, benchmarked, and explicitly NOT shipped.
#[derive(Clone, Copy, Debug)]
pub struct RejectedPath {
    pub approach: &'static str,
    pub measured_evidence: &'static str,
    pub chosen_instead: &'static str,
    pub source_ref: &'static str,
}

pub const REJECTED_PATHS: [RejectedPath; 5] = [
    RejectedPath {
        approach: "1-Step Diffusion Swappers (ALADDIN, DreamID)",
        measured_evidence: "292 ms on H100 / 600 ms on A100 (~10× slower than 33.3 ms M3 Max live budget)",
        chosen_instead: "FP16 static-shape CoreML HyperSwap 1c + Metal shaders (21.42 ms / 46.7 FPS)",
        source_ref: "arXiv:2610.37503 · Report §3.3",
    },
    RejectedPath {
        approach: "Raw IC-Light RGB Relighting Supervision",
        measured_evidence: "PSNR 7.83 / LPIPS 0.550 on LYF-Val; SD1.5 4-ch VAE blurs pores & shifts eyelid color (#42, #109)",
        chosen_instead: "DreamID reverse-swap triplets + symmetric linear-RGB relighting on 100% real GT",
        source_ref: "FiLitDiff arXiv:2602.04300",
    },
    RejectedPath {
        approach: "Differentiable df2_realism_hinge_loss",
        measured_evidence: "Goodharted our own ViT judge (68.9% → 80.7%) while real bright-light skin stayed waxy",
        chosen_instead: "100% held-out DF2 + frozen 252px DINOv2 adversarial critic (α: 2.59 → 2.24)",
        source_ref: "Decision 003 · arXiv:2609.38170",
    },
    RejectedPath {
        approach: "From-Scratch PairNet-384 Per-Pair DFM (Dir B)",
        measured_evidence: "31.6 FPS & 0.889 AF, yet 83.15 REVIEW—shifted estimated age ~10y via over-smoothing (no pretrained prior)",
        chosen_instead: "v10.4 curriculum + gentle 3D PoseBank (90.3 bright Sample A, 96.4 bright Sample C, 0.00 ms cost)",
        source_ref: "Decision 003 (Dir B)",
    },
    RejectedPath {
        approach: "WKWebView + React/Astryx Desktop Shell",
        measured_evidence: "786/786 macOS sample traces stuck in C++ Style::TreeResolver at 95.7% CPU (0 JS on stack)",
        chosen_instead: "100% Native Rust + Apple Metal gpui-kit (0.0–0.3% idle CPU, 17 MB binary)",
        source_ref: "Decision 004",
    },
];

/// Interactive stage card for the Engine & Rust/Metal chapter of the Learn tab.
#[derive(Clone, Copy, Debug)]
pub struct PipelineStageDoc {
    pub index: usize,
    pub short_code: &'static str,
    pub name: &'static str,
    pub runtime: &'static str,
    pub latency_ms: &'static str,
    pub io_shape: &'static str,
    pub summary: &'static str,
    pub deep_dive: &'static str,
}

pub const ENGINE_PIPELINE_STAGES: [PipelineStageDoc; 8] = [
    PipelineStageDoc {
        index: 0,
        short_code: "01 vImage",
        name: "Camera & vImage SIMD",
        runtime: "AVFoundation + Accelerate",
        latency_ms: "0.08 ms",
        io_shape: "1280×720 BGRA → RGB24 (double-buffered)",
        summary: "Lock-free double-buffered AVFoundation delegate converts camera BGRA to RGB via ARM64 NEON vImage SIMD.",
        deep_dive: "Replaces scalar CPU pixel loops with Accelerate vImageConvert_BGRA8888toRGB888 (ARM64 NEON vector instructions) in native/apple_bridge.mm. Zero per-frame heap allocation; newest frame swaps atomically into the live slot.",
    },
    PipelineStageDoc {
        index: 1,
        short_code: "02 SCRFD",
        name: "Single Metal Upload & GPU SCRFD",
        runtime: "Metal Compute + CoreML",
        latency_ms: "4.90 ms",
        io_shape: "Frame → 1×3×640×640 FP32 NCHW → 5 landmarks",
        summary: "Uploads the source frame into Apple Silicon unified memory once; a Metal compute shader builds the letterboxed SCRFD tensor in-place.",
        deep_dive: "Eliminates 4.92 MB/frame CPU letterbox allocations and 4 redundant CPU→GPU copies. SCRFD det_10g dropped from 6.61 ms to 4.90 ms (-25.9%). Detected 5-pt landmarks feed both One-Euro stabilization and PoseBank.",
    },
    PipelineStageDoc {
        index: 2,
        short_code: "03 Warp",
        name: "Fused Dual 256 + 512 Metal Warp",
        runtime: "Metal Compute (shaders.metal)",
        latency_ms: "0.81 ms",
        io_shape: "Uploaded Frame → 256px swap + 512px BiSeNet crops",
        summary: "Single Metal dispatch warps the uploaded frame into both the 256px swapper crop and 512px BiSeNet semantic crop simultaneously.",
        deep_dive: "Applies Umeyama 5-point similarity alignment plus optional craniofacial shape warp (cranio_shape_warp_uploaded), cutting Metal alignment latency by 55% (~1.80 ms → 0.81 ms).",
    },
    PipelineStageDoc {
        index: 3,
        short_code: "04 PoseBank",
        name: "Anchor-Locked PoseBank RBF",
        runtime: "Rust SIMD (src/pose_bank.rs)",
        latency_ms: "0.01 ms",
        io_shape: "SCRFD 5-pt Pose + N×512-D → 1×512-D → HyperSwap",
        summary: "Reads live (Yaw, Pitch) straight from SCRFD landmarks and feeds an angle-matched 512-D identity vector into HyperSwap.",
        deep_dive: "Gates reference views by anchor cosine similarity (cos >= 0.48), mixes neighbors via Gaussian RBF (σ = 0.35), blends 65% primary anchor + 35% pose bank (L2-normalized), and applies FaceFusion balance_source_embedding (id_weight).",
    },
    PipelineStageDoc {
        index: 4,
        short_code: "05 CoreML ∥",
        name: "Parallel HyperSwap (GPU) ∥ BiSeNet (ANE)",
        runtime: "ONNX Runtime CoreML FP16",
        latency_ms: "14.34 ms",
        io_shape: "256px + 512-D (GPU) ∥ 512px (ANE) → Swap + 19-cls",
        summary: "Runs HyperSwap 1c on Apple GPU concurrently with BiSeNet-R18 19-class semantic parsing on the Neural Engine (ANE).",
        deep_dive: "Uses static-shape FP16 CoreML (avoiding INT8 CPU fallback and the D=2048 ANE DMA 62% cliff), class-outer row-major BiSeNet argmax (zero 19-way cache thrashing), cached ORT input names, and full-file SHA-256 cache invalidation.",
    },
    PipelineStageDoc {
        index: 5,
        short_code: "06 NEON Lab",
        name: "NEON Mask, Separable Dilation & CIE Lab",
        runtime: "Rust NEON + std::thread::scope",
        latency_ms: "0.76 ms",
        io_shape: "19-cls mask → Soft alpha + Lab skin/neck stats",
        summary: "Builds hair/glasses-preserving occlusion masks and matches CIE Lab skin/neck/ear color statistics 4.0× faster than baseline.",
        deep_dive: "1025-entry srgb_to_linear LUT eliminates per-pixel powf(2.4); bit-exact separable 1D 5-tap hair/hat dilation cuts O(k²N) to O(2kN) (25 → 10 ops/px); row-major NEON blur + parallel std::thread::scope cut 3.01 ms → 0.76 ms.",
    },
    PipelineStageDoc {
        index: 6,
        short_code: "07 Metal Pyr",
        name: "4-Level Metal Laplacian Pyramid + GFPGAN",
        runtime: "Metal Compute (+ optional CoreML 512)",
        latency_ms: "0.61 ms (+90 ms High)",
        io_shape: "256/512 crop → ROI-only composited output",
        summary: "Blends low-frequency illumination smoothly while injecting 28% CMOS chroma-speckle grain parity, writing back only the face ROI.",
        deep_dive: "Metal 4-level Laplacian pyramid + upper-neck/ear harmonization runs 2.6× faster (~1.60 ms → 0.61 ms, -61.9%). In High mode, GFPGAN 1.4 restores 512px detail before blending at 55%.",
    },
    PipelineStageDoc {
        index: 7,
        short_code: "08 GPUI/VCam",
        name: "Zero-Copy Metal GPUI & OBS Virtual Cam",
        runtime: "gpui-kit Metal + CoreMediaIO",
        latency_ms: "0.08 ms",
        io_shape: "RGB24 → vImage BGRA Arc<RenderImage> + 720p UYVY",
        summary: "Publishes frames directly in-process to Zed GPUI's Metal renderer with zero WKWebView and zero idle JPEG encoding.",
        deep_dive: "Every live frame replacement calls window.drop_image(old) for O(1) GPU sprite-atlas VRAM forever. A dedicated 1-slot worker isolates CoreMediaIO OBS Virtual Camera 720p UYVY output so consumer stalls never block rendering.",
    },
];

/// Before-vs-After Rust & Apple Silicon engineering case study items for Chapter 3.
#[derive(Clone, Copy, Debug)]
pub struct OptimizationCase {
    pub title: &'static str,
    pub category: &'static str,
    pub before_metric: &'static str,
    pub after_metric: &'static str,
    pub speedup_badge: &'static str,
    pub before_ratio: f32,
    pub after_ratio: f32,
    pub problem: &'static str,
    pub rust_solution: &'static str,
    pub file_ref: &'static str,
}

pub const RUST_OPTIMIZATIONS: [OptimizationCase; 6] = [
    OptimizationCase {
        title: "WKWebView Freeze → 100% Native Rust + Metal GPUI",
        category: "Desktop UI Architecture",
        before_metric: "95.7% CPU frozen · 1+ WebKit procs",
        after_metric: "0.0–0.3% idle CPU · 0 WebKit procs",
        speedup_badge: "Zero Freeze · 17 MB Bin",
        before_ratio: 0.96,
        after_ratio: 0.03,
        problem: "On macOS 26, WKWebView hit an infinite native C++ Style::TreeResolver loop (786/786 profiler samples, 0 JS on stack) while localhost MJPEG burned CPU every frame.",
        rust_solution: "Rewrote the Studio natively in Rust on gpui-kit calling Arc<AppState> in-process, with zero-copy vImage DirectFrameSlot, window.drop_image O(1) VRAM hygiene, and zero JPEG encoding when HTTP viewers = 0.",
        file_ref: "src/gui/mod.rs · src/server.rs",
    },
    OptimizationCase {
        title: "Single-Upload Metal + GPU SCRFD Letterbox",
        category: "Unified Memory & GPU Compute",
        before_metric: "6.61 ms SCRFD · 4.92 MB/frame alloc",
        after_metric: "4.90 ms SCRFD · 0 CPU alloc",
        speedup_badge: "-25.9% Latency",
        before_ratio: 0.85,
        after_ratio: 0.63,
        problem: "CPU letterboxing allocated 4.92 MB/frame, performed up to 4 full-frame CPU→GPU copies, and read back the entire 1440×960 canvas.",
        rust_solution: "Uploaded each frame once via sf_metal_upload_frame into unified memory, ran scrfd_letterbox_nchw on Metal into a pre-allocated buffer, and switched compositing to ROI-only readback.",
        file_ref: "native/shaders.metal · src/pipeline.rs",
    },
    OptimizationCase {
        title: "NEON Row-Major Blur + Separable Dilation + sRGB LUT",
        category: "Rust CPU & Cache Locality",
        before_metric: "3.01 ms Mask + Lab",
        after_metric: "0.76 ms Mask + Lab",
        speedup_badge: "4.0× Faster",
        before_ratio: 0.90,
        after_ratio: 0.23,
        problem: "Per-pixel powf(2.4), column-strided Gaussian blur cache misses, and 2D 5×5 hair dilation (25 ops/px) burned >3 ms/frame on CPU.",
        rust_solution: "Added a 1025-entry srgb_to_linear LUT, bit-exact separable 1D 5-tap hair dilation O(2kN) (10 ops/px), row-major ARM64 NEON blur, and parallel mask blurs via std::thread::scope.",
        file_ref: "src/color_blend.rs",
    },
    OptimizationCase {
        title: "Fused Dual 256/512 Warp + 4-Level Laplacian Pyramid",
        category: "Metal Shaders",
        before_metric: "~3.40 ms Warp + Composite",
        after_metric: "1.42 ms Warp + Composite",
        speedup_badge: "2.4× Faster",
        before_ratio: 0.82,
        after_ratio: 0.34,
        problem: "Separate alignment passes for 256px swapper and 512px BiSeNet duplicated bilinear sampling and memory round-trips before blending.",
        rust_solution: "Fused dual 256+512 affine warps into sf_metal_warp_dual_nchw_uploaded reading the uploaded frame, followed by a 4-level Metal Laplacian pyramid and neck/ear Lab harmonization shader.",
        file_ref: "native/shaders.metal · native/apple_bridge.mm",
    },
    OptimizationCase {
        title: "Parallel CoreML GPU ∥ ANE + Class-Outer Argmax",
        category: "Apple Silicon Neural Roofline",
        before_metric: "Pixel-outer 19-ch stride · stale cache risk",
        after_metric: "14.34 ms GPU∥ANE floor · SHA-256 cache",
        speedup_badge: "46.7 FPS Peak",
        before_ratio: 0.78,
        after_ratio: 0.54,
        problem: "Pixel-outer 19-class argmax thrashed L1 cache, dynamic shapes/INT8 fall back to CPU on CoreML, and in-place weight edits could hit stale compiled graphs.",
        rust_solution: "Overlapped FP16 static-shape HyperSwap (GPU) ∥ BiSeNet-R18 (ANE) avoiding the D=2048 ANE DMA 62% cliff, flipped argmax to class-outer row-major walks, and added streaming SHA-256 CoreML cache keys.",
        file_ref: "src/ort_engine.rs · src/config.rs",
    },
    OptimizationCase {
        title: "Native ARM64 Codegen & Full Fat-LTO Release",
        category: "Rust Compiler & Packaging",
        before_metric: "25.99 ms (38.5 FPS) · ~52 MB + WebKit",
        after_metric: "21.42 ms (46.7 FPS) · 17 MB Binary",
        speedup_badge: "+21.3% End-to-End",
        before_ratio: 0.88,
        after_ratio: 0.72,
        problem: "Generic ARM64 targets miss Apple Silicon NEON/FMA instructions and leave cross-crate image/Metal glue un-inlined.",
        rust_solution: "Enabled -C target-cpu=native in .cargo/config.toml with lto = fat, codegen-units = 1, and strip = true—shipping a self-contained, ad-hoc codesigned 47 MB .app bundle.",
        file_ref: "Cargo.toml · .cargo/config.toml",
    },
];

/// Compact, zero-slop contextual principle strip rendered inside Live / Photo / PoseBank
/// when `show_learn_guide` is toggled ON. Designed to educate in 5 seconds without crowding the viewport.
pub fn render_mode_principle_strip(
    mode: DeploymentMode,
    p: StudioPalette,
    on_open_learn: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
    on_hide: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> Div {
    let spec = mode.spec();
    div()
        .w_full()
        .px(px(16.0))
        .py(px(10.0))
        .bg(p.bg_panel)
        .border_b_1()
        .border_color(p.border)
        .flex()
        .flex_col()
        .gap(px(7.0))
        .child(
            div()
                .w_full()
                .flex()
                .flex_wrap()
                .items_center()
                .justify_between()
                .gap(px(8.0))
                .child(
                    div()
                        .flex_1()
                        .min_w(px(220.0))
                        .flex()
                        .flex_wrap()
                        .items_center()
                        .gap(px(8.0))
                        .child(div().flex_shrink_0().child(lucide_icon(LucideIcon::BookOpen, 13.5, p.accent)))
                        .child(
                            div()
                                .text_size(px(12.0))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(p.text_primary)
                                .child(spec.title),
                        )
                        .child(
                            div()
                                .flex_shrink_0()
                                .px(px(6.0))
                                .py(px(1.5))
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
                        .items_center()
                        .gap(px(6.0))
                        .flex_shrink_0()
                        .child(
                            div()
                                .id("strip-open-learn-btn")
                                .px(px(8.0))
                                .py(px(3.5))
                                .rounded(px(6.0))
                                .cursor_pointer()
                                .bg(p.bg_elevated)
                                .hover(move |s| s.bg(p.bg_hover))
                                .flex()
                                .items_center()
                                .gap(px(5.0))
                                .on_click(on_open_learn)
                                .child(
                                    div()
                                        .text_size(px(11.0))
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(p.accent)
                                        .child("Full Guide in Learn Tab"),
                                )
                                .child(lucide_icon(LucideIcon::ArrowRight, 11.5, p.accent)),
                        )
                        .child(
                            div()
                                .id("strip-hide-learn-btn")
                                .p(px(4.0))
                                .rounded(px(5.0))
                                .cursor_pointer()
                                .hover(move |s| s.bg(p.bg_hover))
                                .on_click(on_hide)
                                .child(lucide_icon(LucideIcon::X, 12.0, p.text_muted)),
                        ),
                ),
        )
        .child(
            div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(px(4.0))
                .children(spec.pipeline_stages.iter().enumerate().map(|(i, stage)| {
                    div()
                        .flex()
                        .items_center()
                        .gap(px(4.0))
                        .when(i > 0, |d| {
                            d.child(
                                div()
                                    .text_size(px(10.0))
                                    .text_color(p.text_muted)
                                    .child("→"),
                            )
                        })
                        .child(
                            div()
                                .px(px(6.0))
                                .py(px(1.5))
                                .rounded(px(4.0))
                                .bg(p.bg_elevated)
                                .text_size(px(10.5))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(p.text_secondary)
                                .child(*stage),
                        )
                })),
        )
        .child(
            div()
                .w_full()
                .flex()
                .flex_row()
                .flex_wrap()
                .gap(px(12.0))
                .child(
                    div()
                        .flex_1()
                        .min_w(px(260.0))
                        .text_size(px(11.0))
                        .text_color(p.text_secondary)
                        .child(format!("Principle: {}", spec.core_principle)),
                )
                .child(
                    div()
                        .flex_1()
                        .min_w(px(240.0))
                        .max_w(px(320.0))
                        .pl(px(12.0))
                        .border_l_1()
                        .border_color(p.border_subtle)
                        .flex()
                        .flex_col()
                        .gap(px(3.0))
                        .child(
                            div()
                                .text_size(px(10.5))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(p.text_primary)
                                .child(format!("Speed: {}", spec.latency_note)),
                        )
                        .child(
                            div()
                                .text_size(px(10.5))
                                .text_color(p.text_muted)
                                .child(spec.measured_benchmark),
                        ),
                ),
        )
}

/// Interactive step-by-step KYC defense note card rendered inside `KycStage` when Learn Mode is ON.
/// Tracks the live step automatically during guided runs OR displays whichever of the 6 step pills was clicked.
pub fn render_kyc_step_principle_card(
    step_idx: usize,
    is_pinned: bool,
    p: StudioPalette,
    on_open_learn: impl Fn(&ClickEvent, &mut Window, &mut App) + 'static,
) -> Div {
    let info = kyc_step_principle(step_idx);
    div()
        .w_full()
        .max_w(px(820.0))
        .mx_auto()
        .overflow_hidden()
        .px(px(14.0))
        .py(px(11.0))
        .rounded(px(10.0))
        .bg(p.bg_panel)
        .border_1()
        .border_color(p.border)
        .flex()
        .flex_col()
        .gap(px(7.0))
        .child(
            div()
                .w_full()
                .flex()
                .flex_wrap()
                .items_center()
                .justify_between()
                .gap(px(8.0))
                .child(
                    div()
                        .flex_1()
                        .min_w(px(260.0))
                        .flex()
                        .flex_wrap()
                        .items_center()
                        .gap(px(7.0))
                        .child(div().flex_shrink_0().child(lucide_icon(LucideIcon::Lightbulb, 13.5, p.accent)))
                        .child(
                            div()
                                .min_w_0()
                                .text_size(px(12.0))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(p.text_primary)
                                .child(format!("Step {} Principle · {}", info.step_index + 1, info.title)),
                        )
                        .child(
                            div()
                                .flex_shrink_0()
                                .px(px(6.0))
                                .py(px(1.5))
                                .rounded(px(4.5))
                                .bg(p.accent_soft)
                                .text_size(px(10.0))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(p.accent)
                                .child(info.standard),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(8.0))
                        .flex_shrink_0()
                        .child(
                            div()
                                .text_size(px(10.0))
                                .text_color(p.text_muted)
                                .child(if is_pinned {
                                    "Inspecting clicked step"
                                } else {
                                    "Click any step pill above to inspect"
                                }),
                        )
                        .child(
                            div()
                                .id("kyc-open-learn-btn")
                                .px(px(7.5))
                                .py(px(3.0))
                                .rounded(px(5.5))
                                .cursor_pointer()
                                .bg(p.bg_elevated)
                                .hover(move |s| s.bg(p.bg_hover))
                                .text_size(px(10.5))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(p.accent)
                                .on_click(on_open_learn)
                                .child("Anti-Deepfake Deep Dive →"),
                        ),
                ),
        )
        .child(
            div()
                .text_size(px(11.5))
                .text_color(p.text_secondary)
                .child(info.mechanism),
        )
        .child(
            div()
                .flex()
                .flex_row()
                .flex_wrap()
                .gap(px(12.0))
                .pt(px(2.0))
                .child(
                    div()
                        .flex_1()
                        .min_w(px(220.0))
                        .px(px(9.0))
                        .py(px(6.0))
                        .rounded(px(6.5))
                        .bg(p.bg_elevated)
                        .flex()
                        .flex_col()
                        .gap(px(2.0))
                        .child(
                            div()
                                .text_size(px(9.5))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(p.text_muted)
                                .child("SIGNAL & FORMULA"),
                        )
                        .child(
                            div()
                                .text_size(px(10.5))
                                .text_color(p.text_primary)
                                .child(info.formula_or_signal),
                        ),
                )
                .child(
                    div()
                        .flex_1()
                        .min_w(px(220.0))
                        .px(px(9.0))
                        .py(px(6.0))
                        .rounded(px(6.5))
                        .bg(p.bg_elevated)
                        .flex()
                        .flex_col()
                        .gap(px(2.0))
                        .child(
                            div()
                                .text_size(px(9.5))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(p.warning)
                                .child("ARTIFACTS & SPOOFS DETECTED"),
                        )
                        .child(
                            div()
                                .text_size(px(10.5))
                                .text_color(p.text_secondary)
                                .child(info.attack_blocked),
                        ),
                )
                .child(
                    div()
                        .flex_1()
                        .min_w(px(200.0))
                        .px(px(9.0))
                        .py(px(6.0))
                        .rounded(px(6.5))
                        .bg(p.bg_elevated)
                        .flex()
                        .flex_col()
                        .gap(px(2.0))
                        .child(
                            div()
                                .text_size(px(9.5))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(p.success)
                                .child("DECISION THRESHOLDS"),
                        )
                        .child(
                            div()
                                .text_size(px(10.5))
                                .text_color(p.text_secondary)
                                .child(info.thresholds),
                        ),
                ),
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_no_raw_markdown(label: &str, text: &str) {
        assert!(
            !text.contains('`'),
            "raw Markdown backtick rendered verbatim in GPUI string ({label}): {text}"
        );
    }

    #[::core::prelude::v1::test]
    fn all_four_deployment_modes_have_complete_clean_specs() {
        assert_eq!(DeploymentMode::ALL.len(), 4);
        for m in DeploymentMode::ALL {
            let s = m.spec();
            for (k, v) in [
                ("title", s.title),
                ("inputs", s.inputs_required),
                ("principle", s.core_principle),
                ("bench", s.measured_benchmark),
                ("limits", s.physical_limits),
                ("upgrade", s.upgrade_hint),
            ] {
                assert!(!v.is_empty());
                assert_no_raw_markdown(k, v);
            }
            assert!(s.pipeline_stages.len() >= 5, "mode {:?} should show full pipeline", m);
        }
    }

    #[::core::prelude::v1::test]
    fn all_six_kyc_steps_and_nine_gates_have_verified_principles() {
        for idx in 0..6 {
            let step = kyc_step_principle(idx);
            assert_eq!(step.step_index, idx);
            for (k, v) in [
                ("standard", step.standard),
                ("mechanism", step.mechanism),
                ("formula", step.formula_or_signal),
                ("attacks", step.attack_blocked),
                ("thresholds", step.thresholds),
            ] {
                assert!(!v.is_empty());
                assert_no_raw_markdown(k, v);
            }
        }
        // Spot-check verified thresholds from verify_suite/verifier.py & kyc_worker.py
        assert!(kyc_step_principle(0).standard.contains("BSI OFIQ"));
        assert!(kyc_step_principle(0).formula_or_signal.contains("[26, 86]"));
        assert!(kyc_step_principle(4).thresholds.contains("78%"));
        assert!(kyc_step_principle(4).thresholds.contains("9.5"));
        assert!(kyc_step_principle(5).thresholds.contains("LOW"));
        assert!(!kyc_step_principle(5).thresholds.contains("Critical"));

        let gate_ids = [
            "identity",
            "fiqa",
            "pad",
            "deepfake",
            "zoom_3d",
            "flash",
            "challenge",
            "demographics",
            "ocular_skin",
            "iad",
        ];
        for id in gate_ids {
            let note = kyc_gate_principle(id);
            assert!(note.starts_with("Principle:"), "missing specific principle for {id}");
            assert!(note.len() > 40);
            assert_no_raw_markdown(id, note);
        }
    }

    #[::core::prelude::v1::test]
    fn provenance_research_acts_pipeline_and_optimizations_are_clean_and_populated() {
        assert_eq!(PROVENANCE_SOURCES.len(), 5);
        assert_eq!(RESEARCH_ACTS.len(), 5);
        assert_eq!(REJECTED_PATHS.len(), 5);
        assert_eq!(ENGINE_PIPELINE_STAGES.len(), 8);
        assert_eq!(RUST_OPTIMIZATIONS.len(), 6);

        for src in PROVENANCE_SOURCES {
            assert_no_raw_markdown("prov", src.citation);
            assert_no_raw_markdown("prov_scope", src.scope);
        }
        for (i, act) in RESEARCH_ACTS.iter().enumerate() {
            assert_eq!(act.index, i);
            assert!(act.source_ref.starts_with("Extracted from"));
            for v in [
                act.title,
                act.source_ref,
                act.starting_question,
                act.what_broke,
                act.engineering_pivot,
                act.verified_outcome,
            ] {
                assert!(!v.is_empty());
                assert_no_raw_markdown(act.code, v);
            }
        }
        for rej in REJECTED_PATHS {
            assert_no_raw_markdown("rej", rej.approach);
            assert_no_raw_markdown("rej_ev", rej.measured_evidence);
            assert_no_raw_markdown("rej_ch", rej.chosen_instead);
        }
        for (i, st) in ENGINE_PIPELINE_STAGES.iter().enumerate() {
            assert_eq!(st.index, i);
            assert_no_raw_markdown(st.short_code, st.summary);
            assert_no_raw_markdown(st.short_code, st.deep_dive);
        }
        for opt in RUST_OPTIMIZATIONS {
            assert!(opt.before_ratio > opt.after_ratio, "{} should improve latency/load", opt.title);
            assert_no_raw_markdown(opt.title, opt.problem);
            assert_no_raw_markdown(opt.title, opt.rust_solution);
        }
    }
}
