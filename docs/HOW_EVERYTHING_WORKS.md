# How Silicon-Face Studio & Anti-Deepfake Lab Work End-to-End

A first-principles engineering walkthrough tracing a single input portrait photo (`source.jpg`) through every stage of the local Apple Silicon pipeline — from pixel ingestion and CoreML graph execution to Metal Laplacian compositing, native GPUI rendering, optional ONNX fine-tuning, and the 3-layer defensive Anti-Deepfake lab.

---

## 1. End-to-End Architecture Overview

Every frame moves through four distinct hardware units on Apple Silicon (`AVFoundation` / ARM64 CPU + NEON, Apple Metal GPU, CoreML `CPUAndGPU`, and Apple Neural Engine) inside a **21.42 ms** (`46.7 FPS`) steady-state budget at `1440×960` (or `112.6 ms` / `8.9 FPS` when optional 512px `GFPGAN 1.4` restoration is enabled).

```mermaid
flowchart LR
    S["Source Portrait (source.jpg)"] --> S1["SCRFD 640 + Umeyama 5-pt"]
    S1 --> S2["ArcFace w600k_r50 (512-D)"]
    S2 --> PB["PoseBank RBF (0.01 ms)"]

    T["Target Photo / Live Camera"] --> T1["vImage BGRA->RGB + Single Metal Upload"]
    T1 --> T2["GPU scrfd_letterbox_nchw + SCRFD (4.90 ms)"]
    T2 --> T3["One-Euro Filter + Dual Warp 256/512 (0.81 ms)"]

    PB --> P1
    T3 --> P1["HyperSwap 1c CoreML (GPU, 12.88 ms)"]
    T3 --> P2["BiSeNet-R18 CoreML (ANE, 5.59 ms)"]

    P1 --> M1["NEON Mask + CIE Lab + LUT (0.76 ms)"]
    P2 --> M1
    M1 --> M2["Metal 4-Lvl Laplacian + Grain + Inverse Warp (0.61 ms)"]
    M2 --> OPT["Optional GFPGAN 1.4 512px"]
    OPT --> UI["DirectFrameSlot -> Native Metal GPUI (0.0% idle)"]
    OPT --> LAB["Optional Local Anti-Deepfake Lab (9 Gates)"]
```

---

## 2. Stage 0 — Turning a Single Input Photo into an Identity Vector

When you load one frontal portrait photo (`source.jpg`), the engine does not store or copy pixels directly onto the output face. Instead, it extracts a compact geometric/appearance representation once at load time:

1. **Face detection (`SCRFD det_10g`, `src/ort_engine.rs`):** Detects the bounding box and 5 canonical facial landmarks (left eye, right eye, nose tip, left mouth corner, right mouth corner).
2. **Umeyama 4-DOF similarity alignment (`src/align.rs`):** Solves the closed-form 2D similarity transform (rotation, uniform scale, translation — no shear) mapping the detected 5 points onto the `112×112` `ARCFACE_112_V2` canonical template.
3. **512-D identity embedding (`w600k_r50.onnx`):** Runs the aligned `112×112` crop through ArcFace to produce an L2-normalized 512-float unit vector `e_src ∈ R^512`, then multiplies it by HyperSwap's learned `emap` projection matrix (`512×512`) so it sits in the generator's AdaIN latent space.
4. **What changes when you have 5–7 angles (`PoseBank`, `src/pose_bank.rs`):**
   - A single frontal vector encodes global structure well, but has to extrapolate unseen side profiles past `~30–45°` yaw.
   - When multiple reference angles are loaded (manually captured or synthesized via 3D-consistent multi-view lifting such as `FaceLift 3DGS`), `PoseBank` estimates each view's `(yaw, pitch)`, rejects outlier views below cosine similarity `0.48` against the primary anchor, and on every live frame interpolates neighbors via a Gaussian RBF kernel (`σ = 0.35`):
     - `e_live = normalize(0.65 * e_anchor + 0.35 * e_rbf(yaw, pitch))`
   - Cost: **`0.01 ms`/frame** with zero extra neural inference.

---

## 3. Stage 1 — Target Ingestion, Stabilization & Single-Upload GPU Warping

For a target still image (`silicon-face image`) or a live webcam stream (`AVFoundation` in `native/apple_bridge.mm`):

1. **SIMD pixel conversion (`native/apple_bridge.mm`):** Incoming `1280×720` `BGRA` camera buffers convert to `RGB24` via Apple Accelerate `vImage` SIMD in a double-buffered capture slot (eliminating scalar per-pixel loops).
2. **Single Metal upload & GPU letterboxing (`native/shaders.metal:92`, `scrfd_letterbox_nchw`):**
   - Previously, the CPU allocated `4.92 MB`/frame to resize and pad the frame for SCRFD, then uploaded the frame to Metal multiple times.
   - Now, the frame uploads to a single Metal texture once; `scrfd_letterbox_nchw` builds the `[1, 3, 640, 640]` `NCHW` detector tensor directly on GPU, cutting SCRFD stage time from `6.61 ms` to **`4.90 ms`**.
3. **Dual One-Euro temporal filter (`src/one_euro.rs`, `OneEuro1D`):**
   - In live video, raw detector landmarks jitter by ~0.5–1.5 pixels when the head is still, which makes swapped eyes and mouth shimmer.
   - A fixed low-pass filter kills jitter but adds noticeable lag during fast head turns. `OneEuro1D` adapts its cutoff frequency dynamically to landmark velocity: heavy smoothing when stationary, instant tracking during motion (cutting video landmark jitter from `0.430%` down to `0.298%`).
4. **Fused dual-scale affine crop (`native/shaders.metal:49`, `warp_align_nchw`):**
   - Computes the Umeyama matrix against `ARCFACE_128` scaled to `256×256` (for `HyperSwap`) and `512×512` (for `BiSeNet-R18` semantic parsing and Metal compositing) in a single GPU pass (**`0.81 ms`**).

---

## 4. Stage 2 — Parallel CoreML Inference (`GPU ∥ ANE`) & Graph Surgery

This is the core neural stage (`src/ort_engine.rs`, `src/pipeline.rs:597`, `run_swap_and_parse_parallel`).

### Why raw `hyperswap_256.onnx` crashed CoreML — and the 84-node fix
- Upstream HyperSwap ONNX exports contain **42 redundant `Shape -> Expand` pairs (84 nodes)** inside AdaIN layers solely to expand `[1, C, 1, 1]` style tensors before `Mul` and `Add` — even though `Mul` and `Add` broadcast natively.
- ONNX Runtime's CoreML Execution Provider does not support `Expand`, fracturing the graph across CPU fallbacks and crashing `MLProgram`.
- `scripts/optimize_onnx.py` removes those 84 dead nodes, fusing the entire generator into **one single 589-node CoreML `MLProgram` partition**.

### Why `CPUAndGPU` beats `ALL` on Apple Silicon — and how `GPU ∥ ANE` overlaps
- Benchmarking on Apple M3 Max (40-core GPU) revealed a counter-intuitive hardware split:
  - `HyperSwap 1c` with CoreML compute units = `ALL`: **`18.71 ms`** (`53.5 FPS`), max diff vs FP32 = `0.0253` (ANE↔GPU transfer penalty).
  - `HyperSwap 1c` locked to `CPUAndGPU`: **`12.88 ms`** (`77.6 FPS`), max diff = **`0.0086`** (`3×` higher numerical precision).
- Meanwhile, `BiSeNet-R18` (`50.7 MB`, 19-class semantic face parser separating skin, brows, eyes, glasses, nose, lips, inner mouth, hair, ears, neck, and background) compiles cleanly to a single **Apple Neural Engine** partition (**`5.59 ms`**).
- Running `HyperSwap 1c` on GPU concurrently with `BiSeNet-R18` on ANE inside `std::thread::scope` overlaps both accelerators, adding only **`~1.3 ms`** to total frame time (`14.34 ms` combined).

### Content-addressed CoreML caching (`src/config.rs`)
- ONNX Runtime CoreML EP caches compiled `.mlmodelc` plans by path, never invalidating when weights change in place.
- `src/config.rs` hashes the **full `.onnx` file via streaming SHA-256** + compute-unit tag to key `~/.cache/silicon-face/coreml/`, dropping warm startup from `~20.99 s` (Python Deep-Live-Cam) to **`< 350 ms`** while guaranteeing zero stale graphs after fine-tuning.

---

## 5. Stage 3 — NEON Masking, Metal CIE Lab & 4-Level Laplacian Compositing

Pasting a raw `256×256` neural output onto a `1440×960` frame immediately exposes harsh seams, wrong room lighting, flat plastic skin, and overwritten hair or glasses. Every frame passes through a tightly optimized CPU-NEON + Metal shader stack (`src/color_blend.rs`, `native/shaders.metal`):

1. **Fast semantic mask & Lab statistics (`src/color_blend.rs` — `3.01 ms -> 0.76 ms`, `4.0×` speedup):**
   - **Class-outer BiSeNet argmax:** Iterates over the 19 classes in the outer loop and contiguous spatial rows in the inner loop to eliminate L1 cache misses.
   - **Occlusion protection:** Subtracts hair, eyeglasses, inner mouth/teeth, and background classes from the blend mask so real bangs, rims, and teeth remain untouched (`Halo MAE 32.79 -> 7.05`, background `PSNR 31.99 -> 43.90 dB`).
   - **Separable 5-tap hair erosion + row-major NEON box blur + `1025`-entry `srgb_to_linear` LUT:** Replaces expensive per-pixel `powf(2.4)` calls and naive 2D blurs.
   - **Skin-only CIE Lab statistics:** Computes mean/std `(L*, a*, b*)` exclusively over valid skin pixels (explicitly excluding sclera/iris pixels so eye color is never shifted toward skin hue).
2. **Metal compute kernels (`native/shaders.metal` — `1.60 ms -> 0.61 ms` total):**
   - `lab_skin_color_transfer` (`L199`): Skin-only Reinhard CIE Lab matching + upper-neck/ear tone harmonization (`neck_ear_tone_harmonize`, `L699`).
   - `detail_and_pore_enhance` (`L280`): Addresses the **physical Nyquist limit**. Dermatological measurements (PubMed 38948607) place human skin pores at `250–500 µm`, which spans only **`0.33–0.91 px`** inside a `256px` face crop — strictly sub-Nyquist. The Metal shader compensates at full resolution by injecting matched luminance micro-detail plus `28%` CMOS chroma-speckle grain parity so skin avoids the smooth "plastic" look under directional lighting.
   - **4-Level Multi-Band Laplacian Pyramid** (`pyr_downsample` `L368`, `pyr_laplacian_blend_level` `L419`, `pyr_blend_base` `L446`, `pyr_reconstruct` `L463`): Blends low-frequency illumination smoothly across a wide transition while preserving crisp high-frequency skin edges cleanly across the seam.
   - `cranio_shape_warp_roi` (`L629`): Optional 106-landmark (`2d106det.onnx`) jaw/contour refinement.
   - `composite_inverse_warp` (`L540`): Catmull-Rom bicubic inverse warp back into the full-resolution frame, reading back only the bounding ROI instead of full-frame GPU copies.

### Optional 512px restoration (`GFPGAN 1.4`) & the Sharpness Paradox
- Enabling `GFPGAN 1.4` (`512×512`, `55%` blend) doubles facial pore resolution past Nyquist (`0.66–1.85 px`), making `45°` side profiles visibly sharper and lifting 4-angle pass rates on still portraits.
- **Measured trade-off (28-run M3 Max benchmark, `research/261206-one-shot-modes-benchmark.md`):**
  - Latency increases from **`21.7 ms` (`46.0 FPS`)** to **`112.6 ms` (`8.9 FPS`)**.
  - Because GFPGAN uses a StyleGAN2 prior, its smooth high-frequency restoration drops neural deepfake-detector authenticity scores by **`5.2` to `9.3` percentage points** (and up to **`20.2` percentage points** on unseen frontal faces).
  - Consequently, Studio exposes both presets explicitly: **`Natural`** for 30–46 FPS live streams and natural sensor spectra, **`High`** (`+ GFPGAN 1.4`) for high-resolution portrait inspection.

---

## 6. Stage 4 — Zero-Copy Native Metal Desktop UI & Virtual Camera

Early prototypes embedded a React UI inside macOS `WKWebView`, which froze solid at `95.7% CPU` on macOS 26 (`786/786` profiler samples stuck inside Apple's C++ `WebKit::Document::resolveStyle` with zero JavaScript on the stack).

The desktop Studio (`src/gui/`) now runs **100% natively in Rust on `gpui-kit` (Zed's Apple Metal GPUI)**:
- **`DirectFrameSlot` (`src/server.rs`):** Converts finished `RGB` frames to `BGRA` via `vImage` SIMD directly into shared in-process memory (`Arc<AppState>`), skipping localhost HTTP/MJPEG and JPEG encoding whenever no web browser is connected.
- **O(1) Metal atlas hygiene:** Calls `window.drop_image` on every replaced `RenderImage` so GPU texture memory never leaks across multi-hour runs.
- **Async Virtual Camera (`src/server.rs`, `native/apple_bridge.mm`):** A dedicated single-slot worker thread feeds `CVPixelBufferPool` `UYVY` frames to the macOS `CoreMediaIO` Virtual Camera sink without stalling the main inference loop.
- **Footprint:** Single **`17 MB`** ARM64 binary (`48 MB` signed `.app`), `0` WebKit processes, **`0.0%–0.3%`** idle CPU.

---

## 7. Stage 5 — How the 3-Layer, 9-Gate Anti-Deepfake Lab Evaluates Outputs

A single neural deepfake classifier is brittle — lighting shifts, tight/wide face crops, or dataset bias routinely cause false positives on real humans (for example, an uncalibrated `1.45×` crop falsely flagged real backlit humans ~45% of the time until calibrated to `avg(1.15×, 1.25×)`).

`verify_suite/` (`verifier.py`, `kyc_worker.py`, `server.py`, verified by `22/22` automated E2E tests `T01–T22`) demonstrates modern multi-layer defensive forensics across **3 independent layers and 9 scored gates** (raw sum `105 pts` in Full Guided Detection or `77 pts` in Static Photo mode, dynamically normalized to `100` plus hard vetoes):

| Layer | Gate / Check | Weight | Core Physical / Mathematical Signal | What It Catches |
|---|---|---:|---|---|
| **Layer 0** | Sensor & Stream IAD (`CEN/TS 18099`) | Hard Veto | Hardware camera metadata, `rVFC` cadence, closed-loop RTT (`<= 165 ms`), exact zero-diff frame duplication, shot-noise & 8×8 DCT blockiness | Virtual cameras, `getUserMedia` hooks, frozen/looped replay streams |
| **Layer 1** | 1. ISO/IEC 29794-5 FIQA | `8 pts` | `L* ∈ [26, 86]`, cheek `|ΔL*| <= 16`, glare `<= 5.5%`, Laplacian focus `>= 22`, EAR `>= 0.13`, MAR `<= 0.38`, occlusion | Underexposed/blurred/glared frames hiding synthetic borders |
| **Layer 2a** | 2. Active 3D Color Flash (`NDSS 2018`) | `10 pts` *(active)* | Unpredictable 5-color RGB screen flashes: `ΔI_c = ΔE_c · R_c · max(n·l, 0)`, Pearson sync `r >= 0.45`, spatial 3D spread `CV >= 0.22` | Pre-recorded replays (wrong timing) and flat 2D screens (uniform bounce `CV ≈ 0`) |
| **Layer 2b** | 3. Active 3D Proximity (`ISO 30107-3`) | `10 pts` *(active)* | Move far → closer: scale growth `>= +8%` AND pinhole foreshortening `Δ(nose_w / cheek_w) >= 0.008` + `1k3d68` Z-relief | Flat 2D photo printouts and 2D affine-zoomed video replays (`Δ ≈ 0`) |
| **Layer 2c** | 4. Passive Multi-Scale PAD + Moiré | `14 pts` | `MiniFASNetV2` (`2.7×` + `4.0×` bezel context) + radial-detrended 2D FFT screen-grid peak (`z > 9.5`) | Printed photos, phone/monitor bezels, LCD/OLED pixel moiré |
| **Layer 2c** | 5. Calibrated ViT + CVPR-24 NPR Seam | `12 pts` | `Deep-Fake-Detector-v2` at `avg(1.15×, 1.25×)` + `NPR = median(|I - up2(down2(I))|)_face / neck` | Generator upsampling fingerprints & face-vs-neck residual jumps |
| **Layer 2d** | 6. Randomized 4-Sector Pose Challenge | `8 pts` *(active)* | Per-session Fisher-Yates shuffle of `[Left, Right, Up, Down]`, monotonic timestamps, `|yaw| >= 9°`, `|pitch| >= 3°`, `L↔R span >= 18°` | Pre-recorded looping videos & single-angle swaps collapsing in profile |
| **Layer 2e** | Optional `POS-rPPG` Cardiac Pulse | Signal | Projection `s1 = G - B`, `s2 = G + B - 2R` (`0.75–3.2 Hz`, Hann SNR `>= 1.5 dB`) | Static masks / lifeless replays (SNR-gated to avoid false alarms) |
| **Layer 3** | 7. Dual 1:1 Identity (`ArcFace` + `AdaFace`) | `28 pts` | Mean AND worst-pose cosine similarity across captured angles (`FAIL < 0.45 AF / 0.40 Ada`) | Cross-subject mismatch or profile collapse |
| **Layer 3** | 8. Age & Gender Consistency | `5 pts` | `genderage.onnx` age delta (`<= 8y`) and gender agreement between reference and probe frames | Heavy neural over-smoothing shifting apparent biological age |
| **Layer 3** | 9. FISWG Ocular, Skin & Jaw Seam | `10 pts` | Iris Lab `-b*`, eyelid rim `Δb*`, skin Lab gap, 33-pt jaw silhouette error, face-to-neck `ΔLab` | Mismatched eye pigment, dark/yellow eyelid halos, blended neck edges |

---

## 8. Stage 6 — Optional Zero-Latency ONNX Fine-Tuning (`v10.4` Mechanics)

Standard 1-shot inference requires **zero training** and runs directly on `hyperswap_1c_256_coreml.onnx`. For research into subject-specific fine-tuning (`modal_workers/persona_verify_finetune.py`), the repo demonstrates how to improve color/jaw accuracy without adding a single millisecond of runtime latency:

1. **In-place ONNX DAG surgery:** Parses the exact 589-node `hyperswap_1c_256_coreml.onnx` into an executable PyTorch DAG, freezes the encoder and masker, fine-tunes only **231 decoder tensors** (225 AAD modulation layers + Stage-2 unfrozen `layers.6/7` 3×3 spatial convolutions), and writes the updated weights straight back into the exact 589-node ONNX graph (`0.00 ms` latency delta on Apple Silicon).
2. **Data & metric hygiene lessons documented in `.okf/decisions/002–003`:**
   - **100% real-camera `REAL_POOL`:** Mixing AI-generated images or stock `U_FROZEN` outputs into the PatchGAN real pool teaches the discriminator waxy skin and leaks diffusion artifacts.
   - **Zero judge leakage (Goodhart's Law):** `Deep-Fake-Detector-v2` is strictly held out from training gradients. Instead, texture realism is supervised via **DreamID reverse-swap triplets** (`arXiv:2504.14509`), **Focal Frequency Loss** (`arXiv:2012.12821`), **DeBaT Haar-DWT** high-frequency decoupling, and a **frozen native-resolution `252px` `DINOv2-small` patch critic** (aligning radial power-spectrum slope from `2.59` to `2.24` vs. real `2.19`).
   - **Pre-training glasses gate (`scripts/check_target_glasses.py`):** Uses BiSeNet class `CLS_EYE_G == 6` (`<= 0.8%` threshold) so glasses rims are never baked onto eyelids or the nose bridge.
   - **Gentle 3D supervision (`0.25×` + 3D PoseBank):** Cuts directional-light jaw contour error by `55%` (`0.098 -> 0.044`) without triggering the skin-tone drift caused by aggressive 3D normal losses.

---

## 9. Interactive Exploration Inside the App

You can inspect every concept above interactively inside `dist/Silicon-Face.app`:
- Press **`7`** (`Learn` tab) for the 4-chapter visual field notes (including live GPU ∥ ANE dataflow and 3D pinhole + 5-color flash optical diagrams).
- Press **`G`** on any stage to toggle inline algorithmic principle cards.
- Press **`3`** (`Photo`) to run a 1-shot portrait swap, drag the Before/After wipe, and click **`Audit in Anti-Deepfake`** to inspect all 9 forensic gates on the result.
- Press **`6`** (`Anti-Deepfake`) and click any of the 6 step pills across the top bar to inspect its exact ISO/academic standard, equation, and pass/fail thresholds.
