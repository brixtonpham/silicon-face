# Silicon-Face Studio (`marionette`)

An open-source **Apple Silicon computer vision, Rust + Metal + CoreML systems-engineering, and defensive anti-deepfake research studio** — running 100% locally on macOS with zero cloud inference and zero browser/Electron desktop shells.

## Educational Purpose & Responsible Use

This repository is built strictly for **education, systems-engineering learning, and defensive anti-deepfake research**:

- **Learn real-time Apple Silicon CV engineering:** Explore how ARM64 Rust, Apple Metal compute shaders, `Accelerate`/`vImage` SIMD, CoreML (`CPUAndGPU` vs. `ANE` parallel execution), and Zed's native Metal `gpui-kit` fit inside a 33.3 ms real-time frame budget (`21.42 ms` / `46.7 FPS` at `1440×960`, `0.0%` idle CPU, `17 MB` binary).
- **Study defensive anti-deepfake physics & forensics:** Includes a standalone 3-layer, 9-gate local **Anti-Deepfake Lab** (`verify_suite/`, `22/22` automated self-tests) demonstrating ISO 30107-3 active 3D proximity, randomized 5-color Lambertian flash reflectance (NDSS 2018), ISO 29794-5 FIQA, CEN/TS 18099 sensor forensics, 2D FFT screen-moiré detection, CVPR-24 NPR seam analysis, and dual `ArcFace` + `AdaFace` scoring.
- **Consent & ethics:** Use this software exclusively with synthetic portraits or individuals who have given explicit consent. Do **not** use it for non-consensual likeness synthesis, impersonation, or attempting to bypass any third-party authentication or verification system.

## Architecture Highlights

- **100% Native Rust + Apple Metal GPUI Desktop App (`dist/Silicon-Face.app`):** Built on `gpui-kit` (Zed GPUI) with zero `WKWebView` / Electron overhead (`0.0–0.3%` idle CPU, `17 MB` ARM64 binary, `48 MB` signed `.app` bundle).
- **Interactive `Learn` Academy Tab (`src/gui/learn_stage.rs`):** Built-in 4-chapter technical field notes covering the research chronicle, 4 deployment modes & 28-run 1-shot benchmark, 8-stage GPU ∥ ANE pipeline & 6 Rust/Metal optimizations, and the 9-gate Anti-Deepfake architecture.
- **CoreML-Optimized HyperSwap 256 (`CPUAndGPU`) ∥ BiSeNet-R18 (`ANE`):** Strips 84 redundant `Shape -> Expand` AdaIN nodes (`scripts/optimize_onnx.py`) into a single fused CoreML `MLProgram` partition (`12.88 ms`) overlapped with `BiSeNet-R18` semantic masking on the Neural Engine (`5.59 ms`, `+1.3 ms` net wall time) via `std::thread::scope`.
- **Single-Upload Metal Compute Pipeline (`<1.0 ms`):** GPU SCRFD letterboxing, dual 256/512 affine alignment, skin-only CIE Lab color transfer with iris preservation, **4-level Multi-Band Laplacian Pyramid Blending**, CMOS sensor grain parity, and Catmull-Rom bicubic compositing.
- **Pose-Indexed Multi-Angle Bank (`PoseBank`) & Dual One-Euro Stabilization:** Smoothly interpolates multi-angle embeddings by live `(yaw, pitch)` via Gaussian RBF (`0.01 ms`/frame) with adaptive landmark stabilization.
- **Standalone Defensive Anti-Deepfake Lab (`verify_suite/`):** Runs both as a warm local worker for the in-app **Anti-Deepfake** tab and as an offline/browser forensic web server (`127.0.0.1:8769`).

## Quick Start (macOS Apple Silicon)

```bash
# 1. Run all Rust release unit tests (26 tests)
mise run test

# 2. Build & ad-hoc codesign dist/Silicon-Face.app
mise run package && open dist/Silicon-Face.app

# 3. Run the 22 automated defensive Anti-Deepfake E2E tests
mise run verify-tests

# 4. Start the standalone local Anti-Deepfake forensics web lab
mise run verify-server

# 5. CLI single-image, video, live, or benchmark runs
./target/release/silicon-face image -s source.jpg -t target.jpg -o swapped.jpg
./target/release/silicon-face bench -s source.jpg -t target.jpg -i 30
```

## Documentation & Research Notes

- [docs/HOW_EVERYTHING_WORKS.md](./docs/HOW_EVERYTHING_WORKS.md) — Complete first-principles walkthrough of every stage from a single input portrait (`source.jpg`) through CoreML `GPU ∥ ANE`, Metal shaders, GPUI, optional fine-tuning, and all 9 Anti-Deepfake gates.
- [docs/SYNTHETIC_WALKTHROUGH_LOG.md](./docs/SYNTHETIC_WALKTHROUGH_LOG.md) — Captured step-by-step execution log, visual proof grids, M3 Max timings, and 9-gate Anti-Deepfake audit on the 100% synthetic fixture roster (`Sample A/B/C`).
- [docs/RESEARCH_AND_DESIGN.md](./docs/RESEARCH_AND_DESIGN.md) — CoreML graph surgery (`Shape -> Expand`), `CPUAndGPU` vs. `ALL` Apple Silicon measurements, and paradigm comparisons.
- [research/261206-one-shot-modes-benchmark.md](./research/261206-one-shot-modes-benchmark.md) — 28-run M3 Max 1-shot vs. PoseBank vs. fine-tuned benchmark and the GFPGAN Sharpness Paradox.

## Licenses

Project source code is MIT-licensed. External ONNX model weights are **not** bundled in source control and remain governed by their upstream licenses (`bisenet_resnet_18`: MIT; `hyperswap_1c_256`: FaceFusion ResearchRAIL non-commercial; InsightFace `buffalo_l`: non-commercial research).
