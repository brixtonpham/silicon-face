# Silicon-Face: Research Synthesis, Architecture & Evaluation Report

## 1. Executive Summary

`silicon-face` is a clean-room, Apple Silicon–native real-time face-swap engine written in **Rust + Metal Compute Shaders + Objective-C++ (AVFoundation/AppKit) + CoreML EP**, designed to decisively beat `hacksider/Deep-Live-Cam` (`inswapper_128_fp16`) in both **photorealism** and **real-time performance** on M-series Macs without Python, PySide6, OpenCV, or a 2 GB virtualenv.

### Headline Results on Apple M3 Max

| Metric | Deep-Live-Cam (`inswapper_128`) | Deep-Live-Cam (`+ GFPGAN`) | **`silicon-face v2` (Full: BiSeNet + 4-lvl Metal Laplacian)** | **`silicon-face v2` (Fast)** |
|---|---|---|---|---|
| **Binary / Env Size** | ~2.0 GB Python venv | ~2.0 GB Python venv | **1.8 MB native ARM64 binary** | **1.8 MB native ARM64 binary** |
| **Warm Startup Time** | ~20,990 ms | ~21,000+ ms | **338 ms (62× faster)** | **352 ms (60× faster)** |
| **Swapper Resolution** | 128×128 | 128×128 + 512 upscaler | **256×256 native (4× pixels)** | **256×256 native (4× pixels)** |
| **1440×960 Median Latency** | 54.3 ms (18.4 FPS) | 110.1 ms (~9.1 FPS) | **24.01 ms (41.6 FPS)** | **21.23 ms (47.1 FPS)** |
| **90-Frame Video Wall Time** | 26.42 s (14.34 FPS) | — | **3.04 s (35.60 FPS, 8.7× faster)** | — |
| **Peak Memory Footprint** | 2.33 GB | >2.4 GB | **1.59 GB (32% less RAM)** | — |
| **Eye Color ΔE vs Source (↓)** | 18.31 | 18.35 | **14.72 (blue eyes preserved)** | 16.79 |
| **Skin Tone ΔE vs Target (↓)** | 2.31 | 1.98 | **0.47 (4.5× closer lighting match)** | 1.13 |
| **Background PSNR dB (↑)** | 31.99 dB | 30.82 dB | **43.90 dB (+12 dB cleaner)** | 41.80 dB |
| **Outer Halo MAE (↓)** | 32.79 | 33.02 | **7.05 (4.7× less halo bleed)** | 15.25 |
| **Video Landmark NME (↓)** | 2.09% | — | **0.84% (2.5× more accurate)** | — |
| **Video Temporal Jitter (↓)** | 0.430% | — | **0.311% (Dual One-Euro Filter)** | — |
| **Video Sharpness (Lap Var ↑)** | 177.4 | — | **404.6 (2.28× sharper)** | — |

---

## 2. Key Technical Discoveries (Apple Silicon & ONNX CoreML)

1. **Why raw `hyperswap_1b_256.onnx` crashes CoreML MLProgram — and the 84-node fix:**
   - Raw `hyperswap_1b_256.onnx` contains **42 redundant `Shape -> Expand` pairs (84 nodes)** inside its AdaIN layers to explicitly expand `[1, C, 1, 1]` style tensors before `Mul`/`Add` (which already broadcast natively).
   - ONNX Runtime's CoreML EP does not support `Expand`, splitting the graph and crashing `MLProgram` at runtime.
   - Stripping those 84 dead nodes (`scripts/optimize_onnx.py`) produces **100% single fused CoreML MLProgram partition** (0 warnings, 0 CPU bounce).
2. **`CPUAndGPU` crushes `ALL` on M3 Max 40-core GPU:**
   - Empirical measurement on M3 Max: `hyperswap_1b_256_coreml.onnx` runs at **12.88 ms (77.6 FPS)** on `CPUAndGPU` vs **18.71 ms (53.5 FPS)** on `ALL` (ANE↔GPU handoff penalty), and is **3× more numerically accurate** (`max_diff 0.0086` vs `0.0253`).
3. **Concurrent GPU + ANE Overlap (`std::thread::scope`):**
   - `bisenet_resnet_18.onnx` (MIT license, 50.7 MB, 19-class semantic face parser) compiles to a single ANE partition (**5.59 ms / 178 FPS**).
   - Running `HyperSwap` on M3 Max GPU (`CPUAndGPU`) concurrently with `BiSeNet-R18` on ANE (`ALL`) + stride-2 argmax adds only **~1.3 ms** to total inference time (**14.29 ms** combined vs **12.99 ms** GPU-only).
4. **Content-Addressed CoreML `ModelCacheDirectory`:**
   - ORT CoreML EP never invalidates cached `.mlmodelc` when an `.onnx` file changes in place. Keying cache subdirectories by file size + SHA-256 prefix + compute unit tag gives **~340 ms warm startup** (down from Deep-Live-Cam's 20 s) with zero stale-cache risk.
5. **Metal Compute Pipeline (<1.0 ms total on M3 Max):**
   - Runtime-compiled Metal shaders (`native/shaders.metal`, no Xcode required) execute bilinear affine warp-align, CIE Lab skin-only Reinhard color transfer with explicit eye-color protection, edge-aware clarity + luminance-only micro-pore transfer, **4-level Multi-Band Laplacian Pyramid Blending**, and Catmull-Rom bicubic inverse-affine compositing in **0.95 ms**.

---

## 3. Deep Research: Beyond 1-Shot Swappers — Multi-Angle Synthesis, User Scans, DFM & 3DGS

We investigated the next-tier paradigm: **generating multi-angle/multi-expression views of the source face + capturing a multi-angle scan of the user's face + designing a better mapping/adaptation algorithm**.

### Paradigm Comparison (EN + ZH Papers & Practitioner Reality)

| Paradigm | Representative Tech / Papers | Real-Time Speed & Latency | Photorealism Ceiling | Self-Hosted on M3 Max vs RTX 4090 |
|---|---|---|---|---|
| **1. Pose-Indexed Multi-Angle Bank + 256px Swapper** *(Implemented in `silicon-face` `PoseBank`)* | `HyperSwap 256` / `AlphaFace 256` (`arXiv:2601.16429`) + multi-angle source folder (generated via `Qwen-Image-Edit-2511-MultiAngle` / `Arc2Face` `arXiv:2403.11641` / `Portrait4D-v2` `arXiv:2403.13570`) + `(yaw, pitch)` RBF embedding slerp | **41+ FPS (<25 ms) on M3 Max**; 0 extra inference cost | Clear jump in side-profile stability vs static embedding averaging (which FaceFusion/VisoMaster use); still bounded by 256px zero-shot decoder | **Works natively on M3 Max TODAY** |
| **2. Synthetic Multi-Angle SRC + User Webcam DST → Pair-Specific `.dfm` / LoRA Fine-Tune** | `Qwen-Image-Edit-2511` / `Arc2Face` (30–96 angles + 12 expressions) + user 2-min head-turn scan → **DeepFaceLive 256–384px LIAE/RTM `.dfm`** (or `VisoMaster-Fusion` DFM runner) | **30–60 FPS (<30 ms) live**; **hours–1 day training** per ID pair | **Highest real-time photorealism ceiling today** — breaks the 512-D ArcFace bottleneck; learns exact bone structure, skin pores, side profiles & lighting | Live inference works on CoreML/ONNX; **training requires NVIDIA CUDA (RTX 3090/4090+)** |
| **3. Real-Time 3DGS Head Avatars** | **Alibaba LAM** (`arXiv:2502.17796`), **FlashAvatar** (`arXiv:2312.02214`), **GAGAvatar** (`arXiv:2410.07971`), **HRAvatar** (`arXiv:2503.08224`, relightable), **HeadGAP** (`arXiv:2408.06019`) | **67–560 FPS render** (excludes 15–50 ms live FLAME tracker) | **Not a drop-in face swap:** renders floating head; fails on live room relighting (except HRAvatar), neck/collar/hair seams, inner mouth/teeth, and tracker pose swim | PyTorch 3DGS CUDA kernels blocked on MPS; only `LAM_WebRender` runs in Mac WebGL (avatar mode, not face-swap) |
| **4. Streaming Video Diffusion / Canonical Swappers** | **StreamingSwap** (`arXiv:2610.26681`), **CanonSwap** (`arXiv:2507.02691`), **DreamID-V** (`arXiv:2601.01425`, offline ceiling), **PersonaLive** (`arXiv:2512.11253`), **EditaLive** (`arXiv:2608.27123`) | **14–21 FPS** on RTX 4090 (0.35–1.78 s latency); DreamID-V offline only | **Highest overall realism** (natural lighting, neck, motion); latency too high for interactive calls, hardware too heavy for Mac | **Strictly NVIDIA RTX 4090 / H100** |

### Why No Self-Hosted Tool Looks 100% Indistinguishable in Real-Time Yet — And the Best Roadmap
1. **The fundamental bottleneck of 1-shot swappers** (`inswapper_128`, `hyperswap_256`, `reswapper_256`, `alphaface_256`) is compressing source identity through a 512-D ArcFace vector.
2. **Tier 1 (Immediate, Mac M3 Max native — shipped now in `silicon-face`):**
   - `HyperSwap 256` (CoreML-optimized) + `BiSeNet-R18` (ANE) + Skin-only CIE Lab color transfer with eye protection + 4-level Metal Laplacian pyramid + Dual One-Euro stabilization + **Pose-Indexed Multi-Angle Source Bank** (`-s folder_of_angles/`).
3. **Tier 2 (True Hollywood-grade real-time, Hybrid Cloud-Train + Mac-Live):**
   - Step A (1-time per target identity on rented/local RTX 4090): Generate 48–96 multi-angle + 12-expression views of the source face (`Portrait4D-v2` + `Arc2Face` Expression Adapter or `Qwen-Image-Edit-2511-MultiAngle`), auto-filter identity outliers via ArcFace cosine threshold (>0.65), and capture a 60-second multi-angle head-turn scan of the user.
   - Step B (1-time ~20–60 min fine-tune from pretrained universal base): Fine-tune a lightweight **pair-specific 256/384px ONNX encoder-decoder (DFM/RTM architecture)** specifically for `(Source Identity <-> User Webcam)`.
   - Step C (Local Mac M3 Max live inference): Export that trained pair-specific model to ONNX/CoreML and run it straight inside **`silicon-face`'s Metal + CoreML + One-Euro + Laplacian engine at 40–60 FPS**!

---

## 4. Architecture & Evaluation Harness

- **Evaluation harness:** `eval/evaluate.py` — automated objective metrics on single images and 90-frame video (ArcFace ID cosine sim, eye iris Lab ΔE, skin Lab ΔE, 5-pt & 106-pt landmark NME, non-face PSNR, outer halo MAE, seam gradient continuity, Laplacian sharpness, temporal ID std & landmark jitter).
- **Before/After visual comparison:** `eval/before_after_comparison.jpg`.
- **Source tree:** `src/` (Rust core) + `native/` (Metal compute shaders + thin Objective-C++ AVFoundation/AppKit bridge) + `scripts/optimize_onnx.py`.
