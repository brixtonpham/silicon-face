# Empirical Benchmark: 1-Shot vs Multi-View PoseBank vs Fine-Tuned Modes

Measured on Apple M3 Max via `scripts/bench_one_shot_modes.py` invoking the compiled ARM64 binary `dist/Silicon-Face.app/Contents/MacOS/silicon-face image` and scoring all 28 outputs through the strictly defensive 9-gate `verify_suite/kyc_worker.py` (`mode="photo"`).

## Steady-State Throughput (`silicon-face bench`, `target_user.jpg`)

| Preset / Enhancer | Steady Latency | Peak FPS | Best Use Case |
|---|---:|---:|---|
| **Natural (Native Metal, Enhancer Off)** | **21.72 ms** | **46.0 FPS** (locked 30 FPS live cam) | Real-time webcam, Virtual Cam, highest natural ViT sensor fidelity |
| **High (`GFPGAN 1.4` 512px, blend 0.55)** | **112.55 ms** | **8.9 FPS** | Studio 1-shot still photography, crisp 512px portraits, offline video |

## 4-Angle Stress Matrix (`frontal`, `yaw 25°`, `yaw 45°`, `pitch +20°`)

| Mode Configuration | Source Input | Mean Score / 100 | Frontal Score | Mean ArcFace | Mean ViT Real % | Pass Rate (4 Angles) | Key Forensic Observations |
|---|---|---:|---:|---:|---:|---:|---|
| **1-Shot Raw Base (Natural)** | T1 (1 photo, zero FT) | `87.5` | `91.4` | `0.749` | **`86.8%`** | `3/4` (45° REVIEW) | Fast (`21.7 ms`), clean natural spectrum; steep 45° yaw loses ocular/age consistency |
| **1-Shot Studio Photo (Base + GFPGAN 1.4)** | T1 (1 photo, zero FT) | `86.8` | `89.0` | `0.744` | `81.6%` | **`4/4 PASS`** | Zero training needed; 512px restoration stabilizes 45° yaw, trades `-5.2%` ViT for crisp detail |
| **1-Shot Fine-Tuned (Blue-Eye FT + GFPGAN)** | T1 (1 photo + FT) | **`88.4`** | `93.0` | `0.749` | `81.5%` | **`4/4 PASS`** | Eliminates `EYELID_HALO`, improves frontal `+4.0` pts over untuned base + GFPGAN |
| **5-View PoseBank + FT (Natural Live)** | T1 (5 views + FT) | `88.2` | **`94.3`** | `0.746` | **`86.4%`** | `3/4` (45° REVIEW) | Highest frontal score (`94.3`) + high ViT (`87.1%` frontal) at `21.7 ms` live speed |
| **5-View PoseBank + FT (High + GFPGAN)** | T1 (5 views + FT) | `88.0` | `93.3` | `0.744` | `79.8%` | **`4/4 PASS`** | Best balanced studio consistency (`93.5` pitch, `93.3` frontal, zero eyelid halo) |
| **Unseen Identity 1-Shot Raw (Natural)** | T2 (1 unseen photo) | `88.1` | `84.5` | **`0.817`** | `69.3%` | `1/4` | Strong zero-shot identity cosine (`0.817`), limited by source-vs-target age (`49y`) & skin tone gap |
| **Unseen Identity 1-Shot Studio (GFPGAN)** | T2 (1 unseen photo) | `84.2` | `78.2` | `0.801` | `60.0%` | `0/4` | StyleGAN2 prior on unseen face drops frontal ViT (`61.2% -> 41.0%`), proving why `enhancer_blend` tuning matters |

## Key Engineering Principles Demonstrated

1. **Zero-Shot 1-Photo Feasibility:** A single frontal source photo + `HyperSwap 1c` + 4-level Metal Laplacian pyramid achieves `0.75–0.82` ArcFace identity similarity immediately with zero training (`21.7 ms` Natural or `112.6 ms` GFPGAN 512).
2. **Perceptual Sharpness vs. GAN Spectral Fingerprint:** `GFPGAN 1.4` doubles face resolution (`256 -> 512px`) and recovers steep-yaw geometry (`4/4 PASS` on Target 1), but its StyleGAN2 prior consistently reduces ViT authenticity by `5–9%` (and up to `20%` on unseen faces). Lowering `enhancer_blend` or switching to `Natural` recovers natural sensor texture.
3. **Why Multi-View PoseBank (`σ = 0.35`) Matters:** Gaussian RBF angular interpolation over `(Yaw, Pitch)` shifts the 512-D conditioning embedding in `0.01 ms/frame` without retraining; paired with FaceLift 3DGS (`modal_workers/eval_facelift_3dgs.py`, ~5.5s on H100), a single frontal photo can be lifted into 7 consistent views.
4. **Why Fine-Tuning Still Wins on Ocular & Domain-Shift Details:** A 512-D recognition vector encodes global facial geometry better than iris chroma or eyelid crease geometry; persona fine-tuning (`v10.4`) eliminates `EYELID_HALO` and compresses iris color error (`-10.3 -> -3.1`).
