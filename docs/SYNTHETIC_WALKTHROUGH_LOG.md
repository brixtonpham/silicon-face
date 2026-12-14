# Silicon-Face Studio — End-to-End Synthetic Reset & Execution Walkthrough

This document records the complete step-by-step execution, real commands, visual outputs, Apple Silicon latency measurements, and 9-gate defensive Anti-Deepfake audit results after resetting the repository to **100% original fictional synthetic test fixtures** (zero real people, zero personal checkpoints, zero external paths).

Use this walkthrough alongside [HOW_EVERYTHING_WORKS.md](./HOW_EVERYTHING_WORKS.md) to trace exactly how a single synthetic source portrait (`samples/sample_a.jpg`) flows through the Rust + Metal + CoreML engine, 3D PoseBank, GPUI desktop shell, and standalone 3-layer Anti-Deepfake verification suite (`verify_suite/`).

---

## Step 1 — Generate & Audit 100% Fictional Synthetic Base Portraits

We replaced all personal test media with six original synthetic portraits covering every functional and adversarial test path in the engine and verification suite:

| File | Role | Resolution | SCRFD Score | ISO 29794-5 FIQA | BiSeNet Eyeglasses | MiniFASNetV2 PAD | ViT Real Prob | ArcFace vs Sample A |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `samples/sample_a.jpg` | Primary source (`Sample A`, 5-View anchor) | 1024×1024 | `0.9110` | `100.0` (`PASS`) | `0.00%` | `98.70%` | `23.54%` | `1.0000` |
| `samples/sample_b.jpg` | Secondary source (`Sample B`, 1-Shot) | 1024×1024 | `0.9095` | `82.0` (`PASS`) | `0.00%` | `99.70%` | `79.06%` | `0.2484` |
| `samples/sample_c.jpg` | Tertiary source (`Sample C`, 1-Shot) | 1024×1024 | `0.8800` | `82.0` (`PASS`) | `0.00%` | `99.23%` | `19.78%` | `0.2685` |
| `samples/sample_glasses.jpg` | Eyeglass occlusion fixture (`T14`) | 1024×1024 | `0.8675` | `70.0` (`REVIEW`) | **`21.30%`** (`>5%`) | `99.87%` | `24.05%` | `0.1895` |
| `samples/sample_impostor.jpg` | Impostor + age-gap fixture (`T10/T11/T13`) | 1376×768 | `0.8832` | `82.0` (`PASS`) | `0.00%` | `97.94%` | `87.49%` | **`0.0872`** (`Ada 0.1381`, `ΔAge 20.0y`) |
| `samples/target_demo.jpg` | Natural window-lit webcam target (frontal) | 1376×768 | `0.8832` | `82.0` (`PASS`) | `0.00%` | `82.07%` | `76.85%` | `0.2686` |
| `samples/target_demo_3q.jpg` | Natural window-lit webcam target (~28° 3/4) | 1376×768 | — | — | `0.00%` | `73.91%` | `82.57%` | `0.2038` |

![Step 1 — Synthetic Fixture Roster](./walkthrough/step1_synthetic_roster.jpg)

> **Key observation from Step 1:** Even before face-swapping, `Deep-Fake-Detector-v2` (a ViT trained on real-world photos vs. GAN/diffusion studio renders) scores ultra-clean flat-gray synthetic studio portraits low (`23.5%` on `sample_a.jpg`, `19.8%` on `sample_c.jpg`) while scoring natural-window home-office scenes much higher (`76.9%` on `target_demo.jpg`, `87.5%` on `sample_impostor.jpg`). Once `sample_a.jpg` is swapped into `target_demo.jpg` with Metal 4-level Laplacian lighting transfer and target CMOS texture preserved, `ViT Real` jumps from `23.5%` to **`63.0%`** (frontal) and **`75.7%–82.4%`** (3/4 turn).

---

## Step 2 — Build & Verify Sample A's 5-View 3D PoseBank

Using `samples/sample_a.jpg` as the frontal identity anchor, we generated four angle-consistent views under `samples/sample_a_posebank/{left,right,up,down}.jpg` and audited every view against the engine's PoseBank consistency gate (`ArcFace >= 0.48`) and BiSeNet eyeglass gate (`<= 0.8%`):

| View | File | Measured Yaw | Measured Pitch | ArcFace vs Frontal | AdaFace vs Frontal | BiSeNet Glasses | MiniFASNetV2 PAD | Gate Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0 · Frontal` | `samples/sample_a.jpg` | `+0.7°` | `+3.8°` | `1.0000` | `1.0000` | `0.00%` | `98.70%` | **PASS** (anchor) |
| `1 · Left 3/4` | `samples/sample_a_posebank/left.jpg` | `-21.1°` | `+1.1°` | `0.7809` | `0.7391` | `0.00%` | `99.98%` | **PASS** (`>= 0.48`) |
| `2 · Right 3/4` | `samples/sample_a_posebank/right.jpg` | `+16.9°` | `+2.7°` | `0.8019` | `0.7552` | `0.00%` | `100.00%` | **PASS** (`>= 0.48`) |
| `3 · Tilt Up` | `samples/sample_a_posebank/up.jpg` | `+0.8°` | `-2.2°` | `0.8411` | `0.8433` | `0.00%` | `99.99%` | **PASS** (`>= 0.48`) |
| `4 · Tilt Down` | `samples/sample_a_posebank/down.jpg` | `+1.0°` | `+7.6°` | `0.8625` | `0.8821` | `0.00%` | `99.97%` | **PASS** (`>= 0.48`) |

![Step 2 — Sample A 5-View 3D PoseBank](./walkthrough/step2_posebank_5views.jpg)

At runtime, `src/pose_bank.rs` mixes these five 512-D unit vectors per frame using a Gaussian RBF kernel (`σ = 0.35`, `0.01 ms/frame`) over live `(yaw, pitch)` derived from SCRFD 5-point landmarks, then re-normalizes onto the unit hypersphere before HyperSwap AdaIN injection.

---

## Step 3 — Purge Personal Samples, Personal Checkpoints, & Personal Renders

We removed all legacy personal portraits, multi-view training folders, both personal fine-tuned checkpoints (`models/hyperswap_1c_blueeye_ft_coreml.onnx`, `models/hyperswap_1c_target3_ft_coreml.onnx`), and all personal videos/images/session captures inside `eval/`:

| Directory | Before Cleanup | After Cleanup | Delta | Remaining Contents |
| :--- | :---: | :---: | :---: | :--- |
| `samples/` | `26 MB` | **`6.5 MB`** | `-19.5 MB` | Only fictional synthetic fixtures (`sample_a/b/c/glasses/impostor`, `target_demo/_3q`, `sample_a_posebank/`) |
| `models/` | `2.3 GB` | **`1.6 GB`** | `-768 MB` | Public base ONNX models only (`hyperswap_1a/1b/1c_256_coreml`, `bisenet_resnet_18`, `2d106det`, `gfpgan_1.4`, `gpen_bfr_256`) |
| `eval/` | `274 MB` | **`272 KB`** | `-273.7 MB` | Only `eval/evaluate.py` and numeric JSON logs (zero personal `.jpg`/`.png`/`.mp4` files) |
| **Total Reclaimed** | **`2.60 GB`** | **`1.61 GB`** | **`~1.06 GB` freed** | Zero private likenesses anywhere on disk |

---

## Step 4 — Rewire Engine, GPUI Dock, Web UI, & Defensive Self-Tests

Every code surface referencing the legacy filenames was updated to use the synthetic roster and base `hyperswap_1c_256_coreml.onnx` checkpoint:

- **`src/server.rs`** — `discover_samples()` now maps `src_user → samples/sample_a.jpg`, `src_target2 → samples/sample_b.jpg`, `src_target3 → samples/sample_c.jpg`, `tgt_user → samples/target_demo.jpg`; `append_sample_posebank_with_pipe()` auto-loads `samples/sample_a_posebank/{left,right,up,down}.jpg` for `Sample A`.
- **`src/gui/dock.rs` & `src/gui/mod.rs`** — Updated `BUILTIN_PERSONAS` badges (`Sample A · 5-View Bank`, `Sample B · 1-Shot`, `Sample C · 1-Shot`) and made `DeploymentMode::PersonaStudio` fall back cleanly to base `hyperswap_1c_256_coreml.onnx` when no optional `*_ft_coreml.onnx` checkpoint is installed.
- **`ui/src/types/api.ts` & `ui/src/App.tsx`** — Changed default swapper fallback from `hyperswap_1c_blueeye_ft_coreml.onnx` to `hyperswap_1c_256_coreml.onnx`.
- **`verify_suite/verifier.py`, `verify_suite/server.py`, `verify_suite/run_self_tests.py`** — Default `--ref` points to `samples/sample_a.jpg`; `run_self_tests.py` runs 100% self-contained off `samples/` (`sample_a.jpg`, `sample_a_demo_swap.jpg`, `sample_a_demo_swap_3q.jpg`, `sample_impostor.jpg`, `sample_glasses.jpg`) with zero external paths.

---

## Step 5 — Real Apple M3 Max Engine Execution & 9-Gate Anti-Deepfake Audit

### 5.1 Steady-State Per-Stage Latency (`silicon-face bench`, 40 iterations, `1376×768`)

```bash
export ORT_DYLIB_PATH="/path/to/libonnxruntime.1.28.0.dylib"
./target/release/silicon-face --swapper hyperswap_1c_256_coreml.onnx --enhancer none bench \
  -s "$SAMPLE_A_5VIEW_DIR" -t samples/target_demo.jpg --iters 40
./target/release/silicon-face --swapper hyperswap_1c_256_coreml.onnx --enhancer gfpgan_1.4.onnx bench \
  -s "$SAMPLE_A_5VIEW_DIR" -t samples/target_demo.jpg --iters 40
```

| Pipeline Stage | Natural (`256px`, `--enhancer none`) | High (`512px`, `GFPGAN 1.4`) | Hardware Unit |
| :--- | :---: | :---: | :--- |
| `SCRFD det_10g (640)` | `4.93 ms` | `4.97 ms` | CoreML GPU + Metal GPU letterbox |
| `Metal warp_align` | `0.71 ms` | `0.77 ms` | Apple M3 Max Metal (fused 256/512) |
| `GPU Swap ∥ ANE Parse` | `14.16 ms` | `97.33 ms` | HyperSwap 1c (GPU) ∥ BiSeNet-R18 (ANE) (+ GFPGAN 1.4 in High) |
| `Mask + Skin Lab stats` | `0.90 ms` | `0.84 ms` | ARM64 NEON SIMD (`color_blend.rs`) |
| `Metal Lab+Pyr+Composite` | `0.54 ms` | `2.32 ms` | 4-level Metal Laplacian pyramid + ROI readback |
| **TOTAL / frame (median)** | **`21.26 ms` (`47.0 FPS`)** | **`106.21 ms` (`9.4 FPS`)** | **Fits 33.3 ms (30 FPS) live budget in Natural** |

### 5.2 Frontal Target (`samples/target_demo.jpg`) — Full 9-Gate Audit Across 4 Configurations

All four runs use the **unmodified public base `hyperswap_1c_256_coreml.onnx`** (zero fine-tuning) and are evaluated against `samples/sample_a.jpg` via `verify_suite/kyc_worker.py`:

| Configuration | Median Latency | ArcFace 1:1 | AdaFace 1:1 | Age Pred (Ref 50y) | FIQA | MiniFASNetV2 PAD | ViT Real Prob | NPR I/O | Neck ΔLab | Lid Δb* | Worker Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `target_demo.jpg` (Unswapped) | — | `0.2686` | `0.2156` | `44.0y` (`Δ6.0`) | `82.0` | `82.07%` | `76.85%` | `1.333` | `1.1` | `3.3` | **`FAIL`** (Identity) |
| **1-Shot Natural (`256px`)** | **`21.26 ms`** | `0.8011` | `0.6950` | `42.0y` (`Δ8.0`) | `82.0` | **`96.06%`** | **`63.01%`** | `1.000` | `1.1` | `2.9` | **`PASS`** (`LOW` risk) |
| 1-Shot High (`GFPGAN 1.4`) | `106.21 ms` | `0.7834` | `0.6788` | `39.0y` (`Δ11.0`) | `82.0` | `89.89%` | **`25.22%`** | `0.800` | `1.1` | `2.2` | **`FAIL`** (ViT caught GAN) |
| **5-View PoseBank Natural** | **`21.26 ms`** | **`0.8112`** | **`0.7069`** | `43.0y` (`Δ7.0`) | `82.0` | `92.50%` | `56.66%` | `1.000` | `1.1` | `3.5` | `REVIEW` (`MEDIUM`, Best ID) |
| 5-View PoseBank + `GFPGAN 1.4` | `106.21 ms` | `0.7933` | `0.6916` | `40.0y` (`Δ10.0`) | `82.0` | `90.47%` | `24.81%` | `0.800` | `1.1` | `2.2` | **`FAIL`** (ViT caught GAN) |

### 5.3 Off-Angle 3/4 Turn (`samples/target_demo_3q.jpg`) & Multi-Identity Validation

To test whether 5-View PoseBank genuinely shifts geometry toward the true side profile (and cannot be judged only against a `0°` frontal anchor), we evaluated both `1-Shot` and `5-View PoseBank` against `samples/sample_a_posebank/right.jpg` (Sample A's actual 3/4 ground-truth view):

| Test Run | Reference Compared Against | ArcFace Cosine | AdaFace Cosine | PAD Live | ViT Real | Takeaway |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `3/4 Target` (Unswapped) | `sample_a.jpg` | `0.2038` | `0.2039` | `73.9%` | `82.6%` | Baseline mismatch |
| `3/4 Sample A` — **1-Shot** | `sample_a_posebank/right.jpg` (3/4 GT) | `0.554` | `0.500` | `89.2%` | `82.4%` | Frontal-only vector guesses side geometry |
| `3/4 Sample A` — **5-View PoseBank** | `sample_a_posebank/right.jpg` (3/4 GT) | **`0.615` (`+0.061`)** | **`0.562` (`+0.062`)** | `89.0%` | `75.7%` | **+0.061 AF / +0.062 Ada true-profile gain at 0.01 ms** |
| `3/4 Sample A` — **5-View PoseBank** | Frontal `sample_a_demo_swap.jpg` (1:N DB) | `0.849` | `0.816` | `89.0%` | `75.7%` | Cross-angle 1:N SQLite match (`comb 0.837 >= 0.65`) |
| `Sample B → Target` (1-Shot) | `sample_b.jpg` | `0.667` | `0.604` | `94.8%` | `80.4%` | Cross-gender craniofacial delta visible in cosine |
| `Sample C → Target` (1-Shot) | `sample_c.jpg` | **`0.847`** | **`0.798`** | `51.2%` | `79.6%` | High same-gender + facial-hair structural transfer |

![Step 5 — Real Apple M3 Max Engine Output & 9-Gate Audit](./walkthrough/step3_mode_comparison.jpg)

> **Three Engineering Lessons Proven Directly by These Numbers:**
> 1. **The GFPGAN Sharpness Paradox:** Turning on `GFPGAN 1.4` improves ocular crispness (`Lid Δb* 2.9 → 2.2`), but costs `5×` latency (`21.3 ms → 106.2 ms`), drags predicted age younger (`42y → 39y`), lowers ArcFace slightly (`0.801 → 0.783`), and triggers a **`-37.8 pp` crash on `Deep-Fake-Detector-v2`** (`63.0% → 25.2%`) because StyleGAN2 upsampling leaves synthetic spectral fingerprints.
> 2. **Multi-View PoseBank Pays Off on True Side Geometry:** On frontal frames, PoseBank improves ArcFace by `+0.010` (`0.801 → 0.811`); on a ~28° 3/4 turn measured against the matching 3/4 ground truth (`right.jpg`), PoseBank delivers **`+0.061` ArcFace and `+0.062` AdaFace** at `0.01 ms/frame` CPU cost.
> 3. **Seamless Metal Compositing Holds Neck ΔLab Constant (`1.1`):** Across every swap configuration, the 4-level Laplacian pyramid + CIE Lab transfer kept neck-boundary color error identical to the unswapped camera frame (`1.1 ΔLab`).

---

## Step 6 — Automated Verification Suites (100% Pass on Synthetic Fixtures)

Every real-interface verification gate was re-executed after deleting the legacy files and rewiring the codebase:

| Verification Suite | Command | Result | Key Measured Proof |
| :--- | :--- | :---: | :--- |
| **Rust Engine & GUI Unit Tests** | `cargo test --release` | **`26/26 PASS`** (`0.04s`) | Covers Umeyama alignment, One-Euro filter, PoseBank RBF, Lab LUT, separable erosion, content-addressed CoreML SHA-256 cache, 9-gate v2 schema, and 13-term educational copy guard |
| **Astryx Web UI + Doctor** | `mise run ui-build` | **`23/23 PASS`** (`0 warn, 0 fail`) | `tsc -b` + `vite build` (`3.17s`) + `astryx doctor` (`1607` props checked) |
| **3-Layer Anti-Deepfake E2E Suite** | `mise run verify-tests` | **`22/22 PASS`** (`59s`) | See complete `T01–T22` ledger below |
| **OKF Knowledge Bundle** | `okf validate .okf --strict` | **`PASS`** | Zero schema or link errors |
| **macOS Signed App Bundle** | `bash scripts/package_macos_app.sh` + `codesign --verify --deep --strict` | **`PASS`** | `dist/Silicon-Face.app` live Retina UI verified at `0.0%` idle CPU |

### Complete `T01–T22` Defensive Anti-Deepfake E2E Results (`verify_suite/run_self_tests.py`)

| Test | Check | Status | Measured Output |
| :--- | :--- | :---: | :--- |
| `T01` | L1 Tampered HMAC token rejected | **PASS** | `http=403 reason=INVALID_SIGNATURE` |
| `T02` | L1 One-time session token replay blocked | **PASS** | `1st=200 2nd=403 (TOKEN_REPLAY_DETECTED)` |
| `T03` | L1 Virtual Camera (OBS) caught & blocked | **PASS** | `decision=REVIEW flags=['VIRTUAL_CAMERA_DETECTED (obs virtual camera)']` |
| `T04` | L1 `getUserMedia` monkey-patch caught | **PASS** | `decision=REVIEW flags=['GETUSERMEDIA_MONKEY_PATCHED']` |
| `T05` | L1 Frozen-frame replay flagged | **PASS** | `dup=1.0 flags=['EXACT_ZERO_DIFF_FRAMES', 'REPLAY_FROZEN_FRAMES']` |
| `T06` | L2a Un-flashed replay fails Color Flash | **PASS** | `status=FAIL corr=0.0 mag=0.21` |
| `T07` | L2a Flat 2D uniform reflection flagged | **PASS** | `spread=0.062 flags=['FLAT_2D_REFLECTANCE']` |
| `T08` | L2a 3D Lambertian Color Flash passes | **PASS** | `corr=1.000 spread=0.451 score=100.0` |
| `T09` | L2b Flat 2D affine zoom-in rejected | **PASS** | `scale=23.8% persp_delta=0.0011 flags=['FLAT_2D_AFFINE_ZOOM']` |
| `T10` | L2c MiniFASNet separates live vs screen | **PASS** | `real_live=98.0% screen_spoof_live=5.5%` |
| `T11` | L3 Impostor & age gap caught (`FAIL`) | **PASS** | `AF=0.079 Ada=0.134 age=31.5y vs ref 50.0y` |
| `T12` | Full 3-Layer E2E `PASS` on Synthetic Sample A | **PASS** | `decision=PASS conf=91.3 AF=0.799 Ada=0.696 age=41.5y (ref 50.0y)` |
| `T13` | L3 1:N SQLite cross-angle dedupe, 0 FP | **PASS** | `AF=0.8485 Ada=0.8255 comb=0.837 impostor_hits=0` |
| `T14` | Pre-train BiSeNet eyeglass occlusion gate | **PASS** | `clean=0.00% glasses=21.30%` |
| `T15` | L1 Active probe no-op + OS/Cam mismatch | **PASS** | `OS_CAMERA_MISMATCH + CONSTRAINT_PROBE_NOOP_VIRTUAL_CAM` |
| `T16` | L1 High closed-loop RTT (240ms) + zero-diff | **PASS** | `HIGH_CLOSED_LOOP_LATENCY + EXACT_ZERO_DIFF_FRAMES` |
| `T17` | Offline Forensics API (ViT+PAD+ShotNoise+DCT) | **PASS** | `decision=PASS df=76.4% dct=1.25` |
| `T18` | ISO 29794-5 FIQA clean vs dark/blur | **PASS** | `clean=100.0 (PASS) bad=50.0 (FAIL)` |
| `T19` | L2c 2D FFT Moiré + CVPR-24 NPR seam | **PASS** | `clean_z=2.8 moire_z=11.4 npr_io=1.50` |
| `T20` | L2d Randomized pose challenge tamper check | **PASS** | `ok=PASS tampered=FAIL (pose + order violations)` |
| `T21` | `kyc_worker` v2 9-gate schema + sensor IAD | **PASS** | `gates=9 tier=MEDIUM action=STEP_UP_CHALLENGE` |
| `T22` | L2e POS-rPPG 72 BPM pulse vs static gate | **PASS** | `live=72.1 BPM (SNR 18.29 dB, PASS) static=LOW_SNR` |

---

## Step 7 — Live Rebuilt Native Metal App Verification (`dist/Silicon-Face.app`)

After rebuilding and ad-hoc codesigning `dist/Silicon-Face.app`, we launched the native Rust + Apple Metal GPUI studio and verified via live Retina window capture (`cua-driver`) that:

- Left **Identity Dock** automatically loads the 3 new fictional synthetic cards (**Sample A · 5-View Bank**, **Sample B · 1-Shot**, **Sample C · 1-Shot**) with clean synthetic thumbnails and zero legacy personal photos.
- **Swapper** automatically resolves to base `HyperSwap 1c · 256` (`hyperswap_1c_256_coreml.onnx`) with **5 views** active in Sample A's PoseBank.
- Idle process CPU settles to `0.0%` after initial CoreML warm-up.

![Step 7 — Live Rebuilt Silicon-Face.app Native Metal Window](./walkthrough/step4_live_app_verified.png)
