# Defensive KYC & Biometric Verification Architecture Research (v2)

**Scope:** Strictly defensive biometric verification, presentation attack detection (PAD), injection attack detection (IAD), face image quality assessment (FIQA), and anti-deepfake forensics for `verify_suite/` and the in-app **KYC Check** lab.

---

## 1. Industry Standards & Production Architecture Synthesis

### 1.1 ISO/IEC 30107-3 (PAD Level 1/2) & CEN/TS 18099 (IAD)
- **Presentation Attack Detection (PAD — ISO/IEC 30107-3):** Evaluates resistance to physical artifacts placed in front of a real camera lens (Level 1: prints & consumer screen replays; Level 2: curved 3D masks, high-res displays, articulated replicas) via **APCER** (Attack Presentation Classification Error Rate) and **BPCER** (Bona Fide Presentation Classification Error Rate).
- **Injection Attack Detection (IAD — CEN/TS 18099):** Addresses software-level stream substitution (virtual cameras, emulators, hooked `getUserMedia` / native camera APIs, MitM media swapping) that bypass the physical camera sensor entirely. Pixel-only liveness models cannot catch high-quality stolen video injected directly into the pipeline; defense requires verifying **capture provenance** alongside image content.

### 1.2 ISO/IEC 29794-5 & BSI OFIQ (Face Image Quality Assessment)
- **ISO/IEC 29794-5** (reference implementation: **BSI OFIQ**) defines objective face quality sub-components prior to or alongside biometric matching:
  - **Illumination Mean (IM) & Uniformity (IU):** Detects underexposure, overexposure, and harsh directional side shadows across left vs. right cheeks.
  - **Glare & Specular Highlights:** Detects clipped specular regions on oily skin or eyeglasses that obscure landmarks and pores.
  - **Neutral Expression:** Detects non-neutral expressions (wide smiling, open mouth, closed eyes) that distort facial geometry relative to canonical ID reference photos.
  - **Occlusion / Obfuscation:** Quantifies obstruction by sunglasses, heavy glasses, masks, hair, or headwear (`BiSeNet` semantic parsing classes).
  - **Sharpness / Focus:** Rejects motion-blurred frames via Laplacian focus variance before scoring.
- Thresholds are profile-specific (enrollment vs. instantaneous probe) rather than hardcoded universally in the standard.

### 1.3 WithPersona Published Defense-in-Depth KYC Architecture (`withpersona.com` / `docs.withpersona.com`)
Public engineering articles and official documentation from Persona highlight five core architectural principles for production identity verification:
1. **Defense-in-Depth Across Tiers (Never Single-Model):** Combine **Device/Hardware Integrity** (camera sensor metadata such as exposure, ISO, white balance; emulator/root/virtual-camera detection), **Application/Runtime Integrity** (hooking, tampering), **Network & Behavioral Telemetry** (completion speed, robotic cadence, retry bursts), **Population/Graph & Velocity Link Analysis** (multi-hop reuse of face embeddings, devices, or templates across accounts), and **Multi-Modal Biometric Content Analysis**.
2. **Sensor Metadata > Camera Labels Alone:** Virtual-camera label blocklists catch naive setups, but missing or frozen hardware camera metadata (exposure, ISO, white balance) combined with behavioral and biometric cues provides a much stronger injection signal with fewer false positives.
3. **Independently Versioned Granular Checks:** Persona separates Selfie Verification into independent checks — *Pose*, *Clarity/Quality*, *Obfuscation*, *Liveness*, *Age Estimation*, *Face Comparison*, and *Suspicious/Risk Signals* — so risk workflows can score and act on each dimension independently.
4. **Composite Multi-Angle Capture:** Default three-point (`center`, `left`, `right`) or expanded multi-angle captures expose 2D/warped artifacts that stay hidden in frontal-only frames.
5. **Dynamic Flow / Progressive Friction:** Assign a **Risk Tier** (`LOW` / `MEDIUM` / `HIGH`) to route low-risk bona fide users smoothly while triggering step-up challenges (3D proximity, randomized head poses, active color flash, or manual review) when risk signals fire.

---

## 2. SOTA Defensive Algorithm Survey (Local CPU/ONNX Feasibility)

| Verification Layer | Algorithm / Technique | Attack Class Blocked | Local Apple Silicon Cost | Status in `verify_suite/` |
|---|---|---|---|---|
| **Pre-Capture FIQA** | ISO 29794-5 / OFIQ (`L*` mean, L/R cheek shadow asymmetry, glare %, EAR/MAR neutral expression, BiSeNet headwear/mask/glasses, Laplacian focus) | Low-quality/glare/occluded probes & bad-lighting evasion | `< 2 ms` (reuses loaded `2d106det` + `BiSeNet`) | **Upgrading in v2** |
| **Active Randomized Challenge** | Per-session shuffled directional pose sectors (`Left/Right/Up/Down`) + server-verified chronological timestamp & angular attainment check | Pre-recorded fixed-order head-turn replay videos | `< 1 ms` | **Upgrading in v2** |
| **Active 3D Proximity (L2b)** | `Move Away / Move Closer` projective foreshortening (`Δ(nose_w/cheek_w)`) + `1k3d68` 3D landmark depth relief (`nose_z` vs cheeks) | 2D screen/photo zoom & flat affine scaling | `< 3 ms` (reuses `buffalo_l` `1k3d68` + `2d106det`) | **Wiring & Upgrading in v2** |
| **Active 3D Color Flash (L2a)** | Randomized 5-color high-saturation NDSS 2018 Von Kries RGB sync + 3D Lambertian multi-ROI spread | Un-flashed replays, 2D screens, flat masks | `~25 ms` | Existing (hardened) |
| **Passive PAD (L2c)** | `MiniFASNetV2` (`2.7x` + `4.0x` multi-scale context) + 2D FFT screen-moiré periodic peak detector | Printed photos, LCD/OLED moiré, phone bezel replays | `~18 ms` | **Upgrading in v2** |
| **Deepfake & Face-Swap Forensics** | Dual-scale `Deep-Fake-Detector-v2` ViT + **NPR** (Neighboring Pixel Relationships 2×2 upsampling residual, CVPR 2024) + Interior-vs-Exterior face/neck high-frequency residual mismatch | GAN/diffusion deepfakes & 256/512px warped face-swaps | `~35 ms` | **Upgrading in v2** |
| **Physiological rPPG** | Unsupervised **POS** (Plane-Orthogonal-to-Skin) cardiac pulse (`0.75–3.2 Hz`) with frequency-domain **SNR quality gatekeeper** | Static photos, video replays, synthetic faces without pulse | `~4 ms` (when ≥20 burst frames supplied) | **Adding in v2** |
| **Behavioral, Sensor & Velocity IAD** | Hardware sensor metadata telemetry + active constraint probe + `rVFC` cadence + timing-jitter / robotic-cadence check + SQLite **Velocity & 1:N Cluster Link Analysis** | Virtual cameras, API hooks, automated farms, template reuse | `< 3 ms` | **Upgrading in v2** |
| **Dual 1:1 Identity (L3)** | `ArcFace` (`w600k_r50`) + `AdaFace IR-50` across all captured angles (mean + worst-pose gate) | Impostors & side-profile identity collapse | `~40 ms` | Existing |

---

## 3. Defensive KYC v2 Architecture (9-Gate 100-Point Scorecard + Risk Tiering)

1. **`identity` (28 pts)** — Dual 1:1 `ArcFace` + `AdaFace` (mean + strict multi-angle worst-pose gate).
2. **`fiqa` (8 pts)** — ISO/IEC 29794-5 Face Image Quality & Compliance (illumination mean & L/R shadow uniformity, specular glare, Laplacian focus, neutral expression EAR/MAR, BiSeNet headwear/glasses/mask occlusion).
3. **`pad` (14 pts)** — Multi-Scale Passive PAD (`MiniFASNetV2` `2.7x` + `4.0x` context fusion + 2D FFT screen-moiré detector).
4. **`deepfake` (12 pts)** — Neural ViT (`Deep-Fake-Detector-v2`) + **NPR** 2×2 upsampling residual & interior-vs-exterior high-frequency noise consistency.
5. **`zoom_3d` (10 pts when active)** — Active 3D Proximity & Pinhole Perspective (`Move Away / Move Closer` foreshortening delta + `1k3d68` 3D Z-relief).
6. **`flash` (10 pts when active)** — Randomized 5-Color 3D Lambertian Reflectance (NDSS 2018).
7. **`challenge` (8 pts when active)** — Server-Verified Randomized Pose Challenge (chronological order, angular attainment, Left↔Right yaw span, human cadence check).
8. **`demographics` (5 pts)** — Age & Gender Consistency.
9. **`ocular_skin` (10 pts)** — FISWG Ocular/Iris/Eyelid + Skin Tone, 33-pt Jaw Silhouette & Neck/Ear Seam Forensics.

Plus **Persona-style Risk Engine Outputs**:
- `risk_tier`: `LOW` | `MEDIUM` | `HIGH`
- `recommended_action`: `APPROVE` | `STEP_UP_CHALLENGE` | `MANUAL_REVIEW` | `REJECT`
- `velocity_cluster`: SQLite 1:N dedupe + rolling 5-minute submission velocity / cluster match telemetry
- `rppg`: POS cardiac pulse BPM + SNR (when ≥20 temporal frames are available, otherwise `SKIPPED` / `LOW_SNR` without false rejection)

**Runs / Infra Cost:** Zero new external services, zero paid APIs, zero extra background daemons, and zero extra model downloads — runs 100% locally in the existing lazy `kyc_worker.py` on existing ONNX models (`buffalo_l` incl. `1k3d68` & `2d106det`, `bisenet_resnet_18`, `minifasnet_v2`, `adaface_ir50`, `deepfake_detector_v2`).
