#!/usr/bin/env python3
"""
Warm JSON-lines stdio worker for Silicon-Face Studio's built-in Anti-Deepfake Lab (v2).

Lazy-spawned by `silicon-face` Rust engine on first forensic evaluation request and cleanly
terminated when the app exits. Runs 9 ISO/IEC 30107-3, ISO/IEC 29794-5 (FIQA), CEN/TS 18099 (IAD),
and risk-tiered defense-in-depth checks locally on CPU/ONNX with zero external services:
  1. 1:1 Dual Identity (ArcFace + AdaFace, multi-angle mean + worst-pose gate)
  2. ISO/IEC 29794-5 Face Image Quality & Compliance (lighting, shadow asym, glare, focus, EAR/MAR, occlusion)
  3. Multi-Scale Passive PAD (MiniFASNetV2 2.7x + 4.0x context + 2D FFT screen-moire detector)
  4. Anti-Deepfake Neural ViT + NPR Interior-vs-Exterior Seam Forensics
  5. Active 3D Proximity & Pinhole Perspective (Move Closer / Away + 1k3d68 3D Z-relief)
  6. Active 3D Color Flash Reflectance (NDSS 2018 randomized 5-color Lambertian spread)
  7. Server-Verified Randomized Pose Challenge & Behavioral Cadence
  8. Demographic Age & Gender Consistency
  9. FISWG Ocular, Iris, Skin Tone, 33-pt Jaw Silhouette & Neck/Ear Seam
  + Optional POS-rPPG biological pulse (with SNR quality gate) & SQLite Velocity/Cluster analysis.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

warnings.filterwarnings("ignore")

import cv2
import numpy as np

cv2.setNumThreads(2)

SUITE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SUITE_DIR))

from verifier import ThreeLayerBiometricVerifier, estimate_pitch, estimate_yaw  # noqa: E402


def _load_bgr(path: str) -> np.ndarray | None:
    if not path or not os.path.exists(path):
        return None
    return cv2.imread(path)


def evaluate_request(v: ThreeLayerBiometricVerifier, req: dict) -> dict:
    t0 = time.time()
    mode = str(req.get("mode", "quick"))
    ref_path = str(req.get("ref_path", ""))
    neutral_paths = list(req.get("neutral_paths") or [])
    pose_paths = dict(req.get("pose_paths") or {})
    zoom_paths = list(req.get("zoom_paths") or [])
    flash_paths = list(req.get("flash_paths") or [])
    burst_paths = list(req.get("burst_paths") or [])
    color_seq = list(req.get("color_sequence") or [])
    timestamps_ms = [float(x) for x in (req.get("timestamps_ms") or [])]
    flash_timestamps_ms = [float(x) for x in (req.get("flash_timestamps_ms") or [])]
    burst_timestamps_ms = [float(x) for x in (req.get("burst_timestamps_ms") or [])]
    challenge_order = [str(x) for x in (req.get("challenge_order") or [])]
    pose_timestamps_ms = {str(k): float(val) for k, val in (req.get("pose_timestamps_ms") or {}).items()}
    client_signals = req.get("client_signals") or {}
    device_hash = str(client_signals.get("device_hash") or "")
    track_velocity = bool(req.get("track_velocity", False))

    ref_bgr = _load_bgr(ref_path)
    if ref_bgr is None:
        return {"ok": False, "error": "Reference portrait missing — load a source subject first."}
    ref_faces = v.app.get(ref_bgr)
    if not ref_faces:
        return {"ok": False, "error": "No face detected in the loaded reference portrait."}
    ref_f = max(ref_faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    ref_arc = (ref_f.embedding / max(float(np.linalg.norm(ref_f.embedding)), 1e-6)).astype(np.float32)
    ref_ada = v.extract_adaface_emb(ref_bgr, ref_f.kps)
    ref_fp = v.extract_fiswg_and_photo(ref_bgr, ref_f)

    neutral_frames = [im for im in (_load_bgr(p) for p in neutral_paths) if im is not None]
    flash_frames = [im for im in (_load_bgr(p) for p in flash_paths) if im is not None]
    zoom_frames = [im for im in (_load_bgr(p) for p in zoom_paths) if im is not None]
    burst_frames = [im for im in (_load_bgr(p) for p in burst_paths) if im is not None]
    if not neutral_frames:
        return {"ok": False, "error": "No probe frames captured. Start Live camera or upload a photo first."}

    # Layer 1: Injection Attack Detection (IAD) & Sensor Metadata
    all_frames = neutral_frames + flash_frames
    if mode == "photo":
        l1 = {"status": "PASS", "score": 100.0, "dup_frame_ratio": 0.0, "flags": []}
    else:
        timing_ts = flash_timestamps_ms if len(flash_timestamps_ms) >= 4 else ([] if pose_paths else timestamps_ms)
        l1 = v.check_layer1_iad(client_signals, timing_ts, all_frames)

    # Layer 2a: Color Flash 3D Lambertian Reflectance (NDSS 2018)
    if mode == "full" and len(flash_frames) >= 3 and len(color_seq) >= 3:
        n_fl = min(len(flash_frames), len(color_seq))
        seq_dicts = [
            c if isinstance(c, dict) else {"rgb": [int(c[0]), int(c[1]), int(c[2])]}
            for c in color_seq[:n_fl]
        ]
        l2_flash = v.check_layer2_color_flash(neutral_frames[-1], flash_frames[:n_fl], seq_dicts)
    else:
        l2_flash = {
            "status": "SKIPPED",
            "score": None,
            "color_correlation": None,
            "lambertian_3d_spread": None,
            "flags": [],
        }

    # Layer 2b: Active 3D Proximity / Perspective Zoom Verification
    if len(zoom_frames) >= 3:
        l2_zoom = v.check_layer2_3d_zoom(zoom_frames)
    else:
        l2_zoom = {
            "status": "SKIPPED",
            "score": None,
            "scale_change_pct": 0.0,
            "persp_delta": 0.0,
            "nose_z_relief": 0.0,
            "flags": [],
        }

    # Layer 2e: Optional POS-rPPG physiological pulse (with SNR quality gate)
    rppg_res = (
        v.check_rppg_pos(burst_frames, burst_timestamps_ms)
        if len(burst_frames) >= 20
        else {"status": "SKIPPED", "bpm": None, "snr_db": None, "flags": []}
    )

    # Ordered biometric evaluation frames (5 distinct poses when guided, else neutral frames)
    ordered_poses = [
        (pname, _load_bgr(pose_paths[pname]))
        for pname in ("center", "left", "right", "up", "down")
        if pose_paths.get(pname)
    ]
    ordered_poses = [(pname, im) for pname, im in ordered_poses if im is not None]
    if len(ordered_poses) >= 3:
        eval_items: list[tuple[str | None, np.ndarray]] = [(pname, im) for pname, im in ordered_poses]
    else:
        eval_items = [(None, im) for im in neutral_frames]

    # Single-pass Multi-Scale PAD + Moire + ViT + NPR Seam + Dual 1:1 ID + ISO FIQA + FISWG + Demographics
    arc_sims, ada_sims, pad_lives, moire_zs, df_reals = [], [], [], [], []
    iris_bs, lid_dbs, lid_das, skin_abs = [], [], [], []
    b_dlabs, ffts, cnt_errs, ages, genders = [], [], [], [], []
    eye_glass_ratios, npr_ratios, lap_ratios, z_reliefs = [], [], [], []
    fp_records: list[dict] = []
    frontal_fps: list[dict] = []
    pose_scores: dict[str, dict] = {}
    mean_arc_vecs, mean_ada_vecs = [], []

    for pname, fr in eval_items:
        fs = v.app.get(fr)
        if not fs:
            if pname is not None:
                pose_scores[pname] = {
                    "detected": False,
                    "arcface": 0.0,
                    "adaface": 0.0,
                    "df_real_pct": 0.0,
                    "yaw_deg": 0.0,
                    "pitch_deg": 0.0,
                }
            continue
        f = max(fs, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        fp = v.extract_fiswg_and_photo(fr, f)
        pad = v.run_minifasnet_pad(fr, f.bbox)
        df_res = v.run_deepfake_detector(fr, f.bbox)
        arc = (f.embedding / max(float(np.linalg.norm(f.embedding)), 1e-6)).astype(np.float32)
        ada = v.extract_adaface_emb(fr, f.kps)
        af_sim = float(np.dot(ref_arc, arc))
        ada_sim = float(np.dot(ref_ada, ada))

        mean_arc_vecs.append(arc)
        mean_ada_vecs.append(ada)
        fp_records.append(fp)
        arc_sims.append(af_sim)
        ada_sims.append(ada_sim)
        pad_lives.append(float(pad["live_prob"]))
        moire_zs.append(float(pad.get("moire_peak_z", 0.0)))
        df_reals.append(float(df_res["real_prob"]))
        iris_bs.append(float(fp["iris_neg_b"]))
        lid_dbs.append(float(fp["lid_db"]))
        lid_das.append(float(fp["lid_da"]))
        skin_abs.append(fp["skin_lab"][1:])
        b_dlabs.append(float(fp["boundary_dlab"]))
        ffts.append(float(fp["fft_ratio"]))
        ages.append(float(fp["age"]))
        genders.append(int(fp["gender"]))
        eye_glass_ratios.append(float(fp.get("eyeglass_ratio", 0.0)))
        npr_ratios.append(float(fp.get("npr_io_ratio", 1.0)))
        lap_ratios.append(float(fp.get("lap_io_ratio", 1.0)))
        z_reliefs.append(float(fp.get("nose_z_relief", 0.0)))

        yaw_raw = estimate_yaw(f.kps)
        pitch_raw = estimate_pitch(f.kps)
        if abs(yaw_raw) < 0.24 and abs(pitch_raw) < 0.16:
            cnt_errs.append(float(np.mean(np.linalg.norm(fp["contour33"] - ref_fp["contour33"], axis=1))))
            frontal_fps.append(fp)

        if pname is not None:
            pose_scores[pname] = {
                "detected": True,
                "arcface": round(af_sim, 4),
                "adaface": round(ada_sim, 4),
                "df_real_pct": round(float(df_res["real_prob"] * 100.0), 1),
                "yaw_deg": round(float(yaw_raw * 62.0), 1),
                "pitch_deg": round(float(pitch_raw * 42.0), 1),
            }

    if not arc_sims:
        return {"ok": False, "error": "No face detected in captured selfie frame(s). Center your face in the oval and retry."}

    # ISO/IEC 29794-5 FIQA on frontal/center frames (falls back to all frames if none strictly frontal)
    fiqa = v.check_iso_fiqa(frontal_fps if frontal_fps else fp_records[:1])

    # Server-verified randomized pose challenge check
    challenge_res = v.check_challenge_and_behavior(challenge_order, pose_scores, pose_timestamps_ms)

    # Persona-style SQLite Velocity & Cluster Link Analysis
    probe_arc = np.mean(np.stack(mean_arc_vecs), axis=0)
    probe_arc /= max(float(np.linalg.norm(probe_arc)), 1e-6)
    probe_ada = np.mean(np.stack(mean_ada_vecs), axis=0)
    probe_ada /= max(float(np.linalg.norm(probe_ada)), 1e-6)
    velocity_res = v.dedupe.record_and_check_velocity(
        probe_arc,
        probe_ada,
        device_hash=device_hash,
        record=track_velocity,
    )

    m_arc = float(np.mean(arc_sims))
    m_ada = float(np.mean(ada_sims))
    m_pad = float(np.mean(pad_lives))
    m_moire = float(np.max(moire_zs)) if moire_zs else 0.0
    m_df_real = float(np.mean(df_reals)) if df_reals else 1.0
    m_npr_ratio = float(np.mean(npr_ratios)) if npr_ratios else 1.0
    m_lap_ratio = float(np.mean(lap_ratios)) if lap_ratios else 1.0
    m_z_relief = float(np.mean(z_reliefs)) if z_reliefs else 0.0
    m_iris = float(np.mean(iris_bs))
    m_lid_db = float(np.mean(lid_dbs))
    m_lid_da = float(np.mean(lid_das))
    m_skin_ab = np.mean(np.stack(skin_abs), axis=0)
    ref_skin_ab = ref_fp["skin_lab"][1:]
    skin_gap = float(np.linalg.norm(m_skin_ab - ref_skin_ab))
    m_bdlab = float(np.mean(b_dlabs))
    m_fft = float(np.mean(ffts))
    m_cnt = float(np.mean(cnt_errs)) if cnt_errs else 0.08
    m_age = float(np.mean(ages))
    ref_age = float(ref_fp["age"])
    age_gap = abs(m_age - ref_age)
    pred_gender = 1 if float(np.mean(genders)) >= 0.5 else 0
    ref_gender = int(ref_fp["gender"])
    gender_match = pred_gender == ref_gender
    iris_err = abs(m_iris - float(ref_fp["iris_neg_b"]))
    selfie_glass = float(np.mean(eye_glass_ratios))
    ref_glass = float(ref_fp.get("eyeglass_ratio", 0.0))

    # --- 9-Gate ISO-Aligned Defensive Scorecard (normalized to 100 pts) ---
    # 1. Dual 1:1 Identity (28 pts)
    s_id = float(
        np.clip((m_arc - 0.42) / (0.82 - 0.42), 0.0, 1.0) * 14.5
        + np.clip((m_ada - 0.38) / (0.78 - 0.38), 0.0, 1.0) * 13.5
    )
    # 2. ISO/IEC 29794-5 FIQA Quality & Compliance (8 pts)
    s_fiqa = float(np.clip(fiqa["score"] / 100.0, 0.0, 1.0) * 8.0)
    # 3. Multi-Scale Passive PAD + 2D FFT Moire (14 pts)
    moire_pen = 3.5 if m_moire > 9.5 else (1.5 if m_moire > 8.2 else 0.0)
    s_pad = float(np.clip(m_pad * 14.0 - moire_pen, 0.0, 14.0))
    # 4. Anti-Deepfake Neural ViT + NPR Seam Consistency (12 pts)
    npr_anom = (m_npr_ratio < 0.32) or (m_npr_ratio > 3.5)
    s_df = float(np.clip((m_df_real - 0.15) / (0.85 - 0.15), 0.0, 1.0) * 12.0 - (1.8 if npr_anom else 0.0))
    s_df = max(0.0, s_df)
    # 5. Active 3D Proximity / Pinhole Perspective Zoom (10 pts when active)
    if l2_zoom["score"] is not None:
        s_zoom = float(np.clip(l2_zoom["score"] / 100.0, 0.0, 1.0) * 10.0)
        zoom_max = 10.0
    else:
        s_zoom, zoom_max = 0.0, 0.0
    # 6. Active 3D Color Flash Reflectance (10 pts when active)
    if l2_flash["score"] is not None:
        s_flash = float(np.clip(l2_flash["score"] / 100.0, 0.0, 1.0) * 10.0)
        flash_max = 10.0
    else:
        s_flash, flash_max = 0.0, 0.0
    # 7. Randomized Pose Challenge & Cadence (8 pts when active)
    if challenge_res["score"] is not None:
        s_chal = float(np.clip(challenge_res["score"] / 100.0, 0.0, 1.0) * 8.0)
        chal_max = 8.0
    else:
        s_chal, chal_max = 0.0, 0.0
    # 8. Demographics: Age & Gender (5 pts)
    s_demo = float(
        np.clip(1.0 - max(0.0, age_gap - 2.0) / 14.0, 0.0, 1.0) * 3.5
        + (1.5 if gender_match else 0.0)
    )
    # 9. FISWG Ocular, Iris, Skin Tone & Jaw Seam (10 pts)
    ref_lid_tol = max(float(ref_fp["lid_db"]) + 1.2, 4.8)
    s_ocu_skin = float(
        np.clip(1.0 - iris_err / 10.0, 0.0, 1.0) * 3.0
        + np.clip(1.0 - max(0.0, m_lid_db - 2.0) / 7.0, 0.0, 1.0) * 1.5
        + np.clip(1.0 - max(0.0, skin_gap - 2.0) / 11.0, 0.0, 1.0) * 2.2
        + np.clip(1.0 - max(0.0, m_cnt - 0.05) / 0.12, 0.0, 1.0) * 1.8
        + np.clip(1.0 - max(0.0, m_bdlab - 4.0) / 14.0, 0.0, 1.0) * 1.5
    )

    raw_max = 28.0 + 8.0 + 14.0 + 12.0 + zoom_max + flash_max + chal_max + 5.0 + 10.0
    total_score = float(
        np.clip((s_id + s_fiqa + s_pad + s_df + s_zoom + s_flash + s_chal + s_demo + s_ocu_skin) / raw_max * 100.0, 0.0, 100.0)
    )

    # Hard & soft KYC flags + Persona-style Risk Tiering
    flags = []
    hard_fail = False
    soft_review = False

    if l1["flags"]:
        flags.extend(l1["flags"])
        if any(k in f for f in l1["flags"] for k in ("VIRTUAL_CAMERA", "MONKEY_PATCHED", "EXACT_ZERO_DIFF")):
            hard_fail = True
        else:
            soft_review = True
    if velocity_res["flags"]:
        flags.extend(velocity_res["flags"])
        soft_review = True
    if fiqa["status"] == "FAIL":
        flags.extend(fiqa["flags"])
        soft_review = True
    elif fiqa["flags"]:
        flags.extend(fiqa["flags"])
    if l2_zoom["status"] == "FAIL":
        flags.extend(l2_zoom["flags"])
        hard_fail = True
    if l2_flash["status"] == "FAIL":
        flags.extend(l2_flash["flags"])
        hard_fail = True
    elif l2_flash["status"] == "REVIEW":
        flags.extend(l2_flash["flags"])
        soft_review = True
    if challenge_res["status"] == "FAIL":
        flags.extend(challenge_res["flags"])
        hard_fail = True
    elif challenge_res["status"] == "REVIEW":
        flags.extend(challenge_res["flags"])
        soft_review = True

    if m_arc < 0.48 or m_ada < 0.42:
        flags.append(f"IDENTITY_MISMATCH (ArcFace={m_arc:.3f}, AdaFace={m_ada:.3f})")
        hard_fail = True
    elif m_arc < 0.62 or m_ada < 0.56:
        flags.append(f"IDENTITY_BORDERLINE (ArcFace={m_arc:.3f}, AdaFace={m_ada:.3f})")
        soft_review = True

    if m_pad < 0.55:
        flags.append(f"PAD_SPOOF_DETECTED (live={m_pad*100:.1f}%)")
        hard_fail = True
    elif m_pad < 0.78:
        flags.append(f"PAD_LOW_CONFIDENCE (live={m_pad*100:.1f}%)")
        soft_review = True
    if m_moire > 9.5:
        flags.append(f"SCREEN_MOIRE_SPECTRUM (peak_z={m_moire:.1f})")
        soft_review = True

    if v.df_detector is not None:
        if m_df_real < 0.35:
            flags.append(f"DEEPFAKE_DETECTED (real={m_df_real*100:.1f}%)")
            hard_fail = True
        elif m_df_real < 0.58:
            flags.append(f"DEEPFAKE_SUSPECTED (real={m_df_real*100:.1f}%)")
            soft_review = True
    if npr_anom:
        flags.append(f"NPR_SEAM_RESIDUAL_MISMATCH (in/out={m_npr_ratio:.2f})")

    if not gender_match:
        flags.append(f"GENDER_MISMATCH (pred={'M' if pred_gender == 1 else 'F'} vs ref={'M' if ref_gender == 1 else 'F'})")
        soft_review = True
    if age_gap > 9.0:
        flags.append(f"AGE_MISMATCH ({m_age:.1f}y vs ref {ref_age:.0f}y)")
        soft_review = True
    if m_lid_db > ref_lid_tol or m_lid_da > 3.2:
        flags.append(f"EYELID_HALO (db={m_lid_db:.1f} vs ref {ref_fp['lid_db']:.1f})")
    if skin_gap > 5.5:
        flags.append(f"SKIN_TONE_GAP (b*={m_skin_ab[1]:+.1f} vs {ref_skin_ab[1]:+.1f})")
    if iris_err > 3.5:
        flags.append(f"IRIS_COLOR_MISS ({m_iris:+.1f} vs {ref_fp['iris_neg_b']:+.1f})")
    if ref_glass > 0.008:
        flags.append(f"REF_GLASSES_DETECTED ({ref_glass*100:.1f}%)")
    if selfie_glass > 0.025:
        flags.append(f"PROBE_GLASSES_OCCLUSION ({selfie_glass*100:.1f}%)")

    # Active Head-Turn Span & Worst-Pose Multi-Angle Gate
    head_turn_span_deg = 0.0
    if "left" in pose_scores and "right" in pose_scores:
        head_turn_span_deg = abs(pose_scores["left"]["yaw_deg"] - pose_scores["right"]["yaw_deg"])
        if head_turn_span_deg < 18.0:
            flags.append(f"INSUFFICIENT_HEAD_TURN (span={head_turn_span_deg:.1f}° < 18°)")
            soft_review = True

    detected_poses = [p for p in pose_scores.values() if p.get("detected")]
    if len(detected_poses) >= 2:
        worst_af = min(p["arcface"] for p in detected_poses)
        worst_ada = min(p["adaface"] for p in detected_poses)
        if worst_af < 0.45 or worst_ada < 0.40:
            flags.append(f"SIDE_PROFILE_ID_FAIL (worst AF={worst_af:.3f}, Ada={worst_ada:.3f})")
            hard_fail = True
        elif worst_af < 0.62 or worst_ada < 0.56:
            flags.append(f"SIDE_PROFILE_ID_DROP (worst AF={worst_af:.3f}, Ada={worst_ada:.3f})")
            soft_review = True

    if hard_fail or total_score < 60.0:
        decision = "FAIL"
        verdict_label = "FAIL — Deepfake / Spoof Flagged"
        risk_tier = "HIGH"
        recommended_action = "REJECT"
    elif soft_review or total_score < 76.0:
        decision = "REVIEW"
        verdict_label = "REVIEW — Step-Up / Manual Review"
        risk_tier = "MEDIUM"
        recommended_action = "STEP_UP_CHALLENGE" if mode != "full" else "MANUAL_REVIEW"
    else:
        decision = "PASS"
        verdict_label = "PASS — Authentic / Verified"
        risk_tier = "LOW"
        recommended_action = "APPROVE"

    gates = [
        {
            "id": "identity",
            "title": "1:1 Dual Identity",
            "score": round(s_id, 1),
            "max": 28,
            "status": "FAIL" if (m_arc < 0.48 or m_ada < 0.42) else ("REVIEW" if (m_arc < 0.65 or m_ada < 0.58) else "PASS"),
            "summary": f"ArcFace {m_arc:.3f} · AdaFace {m_ada:.3f}",
            "detail": f"Dual 512-D match across {len(arc_sims)} frame(s)",
        },
        {
            "id": "fiqa",
            "title": "ISO 29794-5 Quality",
            "score": round(s_fiqa, 1),
            "max": 8,
            "status": fiqa["status"],
            "summary": f"L* {fiqa['illumination_L']:.0f} · Shadow Δ{fiqa['shadow_asym']:.1f} · Glare {fiqa['glare_pct']:.1f}%",
            "detail": f"Focus {fiqa['focus_var']:.0f} · EAR {fiqa['eye_open']:.2f} · MAR {fiqa['mouth_open']:.2f}",
        },
        {
            "id": "pad",
            "title": "Multi-Scale Passive PAD",
            "score": round(s_pad, 1),
            "max": 14,
            "status": "FAIL" if m_pad < 0.55 else ("REVIEW" if (m_pad < 0.78 or m_moire > 9.5) else "PASS"),
            "summary": f"{m_pad * 100:.1f}% Live · Moire z={m_moire:.1f}",
            "detail": "MiniFASNetV2 (2.7x + 4.0x context) & 2D FFT screen-grid spectrum",
        },
        {
            "id": "deepfake",
            "title": "Anti-Deepfake ViT + NPR",
            "score": round(s_df, 1),
            "max": 12,
            "status": "FAIL" if m_df_real < 0.35 else ("REVIEW" if (m_df_real < 0.58 or npr_anom) else "PASS"),
            "summary": f"{m_df_real * 100:.1f}% Authentic · NPR ratio {m_npr_ratio:.2f}",
            "detail": "Deep-Fake-Detector-v2 ViT + CVPR-24 NPR face/neck upsampling residual",
        },
        {
            "id": "zoom_3d",
            "title": "3D Proximity & Depth",
            "score": round(s_zoom, 1) if l2_zoom["score"] is not None else 0.0,
            "max": int(zoom_max),
            "status": l2_zoom["status"],
            "summary": (
                f"Scale +{l2_zoom['scale_change_pct']:.0f}% · ΔPersp {l2_zoom['persp_delta']:+.4f} · Z {l2_zoom['nose_z_relief']:.2f}"
                if l2_zoom["score"] is not None
                else "Skipped (use Full Guided Detection)"
            ),
            "detail": "Pinhole nose/cheek foreshortening & 1k3d68 3D topographic relief",
        },
        {
            "id": "flash",
            "title": "3D Color Flash",
            "score": round(s_flash, 1) if l2_flash["score"] is not None else 0.0,
            "max": int(flash_max),
            "status": l2_flash["status"],
            "summary": (
                f"Sync r={l2_flash['color_correlation']:.2f} · 3D spread={l2_flash['lambertian_3d_spread']:.2f}"
                if l2_flash["color_correlation"] is not None
                else "Skipped (use Full Guided Detection)"
            ),
            "detail": "NDSS 2018 randomized RGB reflection timing & 3D Lambertian depth",
        },
        {
            "id": "challenge",
            "title": "Random Pose Challenge",
            "score": round(s_chal, 1) if challenge_res["score"] is not None else 0.0,
            "max": int(chal_max),
            "status": challenge_res["status"],
            "summary": (
                f"{challenge_res['matched']}/{challenge_res['total']} poses · Span {head_turn_span_deg:.0f}°"
                if challenge_res["score"] is not None
                else "Skipped (use Full Guided Detection)"
            ),
            "detail": "Server-verified randomized turn sequence & chronological cadence",
        },
        {
            "id": "demographics",
            "title": "Age & Gender",
            "score": round(s_demo, 1),
            "max": 5,
            "status": "FAIL" if not gender_match else ("REVIEW" if age_gap > 8.0 else "PASS"),
            "summary": f"{m_age:.1f}y vs Ref {ref_age:.0f}y · {'Male' if pred_gender == 1 else 'Female'}",
            "detail": f"Age delta {age_gap:.1f}y · Gender {'matched' if gender_match else 'mismatch'}",
        },
        {
            "id": "ocular_skin",
            "title": "FISWG Ocular, Skin & Seam",
            "score": round(s_ocu_skin, 1),
            "max": 10,
            "status": "REVIEW" if (iris_err > 3.5 or m_lid_db > ref_lid_tol or skin_gap > 5.5 or m_cnt > 0.11) else "PASS",
            "summary": f"Iris {m_iris:+.1f} · Skin b* {m_skin_ab[1]:+.1f} · Jaw {m_cnt:.3f}",
            "detail": f"Lid Δb* {m_lid_db:.1f} · Neck seam ΔLab {m_bdlab:.1f} · FFT {m_fft:.2f}",
        },
    ]

    session_dir = str(Path(ref_path).parent)
    out_payload = {
        "ok": True,
        "mode": mode,
        "decision": decision,
        "verdict_label": verdict_label,
        "risk_tier": risk_tier,
        "recommended_action": recommended_action,
        "score": round(total_score, 1),
        "elapsed_ms": round((time.time() - t0) * 1000.0, 1),
        "frames_evaluated": len(arc_sims),
        "flags": flags,
        "gates": gates,
        "pose_scores": pose_scores,
        "head_turn_span_deg": round(head_turn_span_deg, 1),
        "fiqa": fiqa,
        "zoom_3d": l2_zoom,
        "challenge": challenge_res,
        "rppg": rppg_res,
        "velocity": velocity_res,
        "saved_dataset_dir": session_dir,
        "metrics": {
            "arcface": round(m_arc, 4),
            "adaface": round(m_ada, 4),
            "pad_live_pct": round(m_pad * 100.0, 1),
            "moire_peak_z": round(m_moire, 2),
            "df_real_pct": round(m_df_real * 100.0, 1),
            "npr_io_ratio": round(m_npr_ratio, 3),
            "lap_io_ratio": round(m_lap_ratio, 3),
            "nose_z_relief": round(m_z_relief, 3),
            "pred_age": round(m_age, 1),
            "ref_age": round(ref_age, 1),
            "age_gap": round(age_gap, 1),
            "gender_match": gender_match,
            "iris_neg_b": round(m_iris, 2),
            "ref_iris_neg_b": round(float(ref_fp["iris_neg_b"]), 2),
            "lid_db": round(m_lid_db, 2),
            "skin_b": round(float(m_skin_ab[1]), 1),
            "ref_skin_b": round(float(ref_skin_ab[1]), 1),
            "contour33_err": round(m_cnt, 3),
            "boundary_dlab": round(m_bdlab, 1),
            "ref_eyeglass_pct": round(ref_glass * 100.0, 2),
            "selfie_eyeglass_pct": round(selfie_glass * 100.0, 2),
        },
    }
    try:
        (Path(session_dir) / "report.json").write_text(json.dumps(out_payload, indent=2))
    except Exception:
        pass
    return out_payload


def main() -> None:
    # Redirect InsightFace startup prints away from stdout so stdout stays pure JSON lines!
    orig_stdout = sys.stdout
    sys.stdout = sys.stderr
    verifier = ThreeLayerBiometricVerifier()
    sys.stdout = orig_stdout
    print(json.dumps({"ready": True}), flush=True)

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if req.get("cmd") == "quit":
                break
            sys.stdout = sys.stderr
            res = evaluate_request(verifier, req)
            sys.stdout = orig_stdout
            gc.collect()
        except Exception as e:
            sys.stdout = orig_stdout
            res = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
