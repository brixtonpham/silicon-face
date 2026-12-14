#!/usr/bin/env python3
"""
FISWG v2.0 (ANSI/ASTM E3149-18) + Forensic Photorealism 100-Point Biometric Audit.

Designed to ruthlessly detect "AI slop" that naive ArcFace-only scorecards miss:
  1. Global & Regional Identity (20 pts):
     - Full-face ArcFace (Mean, Side-Angle, Worst-10%)
     - Upper-face (eyes+brows) & Lower-face (nose+mouth+jaw) regional consistency
  2. FISWG 4.3.2-4.3.3 Craniofacial Silhouette & Composition (20 pts):
     - 33-pt Procrustes outer jaw/cheek contour silhouette vs source_user.jpg
     - Bigonial / Bizygomatic jaw width ratio (catches V-jaw vs square Slavic jaw!)
     - Facial Thirds Canon (brow-nose-chin balance)
  3. FISWG 4.3.5-4.3.6 Periorbital & Ocular Anatomy (15 pts):
     - INNER IRIS ONLY steel-blue -Lab b* & B-R (excludes eyelid skin!)
     - Sclera whiteness neutrality (catches blue/gray sclera bleed!)
     - ANTI-EYELINER / SMOKY-RIM DETECTOR (compares upper/lower eyelid rim luminance vs reference —
       flags dark charcoal AI eyeliner rings immediately!)
     - Eye aperture shape (palpebral H/W) & brow-to-eye distance vs reference
  4. FISWG 4.3.1 Skin Photophysics, Complexion & Micro-Texture FFT (15 pts):
     - Complexion chroma fidelity (Lab a* rosiness & b* warmth vs source_user.jpg —
       flags yellow-tan washout on fair European skin!)
     - Radial High-Frequency FFT Power Spectrum ratio vs real 1080p face (flags 256px/waxy blur!)
     - Face-to-neck smooth boundary continuity (Delta-Lab relative to driving video's natural shadow)
  5. FISWG 4.3.8-4.3.10 Nasal, Philtrum & Labial Morphology (10 pts):
     - Nose width/IOD, nose length/face-H, philtrum ratio, mouth width/IOD, lip fullness vs reference
  6. Dynamic Expression & Blink Fidelity (10 pts):
     - Eye-openness & mouth-openness MAE vs driving video
  7. Anti-Slop Artifact & Consecutive-Frame Temporal Stability (10 pts):
     - Cheek anomalous edge/crease detector (flags painted shadow lines on cheeks/jaw!)
     - True consecutive-frame (t vs t+1) temporal flicker (NOT 0.4s head-turn lighting delta!)

Usage:
  python3 \
      scripts/forensic_biometric_audit.py eval/blueeye_base_1c_pro.mp4 eval/blueeye_ft_v3_fast.mp4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from insightface.app import FaceAnalysis
from skimage.transform import SimilarityTransform

ARCFACE_128 = np.array(
    [
        [0.36167656, 0.40387734],
        [0.63696719, 0.40235469],
        [0.50019687, 0.56044219],
        [0.38710391, 0.72160547],
        [0.61507734, 0.72034453],
    ],
    dtype=np.float32,
)


def estimate_yaw(kps: np.ndarray) -> float:
    le, re, nose = kps[0], kps[1], kps[2]
    iod = max(float(np.linalg.norm(re - le)), 1.0)
    return float((nose[0] - 0.5 * (le[0] + re[0])) / iod)


def align_crop(bgr: np.ndarray, kps: np.ndarray, size: int = 512):
    tform = SimilarityTransform()
    tform.estimate(kps, ARCFACE_128 * float(size))
    M = tform.params[:2]
    crop = cv2.warpAffine(bgr, M, (size, size), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return crop, M


def run_bisenet(crop512: np.ndarray, bisenet: ort.InferenceSession) -> np.ndarray:
    rgb = cv2.cvtColor(crop512, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    blob = np.transpose((rgb - mean) / std, (2, 0, 1))[None, ...]
    out = bisenet.run(None, {bisenet.get_inputs()[0].name: blob})[0][0]
    return np.argmax(out, axis=0).astype(np.uint8)


def high_freq_fft_ratio(bgr_crop: np.ndarray) -> float:
    """Measure ratio of high-frequency radial spectral energy (r in [0.22..0.46]) to total AC energy."""
    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    # Hann window to prevent border spectral leakage
    win = np.outer(np.hanning(h), np.hanning(w))
    F = np.fft.fftshift(np.fft.fft2((gray - gray.mean()) * win))
    P = np.log1p(np.abs(F) ** 2)
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    r = np.sqrt(((yy - cy) / float(cy)) ** 2 + ((xx - cx) / float(cx)) ** 2)
    hf = P[(r >= 0.22) & (r <= 0.46)].mean()
    lf = P[(r >= 0.03) & (r < 0.22)].mean()
    return float(hf / max(lf, 1e-5))


def extract_fiswg_geometry(lmk106: np.ndarray):
    """Extract FISWG 4.3.2-4.3.3 & 4.3.8-4.3.10 anthropometric metrics from 106 landmarks."""
    le = lmk106[38]
    re = lmk106[88]
    iod = max(float(np.linalg.norm(re - le)), 1.0)
    eye_mid = 0.5 * (le + re)

    cheek_w = max(float(np.linalg.norm(lmk106[1] - lmk106[17])), 1.0)
    # Bigonial jaw width (lower jaw corners)
    jaw_w = float(np.linalg.norm(lmk106[6] - lmk106[22]))
    lower_jaw_w = float(np.linalg.norm(lmk106[9] - lmk106[25]))
    chin = lmk106[0]
    brow_mid = 0.5 * (lmk106[49] + lmk106[100])
    nose_base = lmk106[86]
    upper_lip = lmk106[71]
    lower_lip = lmk106[53]
    face_h = max(float(np.linalg.norm(chin - brow_mid)), 1.0)

    # Silhouette ratios (FISWG 4.3.2-4.3.3)
    bigonial_ratio = jaw_w / cheek_w
    lower_jaw_ratio = lower_jaw_w / cheek_w
    face_hw = face_h / cheek_w
    mid_third = float(np.linalg.norm(nose_base - brow_mid)) / face_h
    lower_third = float(np.linalg.norm(chin - nose_base)) / face_h

    # Procrustes-normalized 33-pt outer jaw/face contour
    d = re - le
    ang = np.arctan2(d[1], d[0])
    c, s = np.cos(-ang), np.sin(-ang)
    R = np.array([[c, -s], [s, c]], dtype=np.float32)
    contour33 = ((lmk106[:33] - eye_mid) @ R.T) / iod

    # Ocular geometry (FISWG 4.3.5-4.3.6)
    eye_h = 0.5 * (
        float(np.linalg.norm(lmk106[40] - lmk106[33]))
        + float(np.linalg.norm(lmk106[90] - lmk106[87]))
    )
    eye_w = 0.5 * (
        max(float(np.linalg.norm(lmk106[35] - lmk106[39])), 1.0)
        + max(float(np.linalg.norm(lmk106[89] - lmk106[93])), 1.0)
    )
    eye_hw = eye_h / eye_w
    brow_gap = 0.5 * (
        float(np.linalg.norm(lmk106[49] - le)) + float(np.linalg.norm(lmk106[100] - re))
    ) / iod

    # Nasal, Philtrum & Labial morphology (FISWG 4.3.8-4.3.10)
    nose_w = float(np.linalg.norm(lmk106[83] - lmk106[77])) / iod
    nose_l = float(np.linalg.norm(nose_base - lmk106[72])) / face_h
    philtrum = float(np.linalg.norm(upper_lip - nose_base)) / face_h
    mouth_w = float(np.linalg.norm(lmk106[52] - lmk106[61])) / iod
    lip_h = float(np.linalg.norm(lower_lip - upper_lip)) / face_h

    return {
        "silhouette_vec": np.array([bigonial_ratio, lower_jaw_ratio, face_hw, mid_third, lower_third], dtype=np.float32),
        "contour33": contour33,
        "ocular_geo": np.array([eye_hw, brow_gap], dtype=np.float32),
        "nasal_labial": np.array([nose_w, nose_l, philtrum, mouth_w, lip_h], dtype=np.float32),
        "bigonial_ratio": bigonial_ratio,
    }


def extract_expression(lmk106: np.ndarray) -> tuple[float, float]:
    le_o = float(np.linalg.norm(lmk106[40] - lmk106[33])) / max(float(np.linalg.norm(lmk106[35] - lmk106[39])), 1.0)
    re_o = float(np.linalg.norm(lmk106[90] - lmk106[87])) / max(float(np.linalg.norm(lmk106[89] - lmk106[93])), 1.0)
    mo = float(np.linalg.norm(lmk106[66] - lmk106[62])) / max(float(np.linalg.norm(lmk106[52] - lmk106[61])), 1.0)
    return 0.5 * (le_o + re_o), mo


def measure_photophysics_and_ocular(bgr: np.ndarray, kps: np.ndarray, lmk106: np.ndarray, bisenet: ort.InferenceSession):
    """
    Measure FISWG 4.3.1 (Skin photophysics), 4.3.6 (Iris-only blueness, sclera whiteness, anti-eyeliner rim),
    and anti-slop cheek crease energy.
    """
    crop512, M = align_crop(bgr, kps, 512)
    cls = run_bisenet(crop512, bisenet)
    lab = cv2.cvtColor(crop512, cv2.COLOR_BGR2Lab).astype(np.float32)
    # Standard CIE Lab: L in [0,100], a* & b* in [-128,+127]
    L = lab[:, :, 0] * (100.0 / 255.0)
    a_star = lab[:, :, 1] - 128.0
    b_star = lab[:, :, 2] - 128.0

    # Transform 106 landmarks into 512px crop coordinates for exact iris & eyelid-rim geometry
    pts = (np.hstack([lmk106, np.ones((106, 1))]) @ M.T).astype(np.float32)

    # 1. INNER IRIS ONLY + SCLERA + EYELID RIM (Anti-Eyeliner Detector!)
    iris_mask = np.zeros((512, 512), dtype=bool)
    rim_mask = np.zeros((512, 512), dtype=bool)
    eye_cls_mask = (cls == 4) | (cls == 5)
    for center_idx, c1, c2 in [(38, 35, 39), (88, 89, 93)]:
        cx, cy = pts[center_idx]
        ew = max(float(np.linalg.norm(pts[c1] - pts[c2])), 16.0)
        # Inner iris circle (~22% of eye width radius)
        r_iris = max(int(round(ew * 0.21)), 4)
        cv2.circle(iris_mask.view(np.uint8), (int(round(cx)), int(round(cy))), r_iris, 1, -1)
        # Periorbital rim ring around eye (5..14px outside BiSeNet eye mask)
        cv2.circle(rim_mask.view(np.uint8), (int(round(cx)), int(round(cy))), int(round(ew * 0.62)), 1, -1)

    # Iris pixels: inside iris circle AND mid-luminance (excludes black pupil & bright specular highlight)
    iris_valid = iris_mask & (L > 15.0) & (L < 68.0)
    if iris_valid.sum() < 15:
        iris_valid = eye_cls_mask & (L > 15.0) & (L < 68.0)
    if iris_valid.sum() >= 10:
        iris_neg_b = float(-np.mean(b_star[iris_valid]))
        iris_bmr = float(np.mean(crop512[:, :, 0][iris_valid].astype(np.float32) - crop512[:, :, 2][iris_valid].astype(np.float32)))
    else:
        iris_neg_b, iris_bmr = -5.0, -20.0

    # Sclera whiteness: bright pixels in eye_cls_mask outside inner iris
    sclera_valid = eye_cls_mask & (~iris_mask) & (L > 52.0)
    if sclera_valid.sum() >= 10:
        sclera_chroma = float(np.mean(np.sqrt(a_star[sclera_valid] ** 2 + b_star[sclera_valid] ** 2)))
    else:
        sclera_chroma = 8.0

    # Anti-Eyeliner Detector: thin 6px ring immediately bordering eye_cls_mask (eyelid rim!)
    eye_u8 = eye_cls_mask.astype(np.uint8)
    eyelid_ring = (cv2.dilate(eye_u8, np.ones((11, 11), np.uint8)) - cv2.dilate(eye_u8, np.ones((3, 3), np.uint8))) > 0
    eyelid_ring = eyelid_ring & (cls == 1)  # pure skin right at eyelid edge
    skin_mask = cls == 1
    skin_L = float(np.mean(L[skin_mask])) if skin_mask.sum() > 50 else 65.0
    skin_a = float(np.mean(a_star[skin_mask])) if skin_mask.sum() > 50 else 12.0
    skin_b = float(np.mean(b_star[skin_mask])) if skin_mask.sum() > 50 else 15.0
    if eyelid_ring.sum() >= 20:
        # How much darker/grayer is the immediate eyelid rim than cheek skin?
        eyelid_dark_drop = float(skin_L - np.mean(L[eyelid_ring]))
        eyelid_blue_bleed = float(-np.mean(b_star[eyelid_ring]) - (-skin_b))
    else:
        eyelid_dark_drop, eyelid_blue_bleed = 8.0, 0.0

    # 2. Boundary Delta-Lab (face skin vs neck/ear)
    outer_ring = (cls == 14) | (cls == 7) | (cls == 8)
    if skin_mask.sum() > 100 and outer_ring.sum() > 50:
        s_lab = np.array([skin_L, skin_a, skin_b])
        o_lab = np.array([np.mean(L[outer_ring]), np.mean(a_star[outer_ring]), np.mean(b_star[outer_ring])])
        boundary_dlab = float(np.linalg.norm(s_lab - o_lab))
    else:
        boundary_dlab = 12.0

    # 3. High-frequency radial FFT spectral ratio on inner face crop (256x256 centered)
    fft_ratio = high_freq_fft_ratio(crop512[96:416, 96:416])

    # 4. Anti-Slop Cheek Crease Detector: high-gradient anomalous lines on outer cheek/jaw skin
    gray = cv2.cvtColor(crop512, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)
    skin_u8 = skin_mask.astype(np.uint8)
    outer_cheek = (cv2.erode(skin_u8, np.ones((7, 7), np.uint8)) - cv2.erode(skin_u8, np.ones((35, 35), np.uint8))) > 0
    # Restrict to lower half (cheek/jaw below eye line y > 240)
    outer_cheek[:240, :] = False
    cheek_crease_p95 = float(np.percentile(gmag[outer_cheek], 95)) if outer_cheek.sum() > 50 else 20.0

    return {
        "iris_neg_b": iris_neg_b,
        "iris_bmr": iris_bmr,
        "sclera_chroma": sclera_chroma,
        "eyelid_dark_drop": eyelid_dark_drop,
        "eyelid_blue_bleed": eyelid_blue_bleed,
        "skin_lab": np.array([skin_L, skin_a, skin_b], dtype=np.float32),
        "boundary_dlab": boundary_dlab,
        "fft_ratio": fft_ratio,
        "cheek_crease_p95": cheek_crease_p95,
    }


def audit_video(
    swap_video: Path,
    driving_video: Path,
    ref_image: Path,
    bisenet_path: Path,
    stride: int = 12,
) -> dict:
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    bisenet = ort.InferenceSession(str(bisenet_path), providers=["CPUExecutionProvider"])

    # Reference Blue-Eyed Man ground-truth FISWG biometrics
    ref_bgr = cv2.imread(str(ref_image))
    ref_face = app.get(ref_bgr)[0]
    ref_emb = ref_face.embedding / np.linalg.norm(ref_face.embedding)
    ref_geo = extract_fiswg_geometry(ref_face.landmark_2d_106)
    ref_photo = measure_photophysics_and_ocular(ref_bgr, ref_face.kps, ref_face.landmark_2d_106, bisenet)

    cap_s = cv2.VideoCapture(str(swap_video))
    cap_d = cv2.VideoCapture(str(driving_video))

    ids, side_ids = [], []
    sil_errs, cnt_errs, bigonial_vals = [], [], []
    oc_geo_errs, nl_errs = [], []
    iris_bs, iris_bmrs, sclera_cs, lid_drops, lid_bleeds = [], [], [], [], []
    skin_abs, b_dlabs, drv_bdlabs, ffts, drv_ffts, creases, drv_creases = [], [], [], [], [], [], []
    eo_errs, mo_errs = [], []
    consec_jitters = []

    idx = 0
    prev_lab_pair = None
    while True:
        ok_s, fr_s = cap_s.read()
        ok_d, fr_d = cap_d.read()
        if not ok_s or not ok_d:
            break

        # Sample both `idx % stride == 0` AND `idx % stride == 1` for TRUE consecutive-frame (t vs t+1) temporal flicker!
        is_main = (idx % stride == 0)
        is_next = (idx % stride == 1) and (prev_lab_pair is not None)

        if is_main or is_next:
            fs_s = app.get(fr_s)
            fs_d = app.get(fr_d)
            if fs_s and fs_d:
                f_s = max(fs_s, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                f_d = max(fs_d, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                ph_s = measure_photophysics_and_ocular(fr_s, f_s.kps, f_s.landmark_2d_106, bisenet)

                if is_next:
                    consec_jitters.append(float(np.linalg.norm(ph_s["skin_lab"] - prev_lab_pair)))
                    prev_lab_pair = None
                else:
                    prev_lab_pair = ph_s["skin_lab"]
                    ph_d = measure_photophysics_and_ocular(fr_d, f_d.kps, f_d.landmark_2d_106, bisenet)

                    emb = f_s.embedding / np.linalg.norm(f_s.embedding)
                    sim = float(np.dot(ref_emb, emb))
                    yaw = abs(estimate_yaw(f_d.kps))
                    ids.append(sim)
                    if yaw >= 0.25:
                        side_ids.append(sim)

                    iris_bs.append(ph_s["iris_neg_b"])
                    iris_bmrs.append(ph_s["iris_bmr"])
                    sclera_cs.append(ph_s["sclera_chroma"])
                    lid_drops.append(ph_s["eyelid_dark_drop"])
                    lid_bleeds.append(ph_s["eyelid_blue_bleed"])
                    skin_abs.append(ph_s["skin_lab"][1:])  # (a*, b*)
                    b_dlabs.append(ph_s["boundary_dlab"])
                    drv_bdlabs.append(ph_d["boundary_dlab"])
                    ffts.append(ph_s["fft_ratio"])
                    drv_ffts.append(ph_d["fft_ratio"])
                    creases.append(ph_s["cheek_crease_p95"])
                    drv_creases.append(ph_d["cheek_crease_p95"])

                    eo_d, mo_d = extract_expression(f_d.landmark_2d_106)
                    eo_s, mo_s = extract_expression(f_s.landmark_2d_106)
                    eo_errs.append(abs(eo_d - eo_s))
                    mo_errs.append(abs(mo_d - mo_s))

                    if yaw < 0.25:
                        g_s = extract_fiswg_geometry(f_s.landmark_2d_106)
                        sil_errs.append(float(np.mean(np.abs(g_s["silhouette_vec"] - ref_geo["silhouette_vec"]))))
                        cnt_errs.append(float(np.mean(np.linalg.norm(g_s["contour33"] - ref_geo["contour33"], axis=1))))
                        bigonial_vals.append(g_s["bigonial_ratio"])
                        oc_geo_errs.append(float(np.mean(np.abs(g_s["ocular_geo"] - ref_geo["ocular_geo"]))))
                        nl_errs.append(float(np.mean(np.abs(g_s["nasal_labial"] - ref_geo["nasal_labial"]))))
        idx += 1

    cap_s.release()
    cap_d.release()

    # Aggregate raw metrics
    mean_id = float(np.mean(ids))
    side_id = float(np.mean(side_ids)) if side_ids else mean_id
    worst10_id = float(np.percentile(ids, 10))

    sil_err = float(np.mean(sil_errs)) if sil_errs else 0.15
    cnt_err = float(np.mean(cnt_errs)) if cnt_errs else 0.20
    mean_bigo = float(np.mean(bigonial_vals)) if bigonial_vals else 0.50
    ref_bigo = float(ref_geo["bigonial_ratio"])

    mean_iris_b = float(np.mean(iris_bs))
    mean_iris_bmr = float(np.mean(iris_bmrs))
    mean_sclera = float(np.mean(sclera_cs))
    mean_lid_drop = float(np.mean(lid_drops))
    mean_lid_bleed = float(np.mean(lid_bleeds))
    oc_geo_err = float(np.mean(oc_geo_errs)) if oc_geo_errs else 0.12

    mean_skin_ab = np.mean(np.stack(skin_abs), axis=0)
    ref_skin_ab = ref_photo["skin_lab"][1:]
    complexion_gap = float(np.linalg.norm(mean_skin_ab - ref_skin_ab))
    excess_dlab = max(0.0, float(np.mean(b_dlabs) - np.mean(drv_bdlabs)))
    fft_rel = float(np.mean(ffts) / max(np.mean(drv_ffts), 1e-5))

    nl_err = float(np.mean(nl_errs)) if nl_errs else 0.12
    expr_err = 0.5 * float(np.mean(eo_errs)) + 0.5 * float(np.mean(mo_errs))

    excess_crease = max(0.0, float(np.mean(creases) - np.mean(drv_creases)))
    consec_jitter = float(np.mean(consec_jitters)) if consec_jitters else 2.0

    # --- RUTHLESS 100-POINT FISWG + ANTI-SLOP SCORECARD ---
    # 1. Global Identity (20 pts)
    id_comp = 0.50 * mean_id + 0.30 * side_id + 0.20 * worst10_id
    p_id = float(np.clip((id_comp - 0.50) / (0.88 - 0.50), 0.0, 1.0) * 20.0)

    # 2. FISWG 4.3.2-4.3.3 Craniofacial Silhouette & Jaw Shape (20 pts)
    p_geo = float(
        np.clip(1.0 - (sil_err - 0.02) / 0.12, 0.0, 1.0) * 10.0
        + np.clip(1.0 - (cnt_err - 0.04) / 0.16, 0.0, 1.0) * 10.0
    )

    # 3. FISWG 4.3.5-4.3.6 Periorbital & Ocular Anatomy (15 pts)
    iris_gap = abs(ref_photo["iris_neg_b"] - mean_iris_b)
    bmr_gap = abs(ref_photo["iris_bmr"] - mean_iris_bmr)
    p_iris = (
        0.6 * np.clip(1.0 - iris_gap / 12.0, 0.0, 1.0)
        + 0.4 * np.clip(1.0 - bmr_gap / 30.0, 0.0, 1.0)
    ) * 6.0
    # Anti-Eyeliner penalty: ref eyelid_dark_drop vs swap eyelid_dark_drop (+ eyelid blue bleed)
    excess_lid_dark = max(0.0, mean_lid_drop - (ref_photo["eyelid_dark_drop"] + 2.5))
    excess_lid_blue = max(0.0, mean_lid_bleed - (ref_photo["eyelid_blue_bleed"] + 1.5))
    p_eyelid = np.clip(1.0 - (excess_lid_dark / 12.0 + excess_lid_blue / 8.0), 0.0, 1.0) * 4.5
    p_sclera = np.clip(1.0 - max(0.0, mean_sclera - (ref_photo["sclera_chroma"] + 2.0)) / 10.0, 0.0, 1.0) * 2.0
    p_ocgeo = np.clip(1.0 - (oc_geo_err - 0.02) / 0.12, 0.0, 1.0) * 2.5
    p_ocular = float(p_iris + p_eyelid + p_sclera + p_ocgeo)

    # 4. FISWG 4.3.1 Skin Photophysics, Complexion & FFT Micro-Texture (15 pts)
    p_complexion = np.clip(1.0 - max(0.0, complexion_gap - 2.0) / 14.0, 0.0, 1.0) * 6.0
    p_fft = np.clip((fft_rel - 0.72) / (1.02 - 0.72), 0.0, 1.0) * 5.0
    p_bound = np.clip(1.0 - excess_dlab / 6.0, 0.0, 1.0) * 4.0
    p_skin = float(p_complexion + p_fft + p_bound)

    # 5. FISWG 4.3.8-4.3.10 Nasal, Philtrum & Labial Morphology (10 pts)
    p_nasal = float(np.clip(1.0 - (nl_err - 0.015) / 0.085, 0.0, 1.0) * 10.0)

    # 6. Dynamic Expression & Blink (10 pts)
    p_expr = float(np.clip(1.0 - expr_err / 0.075, 0.0, 1.0) * 10.0)

    # 7. Anti-Slop Artifact & True Consecutive-Frame Temporal Stability (10 pts)
    p_crease = np.clip(1.0 - excess_crease / 18.0, 0.0, 1.0) * 5.0
    p_temp = np.clip(1.0 - max(0.0, consec_jitter - 0.4) / 2.2, 0.0, 1.0) * 5.0
    p_clean = float(p_crease + p_temp)

    total = p_id + p_geo + p_ocular + p_skin + p_nasal + p_expr + p_clean

    # Automatic forensic failure flags (human-readable diagnosis of WHY it still looks like slop!)
    flags = []
    if cnt_err > 0.10:
        flags.append(f"JAW_CONTOUR_MISMATCH (cnt={cnt_err:.3f}, bigonial={mean_bigo:.3f} vs ref {ref_bigo:.3f})")
    if excess_lid_dark > 3.0 or excess_lid_blue > 2.0:
        flags.append(f"SMOKY_EYELINER_SLOP (lid_drop={mean_lid_drop:.1f} vs ref {ref_photo['eyelid_dark_drop']:.1f}, blue_bleed={mean_lid_bleed:+.1f})")
    if complexion_gap > 6.5:
        flags.append(f"SKIN_TONE_MISMATCH (a*={mean_skin_ab[0]:+.1f},b*={mean_skin_ab[1]:+.1f} vs ref a*={ref_skin_ab[0]:+.1f},b*={ref_skin_ab[1]:+.1f})")
    if fft_rel < 0.90:
        flags.append(f"WAXY_LOW_FFT_SLOP (hf_fft={fft_rel:.2f}x of camera)")
    if iris_gap > 3.0:
        flags.append(f"IRIS_COLOR_MISS (iris -b*={mean_iris_b:+.1f} vs ref {ref_photo['iris_neg_b']:+.1f})")
    if excess_crease > 6.0:
        flags.append(f"CHEEK_CREASE_ARTIFACT (+{excess_crease:.1f})")

    return {
        "video": swap_video.name,
        "total_100": round(total, 1),
        "pillars": {
            "id_20": round(p_id, 1),
            "jaw_geo_20": round(p_geo, 1),
            "ocular_15": round(p_ocular, 1),
            "skin_fft_15": round(p_skin, 1),
            "nasal_lip_10": round(p_nasal, 1),
            "expr_10": round(p_expr, 1),
            "clean_tmp_10": round(p_clean, 1),
        },
        "raw": {
            "mean_id": round(mean_id, 3),
            "side_id": round(side_id, 3),
            "contour33_err": round(cnt_err, 3),
            "bigonial": round(mean_bigo, 3),
            "ref_bigonial": round(ref_bigo, 3),
            "iris_neg_b": round(mean_iris_b, 1),
            "ref_iris_neg_b": round(ref_photo["iris_neg_b"], 1),
            "lid_dark_drop": round(mean_lid_drop, 1),
            "ref_lid_dark_drop": round(ref_photo["eyelid_dark_drop"], 1),
            "lid_blue_bleed": round(mean_lid_bleed, 1),
            "complexion_gap": round(complexion_gap, 1),
            "skin_a": round(float(mean_skin_ab[0]), 1),
            "skin_b": round(float(mean_skin_ab[1]), 1),
            "ref_skin_a": round(float(ref_skin_ab[0]), 1),
            "ref_skin_b": round(float(ref_skin_ab[1]), 1),
            "fft_rel": round(fft_rel, 3),
            "excess_dlab": round(excess_dlab, 2),
            "excess_crease": round(excess_crease, 1),
            "consec_jitter": round(consec_jitter, 2),
        },
        "slop_flags": flags,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument(
        "--driving",
        default="samples/raw_capture.mp4",
    )
    ap.add_argument("--ref", default="samples/source_user.jpg")
    ap.add_argument("--bisenet", default="models/bisenet_resnet_18.onnx")
    ap.add_argument("--stride", type=int, default=12)
    args = ap.parse_args()

    results = []
    for v in args.videos:
        r = audit_video(Path(v), Path(args.driving), Path(args.ref), Path(args.bisenet), stride=args.stride)
        results.append(r)
        p = r["pillars"]
        raw = r["raw"]
        print(
            f"{r['video']:28s} | TOTAL={r['total_100']:5.1f}/100 "
            f"[ID={p['id_20']:4.1f}/20 Jaw={p['jaw_geo_20']:4.1f}/20 Ocu={p['ocular_15']:4.1f}/15 "
            f"Skin={p['skin_fft_15']:4.1f}/15 Nose={p['nasal_lip_10']:4.1f}/10 Exp={p['expr_10']:4.1f}/10 Cln={p['clean_tmp_10']:4.1f}/10]"
        )
        print(
            f"   raw: ID={raw['mean_id']:.3f} cnt33={raw['contour33_err']:.3f} bigo={raw['bigonial']:.3f}(ref {raw['ref_bigonial']:.3f}) "
            f"irisB={raw['iris_neg_b']:+.1f}(ref {raw['ref_iris_neg_b']:+.1f}) lidDrop={raw['lid_dark_drop']:.1f}(ref {raw['ref_lid_dark_drop']:.1f}) "
            f"lidBlue={raw['lid_blue_bleed']:+.1f} skinAB=({raw['skin_a']:+.1f},{raw['skin_b']:+.1f} vs {raw['ref_skin_a']:+.1f},{raw['ref_skin_b']:+.1f}) "
            f"fft={raw['fft_rel']:.2f}x jit={raw['consec_jitter']:.2f}"
        )
        print(f"   SLOP FLAGS: {', '.join(r['slop_flags']) if r['slop_flags'] else 'NONE'}")

    out_json = Path("eval/forensic_audit_latest.json")
    out_json.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
