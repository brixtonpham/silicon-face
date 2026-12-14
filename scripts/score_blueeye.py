#!/usr/bin/env python3
"""
100-Point Forensic & Biometric Face-Swap Evaluation Scorecard (Target 1: Blue-Eyed European Man).

Evaluates any 1080p swapped video against the user's real 15.9s driving capture and
`samples/source_user.jpg` across 6 comprehensive biometric axes:
  1. Global Identity Biometrics (25 pts): ArcFace w600k_r50 Mean ID, Side-Angle ID, Worst-10% ID
  2. Craniofacial & Face-Contour Biometrics (20 pts): 106-pt landmark jaw/cheek contour shape
     (Procrustes outer silhouette) + 8 craniofacial ratios (jaw/cheek, face H/W, nose W/IOD,
     nose L/H, eye H/W, brow-to-eye/IOD, mouth W/IOD, chin/H) vs source_user.jpg
  3. Ocular / Blue-Eye Biometrics (15 pts): Iris blueness (-Lab b* & B-R) inside BiSeNet eye mask
  4. Skin Boundary Continuity & Micro-Texture Sharpness (15 pts): Face-vs-neck/ear boundary
     color continuity (Delta-Lab) + Face & Eye Laplacian sharpness
  5. Dynamic Expression & Blink Fidelity (15 pts): Eye-openness & mouth-openness MAE vs driving
  6. Temporal Stability (10 pts): Frame-to-frame skin-tone Lab jitter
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

# InsightFace 2d106det standard semantic index ranges:
# 0..32: outer face jaw/cheek contour (33 pts, chin at 0, left cheek 1..16, right cheek 17..32)
# 33..42: left eye, 87..96: right eye, 43..51: left brow, 97..105: right brow
# 72..86: nose bridge & alar base, 52..71: outer & inner lips


def estimate_yaw(kps: np.ndarray) -> float:
    le, re, nose = kps[0], kps[1], kps[2]
    eye_mid = 0.5 * (le + re)
    ex = re - le
    iod = float(np.linalg.norm(ex)) + 1e-3
    ux = ex / iod
    nose_x = float(np.dot(nose - eye_mid, ux)) / iod
    return float(np.clip(nose_x * 2.5, -1.0, 1.0))


def extract_craniofacial_biometrics(lmk106: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Return:
      - ratios (8-D vector): pose-normalized craniofacial proportions
      - contour_norm (33x2): translation/scale/rotation-normalized outer face contour
    """
    le_c = lmk106[33:43].mean(axis=0)
    re_c = lmk106[87:97].mean(axis=0)
    eye_vec = re_c - le_c
    iod = float(np.linalg.norm(eye_vec)) + 1e-3
    angle = np.arctan2(eye_vec[1], eye_vec[0])
    ca, sa = np.cos(-angle), np.sin(-angle)
    R = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)

    eye_mid = 0.5 * (le_c + re_c)
    pts = ((lmk106 - eye_mid) @ R.T) / iod

    contour = pts[0:33]  # outer jawline/cheek silhouette in IOD units
    jaw_w_top = float(contour[:, 0].max() - contour[:, 0].min())
    # Lower jaw width (bottom 40% of contour points)
    y_min, y_max = float(contour[:, 1].min()), float(contour[:, 1].max())
    lower_pts = contour[contour[:, 1] > y_min + 0.60 * (y_max - y_min)]
    jaw_w_low = float(lower_pts[:, 0].max() - lower_pts[:, 0].min()) if len(lower_pts) >= 4 else jaw_w_top * 0.7

    brow_y = float(0.5 * (pts[43:52, 1].min() + pts[97:106, 1].min()))
    chin_y = float(contour[:, 1].max())
    face_h = max(chin_y - brow_y, 0.5)

    nose = pts[72:87]
    nose_w = float(nose[:, 0].max() - nose[:, 0].min())
    nose_h = float(nose[:, 1].max() - nose[:, 1].min())

    le = pts[33:43]
    re = pts[87:97]
    eye_w = 0.5 * ((le[:, 0].max() - le[:, 0].min()) + (re[:, 0].max() - re[:, 0].min()))
    eye_h = 0.5 * ((le[:, 1].max() - le[:, 1].min()) + (re[:, 1].max() - re[:, 1].min()))
    brow_gap = float(0.5 * ((le[:, 1].min() - pts[43:52, 1].mean()) + (re[:, 1].min() - pts[97:106, 1].mean())))

    mouth = pts[52:72]
    mouth_w = float(mouth[:, 0].max() - mouth[:, 0].min())
    chin_h = max(chin_y - float(mouth[:, 1].max()), 0.05)

    ratios = np.array(
        [
            jaw_w_low / max(jaw_w_top, 0.5),   # 0: lower-jaw to bizygomatic taper
            face_h / max(jaw_w_top, 0.5),      # 1: face height-to-width index
            nose_w,                            # 2: alar nose width / IOD
            nose_h / face_h,                   # 3: nose length / face height
            eye_h / max(eye_w, 0.1),           # 4: palpebral eye aperture ratio
            brow_gap,                          # 5: brow-to-eye ridge gap / IOD
            mouth_w,                           # 6: mouth width / IOD
            chin_h / face_h,                   # 7: chin height / face height
        ],
        dtype=np.float32,
    )
    return ratios, contour


def landmark_openness(lmk106: np.ndarray) -> tuple[float, float]:
    iod = float(np.linalg.norm(lmk106[38] - lmk106[88])) + 1e-3
    le_pts = lmk106[33:43]
    re_pts = lmk106[87:97]
    eye_h = 0.5 * ((le_pts[:, 1].max() - le_pts[:, 1].min()) + (re_pts[:, 1].max() - re_pts[:, 1].min())) / iod
    mouth_pts = lmk106[52:72]
    mouth_h = float(mouth_pts[:, 1].max() - mouth_pts[:, 1].min()) / iod
    return float(eye_h), float(mouth_h)


def measure_ocular_and_boundary(
    bgr: np.ndarray, kps: np.ndarray, bisenet: ort.InferenceSession
) -> tuple[float, float, float, np.ndarray, float]:
    """Return (iris_blueness_neg_b, iris_b_minus_r, eye_sharp, skin_lab_mean, boundary_delta_lab)."""
    tform = SimilarityTransform()
    tform.estimate(kps, ARCFACE_128 * 512.0)
    crop_bgr = cv2.warpAffine(bgr, tform.params[:2], (512, 512), flags=cv2.INTER_CUBIC)
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    blob = np.transpose((crop_rgb - mean) / std, (2, 0, 1))[None, ...]
    logits = bisenet.run(None, {bisenet.get_inputs()[0].name: blob})[0][0]
    cls = np.argmax(logits, axis=0)

    eye_mask = (cls == 4) | (cls == 5)
    skin_mask = cls == 1
    neck_ear_mask = (cls == 7) | (cls == 8) | (cls == 14)

    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    if eye_mask.sum() >= 30:
        eye_l = lab[:, :, 0][eye_mask]
        eye_b = lab[:, :, 2][eye_mask] - 128.0
        eye_bgr = crop_bgr[eye_mask].astype(np.float32)
        mid = (eye_l > 35) & (eye_l < 185)
        if mid.sum() >= 15:
            blueness = float(-np.mean(eye_b[mid]))
            b_minus_r = float(np.mean(eye_bgr[mid, 0] - eye_bgr[mid, 2]))
        else:
            blueness = float(-np.mean(eye_b))
            b_minus_r = float(np.mean(eye_bgr[:, 0] - eye_bgr[:, 2]))
        ys, xs = np.where(eye_mask)
        y1, y2 = max(0, ys.min() - 6), min(512, ys.max() + 6)
        x1, x2 = max(0, xs.min() - 6), min(512, xs.max() + 6)
        eye_gray = cv2.cvtColor(crop_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        eye_sharp = float(cv2.Laplacian(eye_gray, cv2.CV_64F).var() ** 0.5)
    else:
        blueness, b_minus_r, eye_sharp = -10.0, -20.0, 0.0

    skin_lab = lab[skin_mask].mean(axis=0) if skin_mask.sum() >= 100 else np.array([128.0, 128.0, 128.0])
    # Face-to-neck/ear boundary color continuity (lower Delta-Lab = seamless skin tone transition)
    if skin_mask.sum() >= 100 and neck_ear_mask.sum() >= 80:
        neck_lab = lab[neck_ear_mask].mean(axis=0)
        boundary_delta = float(np.linalg.norm((skin_lab - neck_lab) * np.array([0.4, 1.0, 1.0])))
    else:
        boundary_delta = 6.0

    return blueness, b_minus_r, eye_sharp, skin_lab, boundary_delta


def score_video(
    swap_video: Path,
    driving_video: Path,
    ref_image: Path,
    bisenet_path: Path,
    stride: int = 12,
) -> dict:
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    bisenet = ort.InferenceSession(str(bisenet_path), providers=["CPUExecutionProvider"])

    ref_bgr = cv2.imread(str(ref_image))
    ref_face = app.get(ref_bgr)[0]
    ref_emb = ref_face.embedding / np.linalg.norm(ref_face.embedding)
    ref_blueness, ref_bmr, _, _, _ = measure_ocular_and_boundary(ref_bgr, ref_face.kps, bisenet)
    ref_ratios, ref_contour = extract_craniofacial_biometrics(ref_face.landmark_2d_106)

    cap_s = cv2.VideoCapture(str(swap_video))
    cap_d = cv2.VideoCapture(str(driving_video))

    all_ids, front_ids, side_ids = [], [], []
    bluenesses, bmrs, face_sharps, eye_sharps, boundary_deltas = [], [], [], [], []
    ratio_errs, contour_errs = [], []
    drv_eye_o, swp_eye_o, drv_mouth_o, swp_mouth_o = [], [], [], []
    skin_labs = []

    idx = 0
    while True:
        ok_s, fr_s = cap_s.read()
        ok_d, fr_d = cap_d.read()
        if not ok_s or not ok_d:
            break
        if idx % stride == 0:
            fs_s = app.get(fr_s)
            fs_d = app.get(fr_d)
            if fs_s and fs_d:
                f_s = max(fs_s, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                f_d = max(fs_d, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                emb = f_s.embedding / np.linalg.norm(f_s.embedding)
                sim = float(np.dot(ref_emb, emb))
                yaw = abs(estimate_yaw(f_d.kps))
                all_ids.append(sim)
                if yaw < 0.28:
                    front_ids.append(sim)
                else:
                    side_ids.append(sim)

                bn, bmr, esh, slab, bdel = measure_ocular_and_boundary(fr_s, f_s.kps, bisenet)
                bluenesses.append(bn)
                bmrs.append(bmr)
                eye_sharps.append(esh)
                skin_labs.append(slab)
                boundary_deltas.append(bdel)

                x1, y1, x2, y2 = [max(0, int(v)) for v in f_s.bbox]
                fg = cv2.cvtColor(fr_s[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
                face_sharps.append(float(cv2.Laplacian(fg, cv2.CV_64F).var() ** 0.5))

                if f_s.landmark_2d_106 is not None and f_d.landmark_2d_106 is not None:
                    eo_d, mo_d = landmark_openness(f_d.landmark_2d_106)
                    eo_s, mo_s = landmark_openness(f_s.landmark_2d_106)
                    drv_eye_o.append(eo_d)
                    swp_eye_o.append(eo_s)
                    drv_mouth_o.append(mo_d)
                    swp_mouth_o.append(mo_s)

                    # Evaluate craniofacial geometry & jaw contour on near-frontal poses (|yaw| < 0.25)
                    if yaw < 0.25:
                        r_s, c_s = extract_craniofacial_biometrics(f_s.landmark_2d_106)
                        ratio_errs.append(float(np.mean(np.abs(r_s - ref_ratios))))
                        contour_errs.append(float(np.mean(np.linalg.norm(c_s - ref_contour, axis=1))))
        idx += 1

    cap_s.release()
    cap_d.release()

    mean_id = float(np.mean(all_ids))
    front_id = float(np.mean(front_ids)) if front_ids else mean_id
    side_id = float(np.mean(side_ids)) if side_ids else mean_id
    worst10_id = float(np.percentile(all_ids, 10))
    max_id = float(np.max(all_ids))

    mean_ratio_err = float(np.mean(ratio_errs)) if ratio_errs else 0.15
    mean_contour_err = float(np.mean(contour_errs)) if contour_errs else 0.25

    mean_blue = float(np.mean(bluenesses))
    mean_bmr = float(np.mean(bmrs))
    mean_fsharp = float(np.mean(face_sharps))
    mean_esharp = float(np.mean(eye_sharps))
    mean_bdel = float(np.mean(boundary_deltas))

    eye_mae = float(np.mean(np.abs(np.array(drv_eye_o) - np.array(swp_eye_o)))) if drv_eye_o else 0.05
    mouth_mae = float(np.mean(np.abs(np.array(drv_mouth_o) - np.array(swp_mouth_o)))) if drv_mouth_o else 0.05

    slab_arr = np.array(skin_labs)
    lab_jitter = float(np.mean(np.linalg.norm(np.diff(slab_arr, axis=0), axis=1))) if len(slab_arr) > 2 else 5.0

    # --- 100-Point Biometric Scorecard ---
    # 1. Global Identity Biometrics (25 pts)
    id_comp = 0.50 * mean_id + 0.30 * side_id + 0.20 * worst10_id
    pts_id = float(np.clip((id_comp - 0.50) / (0.88 - 0.50), 0.0, 1.0) * 25.0)

    # 2. Craniofacial & Face-Contour Biometrics (20 pts)
    # ratio_err: 0.02 (near exact) -> 10 pts, 0.16 -> 0 pts
    # contour_err (in IOD units): 0.04 -> 10 pts, 0.24 -> 0 pts
    pts_geo = float(
        np.clip(1.0 - (mean_ratio_err - 0.02) / 0.14, 0.0, 1.0) * 10.0
        + np.clip(1.0 - (mean_contour_err - 0.04) / 0.20, 0.0, 1.0) * 10.0
    )

    # 3. Ocular / Blue-Eye Biometrics (15 pts)
    blue_gap = abs(ref_blueness - mean_blue)
    bmr_gap = abs(ref_bmr - mean_bmr)
    pts_blue = float(
        0.6 * np.clip(1.0 - blue_gap / 14.0, 0.0, 1.0) * 15.0
        + 0.4 * np.clip(1.0 - bmr_gap / 35.0, 0.0, 1.0) * 15.0
    )

    # 4. Skin Boundary Continuity & Micro-Texture Sharpness (15 pts)
    pts_bound = float(np.clip(1.0 - (mean_bdel - 3.0) / 14.0, 0.0, 1.0) * 6.0)
    pts_sharp = float(
        0.5 * np.clip((mean_fsharp - 2.0) / 3.0, 0.0, 1.0) * 9.0
        + 0.5 * np.clip((mean_esharp - 4.0) / 10.0, 0.0, 1.0) * 9.0
    )
    pts_tex = pts_bound + pts_sharp

    # 5. Dynamic Expression & Blink Fidelity (15 pts)
    expr_err = 0.5 * eye_mae + 0.5 * mouth_mae
    pts_expr = float(np.clip(1.0 - expr_err / 0.08, 0.0, 1.0) * 15.0)

    # 6. Temporal Stability (10 pts)
    pts_temp = float(np.clip(1.0 - (lab_jitter - 0.5) / 5.0, 0.0, 1.0) * 10.0)

    total = pts_id + pts_geo + pts_blue + pts_tex + pts_expr + pts_temp

    return {
        "video": str(swap_video.name),
        "frames_eval": len(all_ids),
        "total_score_100": round(total, 2),
        "breakdown": {
            "identity_25": round(pts_id, 2),
            "craniofacial_20": round(pts_geo, 2),
            "blue_eye_15": round(pts_blue, 2),
            "boundary_sharp_15": round(pts_tex, 2),
            "expression_15": round(pts_expr, 2),
            "temporal_10": round(pts_temp, 2),
        },
        "raw_metrics": {
            "mean_id": round(mean_id, 4),
            "front_id": round(front_id, 4),
            "side_id": round(side_id, 4),
            "worst10_id": round(worst10_id, 4),
            "max_id": round(max_id, 4),
            "cranio_ratio_mae": round(mean_ratio_err, 4),
            "jaw_contour_mae": round(mean_contour_err, 4),
            "eye_blueness_neg_b": round(mean_blue, 2),
            "ref_blueness_neg_b": round(ref_blueness, 2),
            "eye_b_minus_r": round(mean_bmr, 2),
            "ref_b_minus_r": round(ref_bmr, 2),
            "boundary_delta_lab": round(mean_bdel, 2),
            "face_sharp": round(mean_fsharp, 2),
            "eye_sharp": round(mean_esharp, 2),
            "eye_open_mae": round(eye_mae, 4),
            "mouth_open_mae": round(mouth_mae, 4),
            "skin_lab_jitter": round(lab_jitter, 2),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+", type=Path)
    ap.add_argument(
        "--driving",
        type=Path,
        default=Path("samples/raw_capture.mp4"),
    )
    ap.add_argument("--ref", type=Path, default=Path("samples/source_user.jpg"))
    ap.add_argument("--bisenet", type=Path, default=Path("models/bisenet_resnet_18.onnx"))
    ap.add_argument("--stride", type=int, default=12)
    args = ap.parse_args()

    results = []
    for vp in args.videos:
        res = score_video(vp, args.driving, args.ref, args.bisenet, stride=args.stride)
        results.append(res)
        b = res["breakdown"]
        m = res["raw_metrics"]
        print(
            f"{res['video']:32s} | TOTAL={res['total_score_100']:5.1f}/100 "
            f"[ID={b['identity_25']:4.1f}/25 Geo={b['craniofacial_20']:4.1f}/20 Eye={b['blue_eye_15']:4.1f}/15 "
            f"Tex={b['boundary_sharp_15']:4.1f}/15 Exp={b['expression_15']:4.1f}/15 Tmp={b['temporal_10']:4.1f}/10] "
            f"| ID={m['mean_id']:.3f} jaw={m['jaw_contour_mae']:.3f} blue={m['eye_blueness_neg_b']:+.1f}(ref {m['ref_blueness_neg_b']:+.1f}) "
            f"dLab={m['boundary_delta_lab']:.1f}"
        )


if __name__ == "__main__":
    main()
