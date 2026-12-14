#!/usr/bin/env python3
"""Objective Face-Swap Evaluation Harness for silicon-face vs Deep-Live-Cam.

Measures quantitative face-swap quality and temporal stability metrics grounded
in IDBench-V / AlphaFace / CASIA survey protocols:
  1. ID Cosine Similarity (Source -> Output, ArcFace W600K)       [Higher ↑]
  2. Eye Color Preservation (CIE Lab Delta-E, Source -> Output)   [Lower  ↓]
  3. Landmark / Expression NME (Target -> Output, 106-pt & 5-pt)  [Lower  ↓]
  4. Skin Tone Match (CIE Lab Delta-E, Target skin vs Output skin)[Lower  ↓]
  5. Background / Halo Integrity (Non-face PSNR dB & MAE)         [Higher ↑]
  6. Seam Continuity (Mask-boundary gradient ratio)               [Lower  ↓]
  7. Face Sharpness (Laplacian variance inside face ROI)          [Higher ↑]
  8. Video Temporal Stability (ID std, landmark jitter, flicker)  [Lower  ↓]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

# Allow importing insightface from repo venv
import insightface
from insightface.app import FaceAnalysis

_FA: Optional[FaceAnalysis] = None
_BISENET: Optional[ort.InferenceSession] = None

BISENET_PATH = os.environ.get("BISENET_MODEL_PATH", "models/bisenet_resnet_18.onnx")


def get_face_analyser() -> FaceAnalysis:
    global _FA
    if _FA is None:
        _FA = FaceAnalysis(
            name="buffalo_l",
            providers=["CPUExecutionProvider"],
            allowed_modules=["detection", "recognition", "landmark_2d_106"],
        )
        _FA.prepare(ctx_id=0, det_size=(640, 640))
    return _FA


def get_bisenet() -> Optional[ort.InferenceSession]:
    global _BISENET
    if _BISENET is None and os.path.exists(BISENET_PATH):
        _BISENET = ort.InferenceSession(BISENET_PATH, providers=["CPUExecutionProvider"])
    return _BISENET


def get_primary_face(img: np.ndarray):
    faces = get_face_analyser().get(img)
    if not faces:
        return None
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))


def parse_face_regions(img: np.ndarray, face) -> Optional[np.ndarray]:
    """Return 19-class BiSeNet semantic map in full-image coordinates."""
    sess = get_bisenet()
    if sess is None or face is None:
        return None
    h, w = img.shape[:2]
    x1, y1, x2, y2 = face.bbox.astype(int)
    bw, bh = x2 - x1, y2 - y1
    pad = int(max(bw, bh) * 0.35)
    cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
    cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
    crop = img[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None
    inp = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_LINEAR)
    inp = inp[:, :, ::-1].astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    inp = ((inp - mean) / std).transpose(2, 0, 1)[None]
    out = sess.run(None, {sess.get_inputs()[0].name: inp})[0][0]
    cls = out.argmax(axis=0).astype(np.uint8)
    cls_crop = cv2.resize(cls, (cx2 - cx1, cy2 - cy1), interpolation=cv2.INTER_NEAREST)
    full = np.zeros((h, w), dtype=np.uint8)
    full[cy1:cy2, cx1:cx2] = cls_crop
    return full


def lab_mean(img_bgr: np.ndarray, mask: np.ndarray) -> Optional[np.ndarray]:
    if mask is None or mask.sum() < 10:
        return None
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Convert OpenCV [0..255] Lab to standard CIE L*[0..100], a*[-128..127], b*[-128..127]
    pts = lab[mask]
    L = pts[:, 0] * (100.0 / 255.0)
    a = pts[:, 1] - 128.0
    b = pts[:, 2] - 128.0
    return np.array([L.mean(), a.mean(), b.mean()], dtype=np.float64)


def eye_iris_lab(img_bgr: np.ndarray, face) -> Optional[np.ndarray]:
    """Sample inner iris pixels around detected left & right eye centers."""
    if face is None or face.kps is None:
        return None
    h, w = img_bgr.shape[:2]
    iod = float(np.linalg.norm(face.kps[0] - face.kps[1]))
    r = max(3, int(round(iod * 0.065)))
    mask = np.zeros((h, w), dtype=bool)
    for pt in (face.kps[0], face.kps[1]):
        cx, cy = int(round(pt[0])), int(round(pt[1]))
        yy, xx = np.ogrid[:h, :w]
        circle = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        mask |= circle
    # Exclude darkest pupil center (keep mid-luminance iris ring)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    vals = gray[mask]
    if vals.size < 10:
        return None
    lo, hi = np.percentile(vals, [25, 85])
    iris_mask = mask & (gray >= lo) & (gray <= hi)
    return lab_mean(img_bgr, iris_mask if iris_mask.sum() >= 8 else mask)


def evaluate_image_pair(
    source_path: str, target_path: str, output_path: str, label: str = ""
) -> Dict[str, Any]:
    src = cv2.imread(source_path)
    tgt = cv2.imread(target_path)
    out = cv2.imread(output_path)
    assert src is not None, f"Cannot read {source_path}"
    assert tgt is not None, f"Cannot read {target_path}"
    assert out is not None, f"Cannot read {output_path}"

    sf = get_primary_face(src)
    tf = get_primary_face(tgt)
    of = get_primary_face(out)
    assert sf is not None and tf is not None and of is not None, "Face detection failed"

    # 1. ArcFace ID Cosine Similarity (Source -> Output, and Target -> Output)
    id_sim_src = float(np.dot(sf.normed_embedding, of.normed_embedding))
    id_sim_tgt = float(np.dot(tf.normed_embedding, of.normed_embedding))

    # 2. Landmark / Expression NME (normalized by inter-ocular distance)
    iod = float(np.linalg.norm(tf.kps[0] - tf.kps[1]))
    nme_5 = float(np.mean(np.linalg.norm(tf.kps - of.kps, axis=1)) / iod * 100.0)
    nme_106 = None
    if tf.landmark_2d_106 is not None and of.landmark_2d_106 is not None:
        nme_106 = float(
            np.mean(np.linalg.norm(tf.landmark_2d_106 - of.landmark_2d_106, axis=1))
            / iod
            * 100.0
        )

    # 3. Eye-color preservation (CIE Lab Delta-E between Source iris and Output iris)
    src_eye = eye_iris_lab(src, sf)
    tgt_eye = eye_iris_lab(tgt, tf)
    out_eye = eye_iris_lab(out, of)
    eye_de_src = float(np.linalg.norm(src_eye - out_eye)) if (src_eye is not None and out_eye is not None) else None
    eye_de_tgt = float(np.linalg.norm(tgt_eye - out_eye)) if (tgt_eye is not None and out_eye is not None) else None

    # 4. Semantic parsing for skin tone, background PSNR, sharpness, and seam continuity
    cls_tgt = parse_face_regions(tgt, tf)
    h, w = tgt.shape[:2]
    if cls_tgt is not None:
        skin_mask = cls_tgt == 1
        face_mask = np.isin(cls_tgt, [1, 2, 3, 4, 5, 10, 11, 12, 13])
    else:
        x1, y1, x2, y2 = tf.bbox.astype(int)
        face_mask = np.zeros((h, w), dtype=bool)
        face_mask[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = True
        skin_mask = face_mask

    # Skin tone Delta-E (Target skin vs Output skin — lower = better lighting/skin match)
    tgt_skin_lab = lab_mean(tgt, skin_mask)
    out_skin_lab = lab_mean(out, skin_mask)
    skin_de_tgt = float(np.linalg.norm(tgt_skin_lab - out_skin_lab)) if (tgt_skin_lab is not None and out_skin_lab is not None) else None

    # Background / Non-face integrity (dilate face mask slightly to exclude hair/jaw boundary)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    dilated_face = cv2.dilate(face_mask.astype(np.uint8), kernel) > 0
    bg_mask = ~dilated_face
    bg_diff = (tgt.astype(np.float32) - out.astype(np.float32))[bg_mask]
    bg_mse = float(np.mean(bg_diff ** 2))
    bg_psnr = 99.0 if bg_mse < 1e-6 else float(10.0 * np.log10((255.0 ** 2) / bg_mse))
    bg_mae = float(np.mean(np.abs(bg_diff)))

    # Halo ring check: 15px band IMMEDIATELY outside face_mask (catches blurry oval halos!)
    outer_ring = (cv2.dilate(face_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0) & (~face_mask)
    halo_mae = float(np.mean(np.abs(tgt.astype(np.float32) - out.astype(np.float32))[outer_ring]))

    # Face sharpness (Laplacian variance inside face_mask, normalized to Target sharpness)
    gray_tgt = cv2.cvtColor(tgt, cv2.COLOR_BGR2GRAY)
    gray_out = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    lap_tgt = float(cv2.Laplacian(gray_tgt, cv2.CV_64F)[face_mask].var())
    lap_out = float(cv2.Laplacian(gray_out, cv2.CV_64F)[face_mask].var())
    sharpness_ratio = lap_out / max(lap_tgt, 1e-6)

    # Seam continuity: gradient magnitude along face boundary ring (output vs target)
    ring_seam = (cv2.dilate(face_mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) ^ (
        cv2.erode(face_mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    )
    gx_o = cv2.Sobel(gray_out, cv2.CV_32F, 1, 0, ksize=3)
    gy_o = cv2.Sobel(gray_out, cv2.CV_32F, 0, 1, ksize=3)
    gx_t = cv2.Sobel(gray_tgt, cv2.CV_32F, 1, 0, ksize=3)
    gy_t = cv2.Sobel(gray_tgt, cv2.CV_32F, 0, 1, ksize=3)
    seam_grad_out = float(np.mean(np.hypot(gx_o, gy_o)[ring_seam]))
    seam_grad_tgt = float(np.mean(np.hypot(gx_t, gy_t)[ring_seam]))
    seam_grad_ratio = seam_grad_out / max(seam_grad_tgt, 1e-6)

    return {
        "label": label or os.path.basename(output_path),
        "id_sim_src": round(id_sim_src, 4),
        "id_sim_tgt": round(id_sim_tgt, 4),
        "eye_de_src": round(eye_de_src, 2) if eye_de_src is not None else None,
        "eye_de_tgt": round(eye_de_tgt, 2) if eye_de_tgt is not None else None,
        "nme_5_pct": round(nme_5, 2),
        "nme_106_pct": round(nme_106, 2) if nme_106 is not None else None,
        "skin_de_tgt": round(skin_de_tgt, 2) if skin_de_tgt is not None else None,
        "bg_psnr_db": round(bg_psnr, 2),
        "halo_mae": round(halo_mae, 2),
        "face_lap_var": round(lap_out, 2),
        "sharpness_ratio": round(sharpness_ratio, 3),
        "seam_grad_ratio": round(seam_grad_ratio, 3),
    }


def evaluate_video(
    source_path: str, target_video: str, output_video: str, label: str = "", max_frames: int = 90
) -> Dict[str, Any]:
    src = cv2.imread(source_path)
    sf = get_primary_face(src)
    assert sf is not None

    cap_t = cv2.VideoCapture(target_video)
    cap_o = cv2.VideoCapture(output_video)
    id_sims: List[float] = []
    nme5s: List[float] = []
    kps_prev: Optional[np.ndarray] = None
    kps_jitter: List[float] = []
    flickers: List[float] = []
    prev_face_crop: Optional[np.ndarray] = None
    laps: List[float] = []

    idx = 0
    while idx < max_frames:
        rt, ft = cap_t.read()
        ro, fo = cap_o.read()
        if not rt or not ro:
            break
        tf = get_primary_face(ft)
        of = get_primary_face(fo)
        if tf is not None and of is not None:
            id_sims.append(float(np.dot(sf.normed_embedding, of.normed_embedding)))
            iod = float(np.linalg.norm(tf.kps[0] - tf.kps[1]))
            nme5s.append(float(np.mean(np.linalg.norm(tf.kps - of.kps, axis=1)) / iod * 100.0))
            # Jitter: residual landmark acceleration (Output kps delta - Target kps delta)
            if kps_prev is not None:
                err_delta = np.linalg.norm((of.kps - tf.kps) - kps_prev, axis=1).mean() / iod * 100.0
                kps_jitter.append(float(err_delta))
            kps_prev = of.kps - tf.kps

            x1, y1, x2, y2 = tf.bbox.astype(int)
            h, w = fo.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            crop = cv2.resize(fo[y1:y2, x1:x2], (128, 128))
            laps.append(float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()))
            if prev_face_crop is not None:
                flickers.append(float(np.mean(np.abs(crop.astype(np.float32) - prev_face_crop.astype(np.float32)))))
            prev_face_crop = crop
        idx += 1

    cap_t.release()
    cap_o.release()
    return {
        "label": label or os.path.basename(output_video),
        "frames_eval": len(id_sims),
        "id_sim_mean": round(float(np.mean(id_sims)), 4) if id_sims else 0.0,
        "id_sim_std": round(float(np.std(id_sims)), 4) if id_sims else 0.0,
        "nme_5_mean_pct": round(float(np.mean(nme5s)), 2) if nme5s else 0.0,
        "kps_jitter_pct": round(float(np.mean(kps_jitter)), 3) if kps_jitter else 0.0,
        "face_flicker_mae": round(float(np.mean(flickers)), 2) if flickers else 0.0,
        "face_lap_var_mean": round(float(np.mean(laps)), 2) if laps else 0.0,
    }


def print_table(rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    widths = {k: max(len(k), *(len(str(r.get(k, ""))) for r in rows)) for k in keys}
    print(" | ".join(k.ljust(widths[k]) for k in keys))
    print("-+-".join("-" * widths[k] for k in keys))
    for r in rows:
        print(" | ".join(str(r.get(k, "")).ljust(widths[k]) for k in keys))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_img = sub.add_parser("images")
    p_img.add_argument("-s", "--source", required=True)
    p_img.add_argument("-t", "--target", required=True)
    p_img.add_argument("-o", "--outputs", nargs="+", required=True, help="label=path pairs")
    p_img.add_argument("--json-out", default=None)

    p_vid = sub.add_parser("videos")
    p_vid.add_argument("-s", "--source", required=True)
    p_vid.add_argument("-t", "--target", required=True)
    p_vid.add_argument("-o", "--outputs", nargs="+", required=True, help="label=path pairs")
    p_vid.add_argument("--json-out", default=None)

    args = ap.parse_args()
    rows = []
    for item in args.outputs:
        if "=" in item:
            lbl, path = item.split("=", 1)
        else:
            lbl, path = os.path.basename(item), item
        if args.cmd == "images":
            rows.append(evaluate_image_pair(args.source, args.target, path, lbl))
        else:
            rows.append(evaluate_video(args.source, args.target, path, lbl))
    print_table(rows)
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
