#!/usr/bin/env python3
"""
Standalone 3-Layer Live Camera & Video Biometric Verification Engine (`verify_suite`).

Architecture:
  Layer 1 — Injection Attack Detection (IAD) & Stream Integrity:
      • One-time HMAC-SHA256 session token validation (30-60s TTL)
      • Client WebRTC / virtual-camera / getUserMedia monkey-patch telemetry audit
      • Frame inter-arrival timing jitter & duplicate-frame perceptual hash replay check
  Layer 2 — Active + Passive Liveness & FISWG Forensics:
      • 2a. Color Flash Reflection (`Face Flashing`, NDSS 2018): Von Kries RGB/Lab ROI
            response correlation across forehead/cheeks/nose, response lag, & 3D Lambertian variance
      • 2b. 3D Perspective Zoom Ratio: projective vs affine foreshortening as face scale changes
      • 2c. Passive Anti-Spoofing (`MiniFASNetV2` ONNX, class 1 = Live) + FISWG v2.0 19-component
            craniofacial silhouette, ocular/two-sided eyelid-halo, complexion, FFT & crease forensics
  Layer 3 — Dual-Backbone 1:1 Face Matching & 1:N Deduplication:
      • Independent ensemble: `ArcFace w600k_r50` (WebFace600K) + `AdaFace IR-50` (MS1MV2 ONNX)
      • Center + Side-Angle + Worst-10% 3-pose verification
      • Local SQLite 1:N vector deduplication store (`verify_suite/dedupe.sqlite`)

CLI Usage (Video / Offline Audit):
  python3 \
      verify_suite/verifier.py --ref samples/source_user.jpg eval/blueeye_base_1c_pro.mp4 eval/blueeye_ft_v5_fast.mp4
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from insightface.app import FaceAnalysis
from skimage.transform import SimilarityTransform

ROOT_DIR = Path(__file__).resolve().parent.parent
SUITE_DIR = Path(__file__).resolve().parent
MODELS_DIR = SUITE_DIR / "models"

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
ARCFACE_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

VIRTUAL_CAM_KEYWORDS = (
    "obs",
    "manycam",
    "snap camera",
    "vcam",
    "camtwist",
    "virtual",
    "droidcam",
    "iriun",
    "epoccam",
    "mmhmm",
    "xsplit",
    "ecamm",
    "camo",
    "reincubate",
    "screen capture",
)


def estimate_yaw(kps: np.ndarray) -> float:
    le, re, nose = kps[0], kps[1], kps[2]
    return float((nose[0] - 0.5 * (le[0] + re[0])) / max(float(np.linalg.norm(re - le)), 1.0))


def estimate_pitch(kps: np.ndarray) -> float:
    le, re, nose, lm, rm = kps[0], kps[1], kps[2], kps[3], kps[4]
    eye_y = 0.5 * (le[1] + re[1])
    mouth_y = 0.5 * (lm[1] + rm[1])
    return float((nose[1] - eye_y) / max(abs(mouth_y - eye_y), 1.0) - 0.50)


def frame_dhash(bgr: np.ndarray) -> int:
    small = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    h = 0
    for bit in diff.flatten():
        h = (h << 1) | int(bit)
    return h


def high_freq_fft_ratio(bgr_crop: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    P = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2((gray - gray.mean()) * win))) ** 2)
    yy, xx = np.ogrid[:h, :w]
    r = np.sqrt(((yy - h // 2) / float(h // 2)) ** 2 + ((xx - w // 2) / float(w // 2)) ** 2)
    return float(P[(r >= 0.22) & (r <= 0.46)].mean() / max(P[(r >= 0.03) & (r < 0.22)].mean(), 1e-5))


class DedupeStore:
    """Layer 3 1:N local vector deduplication store backed by SQLite."""

    def __init__(self, db_path: Path = SUITE_DIR / "dedupe.sqlite"):
        self.db_path = db_path
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS identities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                label TEXT NOT NULL,
                created_at REAL NOT NULL,
                arcface BLOB NOT NULL,
                adaface BLOB NOT NULL
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS probe_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at REAL NOT NULL,
                device_hash TEXT NOT NULL,
                arcface BLOB NOT NULL,
                adaface BLOB NOT NULL
            )
            """
        )
        self.conn.commit()

    def search_1n(self, arc_emb: np.ndarray, ada_emb: np.ndarray, threshold: float = 0.65) -> list[dict]:
        rows = self.conn.execute("SELECT id, label, created_at, arcface, adaface FROM identities").fetchall()
        matches = []
        for row_id, label, created_at, arc_b, ada_b in rows:
            a1 = np.frombuffer(arc_b, dtype=np.float32)
            a2 = np.frombuffer(ada_b, dtype=np.float32)
            s_arc = float(np.dot(arc_emb, a1))
            s_ada = float(np.dot(ada_emb, a2))
            comb = 0.5 * (s_arc + s_ada)
            if comb >= threshold:
                matches.append(
                    {
                        "id": row_id,
                        "label": label,
                        "arcface_sim": round(s_arc, 4),
                        "adaface_sim": round(s_ada, 4),
                        "combined_sim": round(comb, 4),
                    }
                )
        matches.sort(key=lambda m: m["combined_sim"], reverse=True)
        return matches

    def enroll(self, label: str, arc_emb: np.ndarray, ada_emb: np.ndarray) -> int:
        cur = self.conn.execute(
            "INSERT INTO identities (label, created_at, arcface, adaface) VALUES (?, ?, ?, ?)",
            (label, time.time(), arc_emb.astype(np.float32).tobytes(), ada_emb.astype(np.float32).tobytes()),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def record_and_check_velocity(
        self,
        arc_emb: np.ndarray,
        ada_emb: np.ndarray,
        device_hash: str = "",
        window_sec: float = 300.0,
        record: bool = True,
    ) -> dict:
        """
        Multi-Session Velocity & Embedding Cluster Analysis:
        - Counts repeat attempts from the same device or same face cluster inside `window_sec`.
        - Detects multi-subject burst switching (distinct faces submitted from the same device hash).
        """
        now = time.time()
        cutoff = now - window_sec
        rows = self.conn.execute(
            "SELECT device_hash, arcface, adaface FROM probe_events WHERE created_at >= ?",
            (cutoff,),
        ).fetchall()

        same_device_count = 0
        same_face_count = 0
        distinct_clusters: list[tuple[np.ndarray, np.ndarray]] = []
        for dh, a1_b, a2_b in rows:
            a1 = np.frombuffer(a1_b, dtype=np.float32)
            a2 = np.frombuffer(a2_b, dtype=np.float32)
            sim = 0.5 * (float(np.dot(arc_emb, a1)) + float(np.dot(ada_emb, a2)))
            if sim >= 0.72:
                same_face_count += 1
            if device_hash and dh == device_hash:
                same_device_count += 1
                if not any(
                    0.5 * (float(np.dot(a1, c1)) + float(np.dot(a2, c2))) >= 0.65
                    for c1, c2 in distinct_clusters
                ):
                    distinct_clusters.append((a1, a2))

        if device_hash and not any(
            0.5 * (float(np.dot(arc_emb, c1)) + float(np.dot(ada_emb, c2))) >= 0.65
            for c1, c2 in distinct_clusters
        ):
            distinct_clusters.append((arc_emb, ada_emb))

        if record:
            self.conn.execute(
                "INSERT INTO probe_events (created_at, device_hash, arcface, adaface) VALUES (?, ?, ?, ?)",
                (now, device_hash or "local", arc_emb.astype(np.float32).tobytes(), ada_emb.astype(np.float32).tobytes()),
            )
            # Prune events older than 24h so SQLite stays tiny
            self.conn.execute("DELETE FROM probe_events WHERE created_at < ?", (now - 86400.0,))
            self.conn.commit()

        flags = []
        if same_face_count >= 12 or same_device_count >= 12:
            flags.append(f"HIGH_SUBMISSION_VELOCITY (face={same_face_count}, dev={same_device_count} in 5m)")
        if device_hash and len(distinct_clusters) >= 4:
            flags.append(f"MULTI_IDENTITY_DEVICE_CLUSTER ({len(distinct_clusters)} distinct faces on 1 device in 5m)")

        return {
            "same_face_5m": same_face_count,
            "same_device_5m": same_device_count,
            "distinct_identities_on_device_5m": len(distinct_clusters) if device_hash else 1,
            "flags": flags,
        }


class SessionManager:
    """Layer 1 one-time HMAC-SHA256 signed verification session manager (60s TTL)."""

    PALETTE = [
        ("red", [255, 35, 35]),
        ("green", [35, 255, 65]),
        ("blue", [45, 95, 255]),
        ("cyan", [35, 245, 255]),
        ("magenta", [255, 45, 235]),
        ("amber", [255, 195, 35]),
    ]

    def __init__(self, ttl_sec: int = 60):
        self.secret = secrets.token_bytes(32)
        self.ttl_sec = ttl_sec
        self.sessions: dict[str, dict] = {}

    def create_session(self) -> dict:
        sid = secrets.token_urlsafe(16)
        nonce = secrets.token_hex(8)
        now = time.time()
        # Pick 5 random non-repeating consecutive colors for NDSS 2018 Face Flashing
        seq = []
        last = None
        for _ in range(5):
            choices = [c for c in self.PALETTE if c[0] != last]
            pick = choices[secrets.randbelow(len(choices))]
            seq.append({"name": pick[0], "rgb": pick[1]})
            last = pick[0]
        payload = f"{sid}:{nonce}:{int(now)}"
        sig = hmac.new(self.secret, payload.encode(), hashlib.sha256).hexdigest()
        token = f"{payload}:{sig}"
        rec = {
            "session_id": sid,
            "token": token,
            "created_at": now,
            "expires_at": now + self.ttl_sec,
            "used": False,
            "color_sequence": seq,
            "zoom_challenge": "Move slightly closer to the oval during the flash",
        }
        self.sessions[sid] = rec
        return rec

    def consume_session(self, token: str) -> tuple[bool, str, dict | None]:
        parts = token.split(":")
        if len(parts) != 4:
            return False, "MALFORMED_TOKEN", None
        sid, nonce, ts, sig = parts
        expected = hmac.new(self.secret, f"{sid}:{nonce}:{ts}".encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            return False, "INVALID_SIGNATURE", None
        rec = self.sessions.get(sid)
        if rec is None:
            return False, "UNKNOWN_SESSION", None
        if rec["used"]:
            return False, "TOKEN_REPLAY_DETECTED", None
        if time.time() > rec["expires_at"]:
            return False, "SESSION_EXPIRED", None
        rec["used"] = True
        return True, "OK", rec


class ThreeLayerBiometricVerifier:
    """Core standalone 3-Layer Biometric Verification Engine."""

    def __init__(
        self,
        bisenet_path: Path = ROOT_DIR / "models" / "bisenet_resnet_18.onnx",
        minifas_path: Path = MODELS_DIR / "minifasnet_v2.onnx",
        adaface_path: Path = MODELS_DIR / "adaface_ir50_ms1mv2.onnx",
        df_det_path: Path = MODELS_DIR / "deepfake_detector_v2.onnx",
    ):
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 4
        sess_opts.inter_op_num_threads = 1
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        self.app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=-1, det_size=(640, 640))
        self.bisenet = ort.InferenceSession(str(bisenet_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        self.minifas = ort.InferenceSession(str(minifas_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        self.adaface = ort.InferenceSession(str(adaface_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        self.df_detector = (
            ort.InferenceSession(str(df_det_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
            if df_det_path.exists()
            else None
        )
        self.dedupe = DedupeStore()

    def run_deepfake_detector(self, bgr: np.ndarray, bbox: np.ndarray) -> dict:
        """
        Neural Anti-Deepfake Detector (`Deep-Fake-Detector-v2-Model` ViT ONNX, 224x224 RGB [-1..1]).
        Class 0 = Realism, Class 1 = Deepfake (~31 ms local CPU).

        Calibrated dual-scale face crop (1.15x + 1.25x bbox) matching the model's tight
        256x256 face-crop training distribution so background walls/windows never cause
        40-45% false-positive drops on real unswapped humans while preserving full face,
        forehead, chin, and cheek-boundary forensic inspection.
        """
        if self.df_detector is None:
            return {"available": False, "real_prob": 1.0, "deepfake_prob": 0.0}
        h, w = bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        bw, bh = float(x2 - x1), float(y2 - y1)
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        in_name = self.df_detector.get_inputs()[0].name
        real_probs = []
        for scale in (1.15, 1.25):
            side = max(bw, bh) * scale
            ax1, ay1 = max(0, int(cx - side * 0.5)), max(0, int(cy - side * 0.5))
            ax2, ay2 = min(w, int(cx + side * 0.5)), min(h, int(cy + side * 0.5))
            crop = bgr[ay1:ay2, ax1:ax2]
            if crop.size == 0:
                crop = bgr
            crop224 = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(crop224, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
            blob = np.transpose(rgb, (2, 0, 1))[None, ...]
            logits = self.df_detector.run(None, {in_name: blob})[0][0]
            ex = np.exp(logits - np.max(logits))
            probs = ex / np.sum(ex)
            real_probs.append(float(probs[0]))
        real_p = float(np.mean(real_probs))
        return {
            "available": True,
            "real_prob": real_p,
            "deepfake_prob": float(1.0 - real_p),
        }

    def extract_adaface_emb(self, bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
        tf = SimilarityTransform()
        tf.estimate(kps, ARCFACE_112)
        c112 = cv2.warpAffine(bgr, tf.params[:2], (112, 112), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        # Official AdaFace ONNX: BGR float32 normalized to [-1, 1]
        x = (c112.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None, ...]
        emb = self.adaface.run(None, {"input": x})[0][0]
        return (emb / max(float(np.linalg.norm(emb)), 1e-6)).astype(np.float32)

    def run_minifasnet_pad(self, bgr: np.ndarray, bbox: np.ndarray) -> dict:
        """
        Multi-scale Passive PAD:
        1) Silent-Face-Anti-Spoofing MiniFASNetV2 (primary 2.7x crop + wide 4.0x bezel context).
        2) 2D FFT Screen-Moire periodic peak detector on the 256x256 face+surroundings luminance patch.
        """
        h, w = bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        bw, bh = max(float(x2 - x1), 1.0), max(float(y2 - y1), 1.0)

        def eval_scale(scale: float) -> tuple[float, float, float, float]:
            side = max(bw, bh) * scale
            rx1, ry1 = max(0, int(round(cx - side * 0.5))), max(0, int(round(cy - side * 0.5)))
            rx2, ry2 = min(w, int(round(cx + side * 0.5))), min(h, int(round(cy + side * 0.5)))
            sub = bgr[ry1:ry2, rx1:rx2]
            if sub.size == 0:
                return 0.5, 0.25, 0.25, 0.0
            area_cov = float((rx2 - rx1) * (ry2 - ry1)) / max(side * side, 1.0)
            crop = cv2.resize(sub, (80, 80), interpolation=cv2.INTER_LINEAR)
            x = crop.astype(np.float32).transpose(2, 0, 1)[None, ...]
            logits = self.minifas.run(None, {"input": x})[0][0]
            p = np.exp(logits - logits.max())
            p /= p.sum()
            return float(p[1]), float(p[0]), float(p[2]), area_cov

        p1_27, p0_27, p2_27, _ = eval_scale(2.7)
        p1_40, _, _, cov_40 = eval_scale(4.0)
        # Only blend wide 4.0x context when frame has enough surrounding margin (>=70% unclipped)
        if cov_40 >= 0.70:
            live_fused = 0.75 * p1_27 + 0.25 * p1_40
        else:
            live_fused = p1_27

        # 2D FFT off-axis screen-moire periodic peak detector
        moire_peak_z = self.analyze_moire_spectrum(bgr, bbox)
        return {
            "live_prob": float(live_fused),
            "live_prob_27": float(p1_27),
            "live_prob_40": float(p1_40),
            "spoof_0_prob": float(p0_27),
            "spoof_2_prob": float(p2_27),
            "moire_peak_z": round(moire_peak_z, 2),
        }

    def analyze_moire_spectrum(self, bgr: np.ndarray, bbox: np.ndarray) -> float:
        """
        Detect LCD/OLED screen-replay moire and halftone dot grids via native-resolution 2D FFT
        off-axis spectral peak detection (radial-detrended z-score).
        Natural camera images have smooth radial 1/f falloff (z ~ 4.0-6.5); periodic grids spike > 9.5.
        """
        h, w = bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        cx, cy = int(round(0.5 * (x1 + x2))), int(round(0.5 * (y1 + y2)))
        # Native-pixel 256x256 crop (no downsampling attenuation of high-freq LCD subpixel grids)
        half = 128
        rx1 = max(0, min(w - 256, cx - half)) if w >= 256 else 0
        ry1 = max(0, min(h - 256, cy - half)) if h >= 256 else 0
        patch = bgr[ry1 : ry1 + 256, rx1 : rx1 + 256]
        if patch.size == 0 or min(patch.shape[:2]) < 64:
            return 0.0
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        if gray.shape != (256, 256):
            gray = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_LINEAR)
        gray = gray.astype(np.float32)
        gray -= float(np.mean(gray))
        win = np.outer(np.hanning(256), np.hanning(256)).astype(np.float32)
        mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray * win))))
        yy, xx = np.ogrid[:256, :256]
        dy, dx = yy - 128, xx - 128
        rr = np.sqrt(dx * dx + dy * dy)
        # Subtract radial-bin median so natural 1/f falloff doesn't mask off-axis moire spikes
        r_bins = rr.astype(np.int32)
        detrend = np.zeros_like(mag)
        for rb in range(16, 120, 4):
            ring = (r_bins >= rb) & (r_bins < rb + 4) & (np.abs(dx) >= 4) & (np.abs(dy) >= 4)
            if int(ring.sum()) >= 16:
                detrend[ring] = mag[ring] - float(np.median(mag[ring]))
        ann = (rr >= 16.0) & (rr < 120.0) & (np.abs(dx) >= 4) & (np.abs(dy) >= 4)
        vals = detrend[ann]
        if vals.size < 100:
            return 0.0
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med))) * 1.4826
        peak = float(np.max(vals))
        return float((peak - med) / max(mad, 0.12))

    def run_bisenet(self, crop512: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(crop512, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(
            (rgb - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32),
            (2, 0, 1),
        )[None, ...]
        return np.argmax(self.bisenet.run(None, {self.bisenet.get_inputs()[0].name: blob})[0][0], axis=0).astype(np.uint8)

    def extract_fiswg_and_photo(self, bgr: np.ndarray, face) -> dict:
        tf = SimilarityTransform()
        tf.estimate(face.kps, ARCFACE_128 * 512.0)
        M = tf.params[:2]
        crop512 = cv2.warpAffine(bgr, M, (512, 512), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        cls = self.run_bisenet(crop512)
        lab = cv2.cvtColor(crop512, cv2.COLOR_BGR2Lab).astype(np.float32)
        L = lab[:, :, 0] * (100.0 / 255.0)
        a_s = lab[:, :, 1] - 128.0
        b_s = lab[:, :, 2] - 128.0

        lmk = face.landmark_2d_106
        pts512 = (np.hstack([lmk, np.ones((106, 1))]) @ M.T).astype(np.float32)

        # Inner iris circle + two-sided eyelid-rim skin ring
        iris_m = np.zeros((512, 512), dtype=bool)
        eye_cls = (cls == 4) | (cls == 5)
        for ci, c1, c2 in [(38, 35, 39), (88, 89, 93)]:
            cx, cy = pts512[ci]
            ew = max(float(np.linalg.norm(pts512[c1] - pts512[c2])), 16.0)
            cv2.circle(iris_m.view(np.uint8), (int(round(cx)), int(round(cy))), max(int(round(ew * 0.21)), 4), 1, -1)
        iris_v = iris_m & (L > 15.0) & (L < 68.0)
        if iris_v.sum() < 12:
            iris_v = eye_cls & (L > 15.0) & (L < 68.0)
        iris_neg_b = float(-np.mean(b_s[iris_v])) if iris_v.sum() >= 8 else -5.0

        skin_m = cls == 1
        face_px = int(np.isin(cls, [1, 2, 3, 4, 5, 6, 10, 11, 12, 13]).sum())
        eyeglass_ratio = float((cls == 6).sum() / max(face_px, 1))
        skin_L = float(np.mean(L[skin_m])) if skin_m.sum() > 50 else 65.0
        skin_a = float(np.mean(a_s[skin_m])) if skin_m.sum() > 50 else 12.0
        skin_b = float(np.mean(b_s[skin_m])) if skin_m.sum() > 50 else 15.0

        eye_u8 = eye_cls.astype(np.uint8)
        lid_ring = ((cv2.dilate(eye_u8, np.ones((11, 11), np.uint8)) - cv2.dilate(eye_u8, np.ones((3, 3), np.uint8))) > 0) & skin_m
        if lid_ring.sum() >= 15:
            lid_drop = float(skin_L - np.mean(L[lid_ring]))
            lid_db = float(abs(np.mean(b_s[lid_ring]) - skin_b))
            lid_da = float(abs(np.mean(a_s[lid_ring]) - skin_a))
        else:
            lid_drop, lid_db, lid_da = 9.0, 0.0, 0.0

        outer_neck = (cls == 14) | (cls == 7) | (cls == 8)
        if skin_m.sum() > 100 and outer_neck.sum() > 50:
            b_dlab = float(np.linalg.norm([skin_L - np.mean(L[outer_neck]), skin_a - np.mean(a_s[outer_neck]), skin_b - np.mean(b_s[outer_neck])]))
        else:
            b_dlab = 12.0

        # Craniofacial 33-pt silhouette + bigonial + 3D perspective ratio (nose/cheek vs iod)
        le, re = lmk[38], lmk[88]
        iod = max(float(np.linalg.norm(re - le)), 1.0)
        eye_mid = 0.5 * (le + re)
        d = re - le
        ang = np.arctan2(d[1], d[0])
        c, s = np.cos(-ang), np.sin(-ang)
        R = np.array([[c, -s], [s, c]], dtype=np.float32)
        contour33 = ((lmk[:33] - eye_mid) @ R.T) / iod

        cheek_w = max(float(np.linalg.norm(lmk[1] - lmk[17])), 1.0)
        jaw_w = 0.5 * (float(np.linalg.norm(lmk[9] - lmk[25])) + float(np.linalg.norm(lmk[13] - lmk[29])))
        brow_mid = 0.5 * (lmk[49] + lmk[100])
        face_h = max(float(np.linalg.norm(lmk[0] - brow_mid)), 1.0)
        # 3D perspective cue: as a 3D face moves closer to a wide-angle lens, nose width/cheek width rises
        nose_w = float(np.linalg.norm(lmk[83] - lmk[77]))
        persp_ratio = nose_w / cheek_w

        eo = 0.5 * (
            float(np.linalg.norm(lmk[40] - lmk[33])) / max(float(np.linalg.norm(lmk[35] - lmk[39])), 1.0)
            + float(np.linalg.norm(lmk[90] - lmk[87])) / max(float(np.linalg.norm(lmk[89] - lmk[93])), 1.0)
        )
        mo = float(np.linalg.norm(lmk[66] - lmk[62])) / max(float(np.linalg.norm(lmk[52] - lmk[61])), 1.0)

        gray = cv2.cvtColor(crop512, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gmag = np.sqrt(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) ** 2)
        su8 = skin_m.astype(np.uint8)
        ocheek = (cv2.erode(su8, np.ones((7, 7), np.uint8)) - cv2.erode(su8, np.ones((35, 35), np.uint8))) > 0
        ocheek[:240, :] = False
        crease_p95 = float(np.percentile(gmag[ocheek], 95)) if ocheek.sum() > 50 else 20.0

        # --- ISO/IEC 29794-5 / OFIQ Quality & Compliance metrics (zero extra model calls!) ---
        # 1) Left vs Right cheek illumination asymmetry (directional shadow detector)
        yy512, xx512 = np.ogrid[:512, :512]
        cheek_band = skin_m & (yy512 >= 170) & (yy512 <= 380)
        l_cheek_m = cheek_band & (xx512 < 256)
        r_cheek_m = cheek_band & (xx512 >= 256)
        if int(l_cheek_m.sum()) >= 120 and int(r_cheek_m.sum()) >= 120:
            shadow_asym = float(abs(np.mean(L[l_cheek_m]) - np.mean(L[r_cheek_m])))
        else:
            shadow_asym = 0.0

        # 2) Specular glare / blowout fraction on face skin
        max_rgb = np.max(crop512, axis=2)
        glare_ratio = float(((L > 95.0) | (max_rgb >= 250))[skin_m].mean()) if int(skin_m.sum()) >= 50 else 0.0

        # 3) Focus / sharpness (Laplacian variance inside face region)
        lap_face = cv2.Laplacian(gray[112:400, 112:400], cv2.CV_32F, ksize=3)
        focus_var = float(np.var(lap_face))

        # 4) Neutral expression smile stretch (mouth width / IOD)
        mouth_w = float(np.linalg.norm(lmk[61] - lmk[52]))
        smile_ratio = mouth_w / iod

        # 5) Headwear (`hat` == 18) and lower-face / mask occlusion (nose + lips visibility)
        hat_px = int((cls[:200, :] == 18).sum())
        hat_ratio = float(hat_px / max(face_px, 1))
        nose_lip_px = int(np.isin(cls, [10, 12, 13]).sum())
        lower_face_vis = float(nose_lip_px / max(face_px, 1))

        # 6) 3D topographic relief from `buffalo_l` `1k3d68` 3D landmarks (if available)
        lmk3d = getattr(face, "landmark_3d_68", None)
        if lmk3d is not None and len(lmk3d) >= 34:
            z_nose = float(lmk3d[30, 2])
            z_cheeks = 0.5 * (float(lmk3d[1, 2]) + float(lmk3d[15, 2]))
            nose_z_relief = float(abs(z_nose - z_cheeks) / iod)
        else:
            nose_z_relief = 0.0

        # 7) NPR (Neighboring Pixel Relationships, CVPR 2024) + Interior vs Neck-Skin HF ratio:
        # Compare robust median 2x2 upsampling residual & Laplacian magnitude inside eroded face
        # skin vs eroded adjacent neck skin (excluding ear/hairline edges) sharing the same lens/CMOS.
        avg2 = cv2.resize(
            cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA),
            (512, 512),
            interpolation=cv2.INTER_NEAREST,
        )
        npr_res = np.abs(gray - avg2)
        lap_full = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
        inner_skin = cv2.erode(su8, np.ones((15, 15), np.uint8)) > 0
        neck_skin = cv2.erode((cls == 14).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        if int(inner_skin.sum()) >= 200 and int(neck_skin.sum()) >= 150:
            npr_in = float(np.median(npr_res[inner_skin]))
            npr_out = float(np.median(npr_res[neck_skin]))
            npr_io_ratio = float(npr_in / max(npr_out, 0.25))
            lap_in = float(np.median(lap_full[inner_skin]))
            lap_out = float(np.median(lap_full[neck_skin]))
            lap_io_ratio = float(lap_in / max(lap_out, 0.25))
        else:
            npr_io_ratio, lap_io_ratio = 1.0, 1.0

        return {
            "iris_neg_b": iris_neg_b,
            "eyeglass_ratio": eyeglass_ratio,
            "skin_lab": np.array([skin_L, skin_a, skin_b], dtype=np.float32),
            "lid_drop": lid_drop,
            "lid_db": lid_db,
            "lid_da": lid_da,
            "boundary_dlab": b_dlab,
            "fft_ratio": high_freq_fft_ratio(crop512[96:416, 96:416]),
            "contour33": contour33,
            "jaw_ratio": jaw_w / cheek_w,
            "face_hw": face_h / cheek_w,
            "iod_px": iod,
            "persp_ratio": persp_ratio,
            "eye_open": eo,
            "mouth_open": mo,
            "smile_ratio": smile_ratio,
            "shadow_asym": shadow_asym,
            "glare_ratio": glare_ratio,
            "focus_var": focus_var,
            "hat_ratio": hat_ratio,
            "lower_face_vis": lower_face_vis,
            "nose_z_relief": nose_z_relief,
            "npr_io_ratio": npr_io_ratio,
            "lap_io_ratio": lap_io_ratio,
            "crease_p95": crease_p95,
            "age": float(getattr(face, "age", 30.0)),
            "gender": int(getattr(face, "gender", 1)),
        }

    def check_iso_fiqa(self, fp_list: list[dict]) -> dict:
        """
        ISO/IEC 29794-5 / OFIQ Face Image Quality & Compliance Gate:
        Evaluates illumination mean & left/right shadow uniformity, specular glare, focus sharpness,
        neutral expression (eyes open, mouth closed), and headwear/mask/glasses occlusion.
        """
        if not fp_list:
            return {"status": "FAIL", "score": 0.0, "flags": ["NO_FACE_FOR_FIQA"]}

        skin_L = float(np.mean([fp["skin_lab"][0] for fp in fp_list]))
        shadow_asym = float(np.mean([fp.get("shadow_asym", 0.0) for fp in fp_list]))
        glare_pct = float(np.mean([fp.get("glare_ratio", 0.0) for fp in fp_list]) * 100.0)
        focus_var = float(np.mean([fp.get("focus_var", 100.0) for fp in fp_list]))
        eye_open = float(np.mean([fp.get("eye_open", 0.25) for fp in fp_list]))
        mouth_open = float(np.mean([fp.get("mouth_open", 0.04) for fp in fp_list]))
        smile_ratio = float(np.mean([fp.get("smile_ratio", 0.72) for fp in fp_list]))
        hat_pct = float(np.mean([fp.get("hat_ratio", 0.0) for fp in fp_list]) * 100.0)
        glass_pct = float(np.mean([fp.get("eyeglass_ratio", 0.0) for fp in fp_list]) * 100.0)
        lower_vis = float(np.mean([fp.get("lower_face_vis", 0.12) for fp in fp_list]))

        score = 100.0
        flags = []
        if skin_L < 26.0:
            flags.append(f"UNDEREXPOSED_LIGHTING (L*={skin_L:.1f})")
            score -= 25.0
        elif skin_L > 86.0:
            flags.append(f"OVEREXPOSED_LIGHTING (L*={skin_L:.1f})")
            score -= 22.0
        if shadow_asym > 16.0:
            flags.append(f"HARSH_SHADOW_ASYMMETRY (ΔL*={shadow_asym:.1f})")
            score -= 18.0
        if glare_pct > 5.5:
            flags.append(f"SPECULAR_GLARE ({glare_pct:.1f}%)")
            score -= 18.0
        if focus_var < 22.0:
            flags.append(f"BLURRY_FACE_CAPTURE (focus={focus_var:.1f})")
            score -= 25.0
        if eye_open < 0.13:
            flags.append(f"EYES_CLOSED (EAR={eye_open:.2f})")
            score -= 22.0
        if mouth_open > 0.38:
            flags.append(f"MOUTH_OPEN (MAR={mouth_open:.2f})")
            score -= 15.0
        elif smile_ratio > 0.96:
            flags.append(f"NON_NEUTRAL_EXPRESSION (smile={smile_ratio:.2f})")
            score -= 10.0
        if hat_pct > 12.0:
            flags.append(f"HEADWEAR_OCCLUSION ({hat_pct:.1f}%)")
            score -= 15.0
        if lower_vis < 0.042:
            flags.append(f"LOWER_FACE_MASK_OCCLUSION (vis={lower_vis*100:.1f}%)")
            score -= 35.0
        if glass_pct > 3.5:
            flags.append(f"EYEGLASS_OCCLUSION ({glass_pct:.1f}%)")
            score -= 12.0

        score = float(np.clip(score, 0.0, 100.0))
        status = "FAIL" if score < 55.0 else ("REVIEW" if (score < 80.0 or len(flags) >= 2) else "PASS")
        return {
            "status": status,
            "score": round(score, 1),
            "illumination_L": round(skin_L, 1),
            "shadow_asym": round(shadow_asym, 1),
            "glare_pct": round(glare_pct, 2),
            "focus_var": round(focus_var, 1),
            "eye_open": round(eye_open, 3),
            "mouth_open": round(mouth_open, 3),
            "hat_pct": round(hat_pct, 1),
            "glass_pct": round(glass_pct, 2),
            "lower_face_vis_pct": round(lower_vis * 100.0, 1),
            "flags": flags,
        }

    # --- Layer 1: Injection Attack Detection (IAD) ---
    def check_layer1_iad(self, client_signals: dict | None, timestamps_ms: list[float], frames: list[np.ndarray]) -> dict:
        flags = []
        score = 100.0
        if client_signals:
            dev_label = str(client_signals.get("device_label", "")).lower()
            if any(k in dev_label for k in VIRTUAL_CAM_KEYWORDS):
                flags.append(f"VIRTUAL_CAMERA_DETECTED ({dev_label})")
                score -= 60.0
            if client_signals.get("get_user_media_hooked", False):
                flags.append("GETUSERMEDIA_MONKEY_PATCHED")
                score -= 50.0
            if client_signals.get("webdriver_detected", False):
                flags.append("AUTOMATION_WEBDRIVER_DETECTED")
                score -= 40.0
            fps = float(client_signals.get("fps", 30.0) or 30.0)
            if fps < 10.0 or fps > 125.0:
                flags.append(f"ABNORMAL_FPS ({fps:.1f})")
                score -= 15.0

            # Environment / OS / WebGL cross-check vs camera label
            ua = str(client_signals.get("user_agent", "")).lower()
            gl_renderer = str(client_signals.get("webgl_renderer", "")).lower()
            if ("windows" in ua and "facetime" in dev_label) or (
                ("mac os" in ua or "macintosh" in ua) and ("directshow" in dev_label or "integrated webcam" in dev_label)
            ):
                flags.append(f"OS_CAMERA_MISMATCH ({dev_label})")
                score -= 35.0
            if any(k in gl_renderer for k in ("swiftshader", "llvmpipe", "virtualbox", "vmware")) and dev_label:
                flags.append(f"VM_WEBGL_RENDERER ({gl_renderer[:40]})")
                score -= 25.0

            # Active Constraint Probing check (applyConstraints resolution switch verification)
            probe = client_signals.get("constraint_probe")
            if isinstance(probe, dict) and probe.get("tested"):
                if not probe.get("applied_ok", True):
                    flags.append("CONSTRAINT_PROBE_REJECTED")
                    score -= 15.0
                elif not probe.get("pixel_dim_changed", True):
                    flags.append("CONSTRAINT_PROBE_NOOP_VIRTUAL_CAM")
                    score -= 35.0

            # requestVideoFrameCallback real cadence vs getSettings().frameRate check
            rvfc = client_signals.get("rvfc_metrics")
            if isinstance(rvfc, dict) and rvfc.get("frames", 0) >= 6:
                real_fps = float(rvfc.get("measured_fps", 0.0) or 0.0)
                if real_fps > 0 and fps > 0 and abs(real_fps - fps) / max(fps, 1.0) > 0.30:
                    flags.append(f"RVFC_FPS_MISMATCH (real={real_fps:.1f} vs settings={fps:.1f})")
                    score -= 20.0
                dt_std = float(rvfc.get("dt_std_ms", 1.0))
                if dt_std < 0.08:
                    flags.append(f"SYNTHETIC_LOCKED_CADENCE (std={dt_std:.3f}ms)")
                    score -= 20.0

            # Closed-loop Color Flash round-trip latency anomaly (>165ms indicates GPU+vcam buffering)
            flash_rtt = client_signals.get("flash_rtt_ms")
            if flash_rtt is not None:
                rtt_val = float(flash_rtt)
                if rtt_val > 165.0:
                    flags.append(f"HIGH_CLOSED_LOOP_LATENCY ({rtt_val:.0f}ms > 165ms)")
                    score -= 30.0

            # Persona-style Hardware Camera Sensor Metadata Integrity check:
            # Real physical sensors expose exposure/ISO/white-balance capabilities; virtual loops lack them.
            cam_meta = client_signals.get("camera_metadata")
            if isinstance(cam_meta, dict) and cam_meta.get("probed"):
                if not any(bool(cam_meta.get(k, False)) for k in ("has_exposure", "has_iso", "has_white_balance")):
                    flags.append("MISSING_CAMERA_SENSOR_METADATA")
                    score -= 20.0

        # Frame timing jitter & duplicate-frame replay check:
        # - exact_dup (MAD < 0.05): impossible on real CMOS sensors due to thermal noise
        # - near_dup (MAD < 0.35): catches frozen replay streams
        dup_ratio = 0.0
        exact_dup_ratio = 0.0
        jitter_cv = 0.0
        if len(frames) >= 4:
            dups = 0
            exact_dups = 0
            for i in range(1, len(frames)):
                if frames[i].shape != frames[i - 1].shape:
                    continue
                mad = float(np.mean(np.abs(frames[i].astype(np.float32) - frames[i - 1].astype(np.float32))))
                if mad < 0.05:
                    exact_dups += 1
                if mad < 0.35:
                    dups += 1
            dup_ratio = dups / float(len(frames) - 1)
            exact_dup_ratio = exact_dups / float(len(frames) - 1)
            if exact_dup_ratio > 0.15:
                flags.append(f"EXACT_ZERO_DIFF_FRAMES (exact={exact_dup_ratio*100:.0f}%)")
                score -= 35.0
            if dup_ratio > 0.35:
                flags.append(f"REPLAY_FROZEN_FRAMES (dup={dup_ratio*100:.0f}%)")
                score -= 40.0
        if len(timestamps_ms) >= 4:
            dts = np.diff(np.array(timestamps_ms, dtype=np.float64))
            dts = dts[dts > 0]
            if len(dts) >= 3:
                jitter_cv = float(np.std(dts) / max(np.mean(dts), 1e-3))
                if jitter_cv > 0.85:
                    flags.append(f"FRAME_TIMING_ANOMALY (cv={jitter_cv:.2f})")
                    score -= 15.0

        return {
            "score": round(max(0.0, score), 1),
            "passed": score >= 70.0 and not any(
                k in f for f in flags for k in ("VIRTUAL_CAMERA", "MONKEY_PATCHED", "OS_CAMERA_MISMATCH", "CONSTRAINT_PROBE_NOOP")
            ),
            "dup_frame_ratio": round(dup_ratio, 3),
            "exact_dup_ratio": round(exact_dup_ratio, 3),
            "timing_cv": round(jitter_cv, 3),
            "flags": flags,
        }

    def analyze_sensor_and_compression(self, frames: list[np.ndarray]) -> dict:
        """
        Optical & Sensor Forensics:
        1) Luminance-dependent shot noise (dark vs bright residual variance ratio):
           Real CMOS sensors have intensity-dependent Poisson shot noise; uniform additive
           Gaussian noise injection flattens the ratio across intensity zones.
        2) 8x8 DCT block-boundary discontinuity ratio (double-compression / capture-card artifact).
        """
        if not frames:
            return {"shot_noise_dark": 0.0, "shot_noise_bright": 0.0, "shot_noise_ratio": 1.0, "dct_blockiness": 1.0, "flags": []}

        dark_vars, bright_vars, block_ratios = [], [], []
        for bgr in frames[:6]:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            # High-frequency noise residual via 3x3 Laplacian in low-edge smooth patches
            lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            grad = np.hypot(gx, gy)
            smooth = grad < np.percentile(grad, 45)
            dark_m = smooth & (gray >= 15.0) & (gray < 85.0)
            bright_m = smooth & (gray >= 135.0) & (gray <= 235.0)
            if int(dark_m.sum()) >= 200 and int(bright_m.sum()) >= 200:
                dark_vars.append(float(np.var(lap[dark_m])))
                bright_vars.append(float(np.var(lap[bright_m])))

            # 8x8 DCT block-boundary gradient vs interior gradient
            h, w = gray.shape
            if h >= 32 and w >= 32:
                dx = np.abs(np.diff(gray, axis=1))
                dy = np.abs(np.diff(gray, axis=0))
                bx = dx[:, 7::8]
                ix = np.delete(dx, np.arange(7, dx.shape[1], 8), axis=1)
                by = dy[7::8, :]
                iy = np.delete(dy, np.arange(7, dy.shape[0], 8), axis=0)
                rx = float(np.mean(bx) / max(float(np.mean(ix)), 1e-4))
                ry = float(np.mean(by) / max(float(np.mean(iy)), 1e-4))
                block_ratios.append(0.5 * (rx + ry))

        d_var = float(np.mean(dark_vars)) if dark_vars else 0.0
        b_var = float(np.mean(bright_vars)) if bright_vars else 0.0
        ratio = float(b_var / max(d_var, 1e-3)) if (dark_vars and bright_vars) else 1.0
        blk = float(np.mean(block_ratios)) if block_ratios else 1.0

        flags = []
        if blk > 1.28:
            flags.append(f"DOUBLE_COMPRESSION_DCT (blockiness={blk:.2f})")
        if dark_vars and bright_vars and (0.94 <= ratio <= 1.06) and d_var > 25.0:
            flags.append(f"UNIFORM_SYNTHETIC_NOISE (ratio={ratio:.2f}, var={d_var:.1f})")

        return {
            "shot_noise_dark_var": round(d_var, 2),
            "shot_noise_bright_var": round(b_var, 2),
            "shot_noise_ratio": round(ratio, 3),
            "dct_blockiness": round(blk, 3),
            "flags": flags,
        }

    # --- Layer 2a: Color Flash Reflection (NDSS 2018 Face Flashing) ---
    def check_layer2_color_flash(
        self,
        neutral_bgr: np.ndarray,
        flash_frames: list[np.ndarray],
        color_sequence: list[dict],
    ) -> dict:
        """
        Verify Von Kries diagonal reflection I_c = E_c * R_c across 4 facial ROIs
        (forehead, left cheek, right cheek, nose tip) vs expected random flash colors.
        """
        if not flash_frames or len(flash_frames) != len(color_sequence):
            return {"status": "SKIPPED", "score": None, "flags": ["NO_COLOR_FLASH_DATA"]}

        def roi_means_rgb(bgr: np.ndarray):
            fs = self.app.get(bgr)
            if not fs:
                return None
            f = max(fs, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
            lmk = f.landmark_2d_106
            h, w = bgr.shape[:2]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

            def patch(pt, rad=10):
                x, y = int(round(pt[0])), int(round(pt[1]))
                sub = rgb[max(0, y - rad) : min(h, y + rad), max(0, x - rad) : min(w, x + rad)]
                return sub.reshape(-1, 3).mean(axis=0) if sub.size > 0 else np.zeros(3, np.float32)

            # Forehead (above brow mid), nose tip (86), left cheek, right cheek
            brow_mid = 0.5 * (lmk[49] + lmk[100])
            eye_h = max(float(np.linalg.norm(lmk[86] - brow_mid)), 20.0)
            forehead = brow_mid - np.array([0.0, 0.35 * eye_h], dtype=np.float32)
            nose = lmk[86]
            l_cheek = 0.5 * (lmk[2] + lmk[83])
            r_cheek = 0.5 * (lmk[18] + lmk[77])
            return np.stack([patch(forehead), patch(nose), patch(l_cheek), patch(r_cheek)], axis=0)  # (4, 3)

        base_rois = roi_means_rgb(neutral_bgr)
        if base_rois is None:
            return {"status": "FAIL", "score": 0.0, "flags": ["NO_FACE_IN_NEUTRAL_FRAME"]}

        corrs, lambert_spreads, obs_mags = [], [], []
        for fr, spec in zip(flash_frames, color_sequence):
            cur_rois = roi_means_rgb(fr)
            if cur_rois is None:
                continue
            delta = cur_rois - base_rois  # (4, 3) reflected RGB shift
            # Expected chromatic vector (zero-meaned across R,G,B to measure color hue shift regardless of ambient gain)
            exp_rgb = np.array(spec["rgb"], dtype=np.float32)
            exp_z = exp_rgb - exp_rgb.mean()
            mean_d = delta.mean(axis=0)
            obs_z = mean_d - mean_d.mean()
            obs_mag = float(np.linalg.norm(obs_z))
            obs_mags.append(obs_mag)
            denom = float(np.linalg.norm(exp_z) * obs_mag)
            # Require physical reflection signal (>= 1.5 RGB levels); sensor noise alone cannot correlate as flash!
            corr = float(np.dot(exp_z, obs_z) / denom) if (denom > 1e-4 and obs_mag >= 1.5) else 0.0
            corrs.append(corr)
            # 3D Lambertian reflectance spread: nose tip vs cheeks & forehead have different surface normals
            norms = np.linalg.norm(delta, axis=1)
            lambert_spreads.append(float(np.std(norms) / max(np.mean(norms), 1.0)))

        mean_corr = float(np.mean(corrs)) if corrs else 0.0
        mean_lambert = float(np.mean(lambert_spreads)) if lambert_spreads else 0.0
        mean_mag = float(np.mean(obs_mags)) if obs_mags else 0.0
        score = float(np.clip((mean_corr - 0.15) / 0.70, 0.0, 1.0) * 70.0 + np.clip(mean_lambert / 0.35, 0.0, 1.0) * 30.0)
        flags = []
        if mean_mag < 1.5:
            flags.append(f"NO_FLASH_REFLECTION (mag={mean_mag:.2f})")
            status = "FAIL"
        else:
            if mean_corr < 0.45:
                flags.append(f"COLOR_FLASH_MISMATCH (r={mean_corr:.2f})")
            if mean_lambert < 0.14:
                flags.append(f"FLAT_2D_REFLECTANCE (spread={mean_lambert:.3f})")
                status = "FAIL"
            elif mean_lambert < 0.22:
                flags.append(f"FLAT_2D_REFLECTANCE (spread={mean_lambert:.3f})")
                status = "REVIEW" if mean_corr >= 0.70 else "FAIL"
            else:
                status = "PASS" if mean_corr >= 0.45 else "FAIL"
        return {
            "status": status,
            "score": round(score, 1),
            "color_correlation": round(mean_corr, 3),
            "lambertian_3d_spread": round(mean_lambert, 3),
            "flags": flags,
        }

    # --- Layer 2b: 3D Perspective Zoom Verification (Pinhole Foreshortening + 1k3d68 Depth) ---
    def check_layer2_3d_zoom(self, frames: list[np.ndarray]) -> dict:
        """
        Distinguish a real 3D face moving closer/further from a wide-angle lens (projective
        foreshortening: protruding nose grows faster than recessed ears/cheeks, backed by 1k3d68
        3D landmark Z-relief) from a flat 2D photo/screen zoom (pure affine scaling).
        """
        iods, persps, z_reliefs = [], [], []
        for fr in frames:
            fs = self.app.get(fr)
            if not fs:
                continue
            f = max(fs, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
            lmk = f.landmark_2d_106
            iod = max(float(np.linalg.norm(lmk[88] - lmk[38])), 1.0)
            cheek_w = max(float(np.linalg.norm(lmk[1] - lmk[17])), 1.0)
            nose_w = float(np.linalg.norm(lmk[83] - lmk[77]))
            iods.append(iod)
            persps.append(nose_w / cheek_w)
            lmk3d = getattr(f, "landmark_3d_68", None)
            if lmk3d is not None and len(lmk3d) >= 34:
                z_nose = float(lmk3d[30, 2])
                z_cheeks = 0.5 * (float(lmk3d[1, 2]) + float(lmk3d[15, 2]))
                z_reliefs.append(abs(z_nose - z_cheeks) / iod)
        if len(iods) < 3:
            return {
                "status": "SKIPPED",
                "score": None,
                "scale_change_pct": 0.0,
                "persp_delta": 0.0,
                "nose_z_relief": 0.0,
                "flags": ["INSUFFICIENT_ZOOM_FRAMES"],
            }
        min_i, max_i = int(np.argmin(iods)), int(np.argmax(iods))
        scale_change = (iods[max_i] / max(iods[min_i], 1.0)) - 1.0
        persp_delta = persps[max_i] - persps[min_i]
        corr = float(np.corrcoef(iods, persps)[0, 1]) if np.std(iods) > 1.5 and np.std(persps) > 1e-5 else 0.0
        mean_z = float(np.mean(z_reliefs)) if z_reliefs else 0.0
        flags = []
        if scale_change < 0.08:
            flags.append(f"NO_ZOOM_MOTION ({scale_change*100:.1f}%)")
        elif persp_delta < 0.008:
            flags.append(f"FLAT_2D_AFFINE_ZOOM (persp_delta={persp_delta:+.4f})")
        passed = (scale_change >= 0.08) and (persp_delta >= 0.008)
        score = float(
            np.clip(scale_change / 0.16, 0.0, 1.0) * 40.0
            + np.clip(persp_delta / 0.022, 0.0, 1.0) * 60.0
        )
        return {
            "status": "PASS" if passed else "FAIL",
            "score": round(score, 1),
            "scale_change_pct": round(scale_change * 100.0, 1),
            "persp_delta": round(persp_delta, 4),
            "perspective_corr": round(corr, 3),
            "nose_z_relief": round(mean_z, 3),
            "flags": flags,
        }

    # --- Layer 2d: Server-Verified Randomized Pose Challenge & Behavioral Cadence ---
    def check_challenge_and_behavior(
        self,
        challenge_order: list[str],
        pose_scores: dict[str, dict],
        pose_timestamps_ms: dict[str, float],
    ) -> dict:
        """
        Verify that randomized active head-turn challenges were physically achieved in the
        exact chronological order issued by the session (blocks fixed-order replay videos).
        """
        if not challenge_order:
            return {"status": "SKIPPED", "score": None, "matched": 0, "total": 0, "flags": []}

        req_checks = {
            "left": lambda p: p.get("yaw_deg", 0.0) >= 9.0,
            "right": lambda p: p.get("yaw_deg", 0.0) <= -9.0,
            "up": lambda p: p.get("pitch_deg", 0.0) <= -3.0,
            "down": lambda p: p.get("pitch_deg", 0.0) >= 3.0,
            "center": lambda p: abs(p.get("yaw_deg", 0.0)) <= 16.0 and abs(p.get("pitch_deg", 0.0)) <= 16.0,
        }

        flags = []
        matched = 0
        ordered_ts = []
        for pname in challenge_order:
            ps = pose_scores.get(pname)
            if not ps or not ps.get("detected"):
                flags.append(f"CHALLENGE_POSE_MISSING ({pname})")
                continue
            fn = req_checks.get(pname)
            if fn is None or fn(ps):
                matched += 1
            else:
                flags.append(
                    f"CHALLENGE_POSE_NOT_MET ({pname}: yaw={ps.get('yaw_deg', 0.0):+.1f}°, pitch={ps.get('pitch_deg', 0.0):+.1f}°)"
                )
            if pname in pose_timestamps_ms:
                ordered_ts.append(float(pose_timestamps_ms[pname]))

        # Chronological monotonicity + human-vs-robotic transition cadence check
        order_ok = True
        if len(ordered_ts) >= 2:
            dts = np.diff(np.array(ordered_ts, dtype=np.float64))
            if np.any(dts <= 0.0):
                order_ok = False
                flags.append("CHALLENGE_ORDER_VIOLATION (non-monotonic timestamps)")
            elif float(np.max(dts)) < 120.0:
                flags.append(f"ROBOTIC_CHALLENGE_CADENCE (max_dt={float(np.max(dts)):.0f}ms)")

        total = len(challenge_order)
        ratio = matched / max(total, 1)
        score = float(np.clip(ratio * 100.0 - (0.0 if order_ok else 40.0), 0.0, 100.0))
        status = "PASS" if (order_ok and matched == total and not flags) else ("REVIEW" if (order_ok and ratio >= 0.75) else "FAIL")
        return {
            "status": status,
            "score": round(score, 1),
            "matched": matched,
            "total": total,
            "order_verified": order_ok,
            "flags": flags,
        }

    # --- Layer 2e: Physiological POS-rPPG Pulse Detector with SNR Quality Gate ---
    def check_rppg_pos(self, frames: list[np.ndarray], timestamps_ms: list[float]) -> dict:
        """
        Unsupervised Plane-Orthogonal-to-Skin (POS, Wang et al. IEEE TBME 2017) cardiac pulse
        extraction across facial skin ROIs with a strict frequency-domain SNR quality gatekeeper.
        Gracefully reports LOW_SNR under motion/darkness so bona fide humans are never false-rejected.
        """
        if len(frames) < 20 or len(timestamps_ms) < 20:
            return {"status": "SKIPPED", "bpm": None, "snr_db": None, "flags": []}

        n = min(len(frames), len(timestamps_ms))
        ts = np.array(timestamps_ms[:n], dtype=np.float64) / 1000.0
        dur = float(ts[-1] - ts[0])
        if dur < 1.4:
            return {"status": "SKIPPED", "bpm": None, "snr_db": None, "flags": []}
        fs = (n - 1) / dur
        if fs < 8.0:
            return {"status": "LOW_SNR", "bpm": None, "snr_db": 0.0, "flags": []}

        rgb_trace = []
        last_box = None
        for fr in frames[:n]:
            # Detect face every 5 frames to keep rPPG overhead < 10 ms total
            if last_box is None or (len(rgb_trace) % 5 == 0):
                faces = self.app.get(fr)
                if faces:
                    f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
                    last_box = f.bbox
            if last_box is None:
                continue
            h, w = fr.shape[:2]
            x1, y1, x2, y2 = [int(v) for v in last_box]
            # Central cheek + forehead skin band (avoids background & eyes/mouth)
            bw, bh = max(x2 - x1, 4), max(y2 - y1, 4)
            rx1, rx2 = max(0, x1 + int(bw * 0.22)), min(w, x2 - int(bw * 0.22))
            ry1, ry2 = max(0, y1 + int(bh * 0.28)), min(h, y1 + int(bh * 0.68))
            roi = fr[ry1:ry2, rx1:rx2]
            if roi.size == 0:
                continue
            # BGR -> RGB mean
            m = roi.reshape(-1, 3).mean(axis=0)
            rgb_trace.append([float(m[2]), float(m[1]), float(m[0])])

        if len(rgb_trace) < 20:
            return {"status": "LOW_SNR", "bpm": None, "snr_db": 0.0, "flags": []}

        C = np.array(rgb_trace, dtype=np.float64)
        mean_c = np.maximum(np.mean(C, axis=0, keepdims=True), 1.0)
        Cn = C / mean_c
        # POS projection onto plane orthogonal to skin tone
        s1 = Cn[:, 1] - Cn[:, 2]
        s2 = Cn[:, 1] + Cn[:, 2] - 2.0 * Cn[:, 0]
        alpha = float(np.std(s1) / max(float(np.std(s2)), 1e-6))
        pulse = s1 + alpha * s2
        pulse = pulse - np.mean(pulse)
        pulse = pulse * np.hanning(len(pulse))

        # Zero-pad FFT for accurate BPM peak localization and scale main-lobe width to Hann resolution
        n_fft = max(512, 1 << int(np.ceil(np.log2(len(pulse) * 4))))
        spec = np.abs(np.fft.rfft(pulse, n=n_fft)) ** 2
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
        band = (freqs >= 0.75) & (freqs <= 3.2)  # 45 - 192 BPM
        if int(band.sum()) < 3:
            return {"status": "LOW_SNR", "bpm": None, "snr_db": 0.0, "flags": []}

        band_spec = spec[band]
        band_freqs = freqs[band]
        pk_idx = int(np.argmax(band_spec))
        pk_freq = float(band_freqs[pk_idx])
        # Hann window main lobe half-width is ~2*fs/N Hz; integrate peak lobe vs remaining physiological band
        lobe_hw = max(0.22, 1.8 * fs / float(len(pulse)))
        sig_mask = np.abs(freqs - pk_freq) <= lobe_hw
        noise_mask = (freqs >= 0.5) & (freqs <= 4.0) & (~sig_mask)
        sig_p = float(np.sum(spec[sig_mask]))
        noise_p = float(np.sum(spec[noise_mask]))
        if sig_p <= 1e-10:
            return {"status": "LOW_SNR", "bpm": None, "snr_db": 0.0, "flags": []}
        snr_db = float(10.0 * np.log10(sig_p / max(noise_p, 1e-12)))
        bpm = round(pk_freq * 60.0, 1)

        if snr_db < 1.5:
            return {"status": "LOW_SNR", "bpm": bpm, "snr_db": round(snr_db, 2), "flags": []}
        return {
            "status": "PASS",
            "bpm": bpm,
            "snr_db": round(snr_db, 2),
            "flags": [],
        }

    # --- Full Video / Offline 3-Layer Audit (Works directly on 1080p MP4s!) ---
    def audit_video(
        self,
        swap_video: Path,
        ref_image: Path,
        driving_video: Path | None = None,
        stride: int = 12,
    ) -> dict:
        ref_bgr = cv2.imread(str(ref_image))
        ref_face = max(self.app.get(ref_bgr), key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        ref_arc = (ref_face.embedding / np.linalg.norm(ref_face.embedding)).astype(np.float32)
        ref_ada = self.extract_adaface_emb(ref_bgr, ref_face.kps)
        ref_fp = self.extract_fiswg_and_photo(ref_bgr, ref_face)

        cap_s = cv2.VideoCapture(str(swap_video))
        cap_d = cv2.VideoCapture(str(driving_video)) if driving_video and driving_video.exists() else None

        arc_sims, ada_sims, side_sims = [], [], []
        pad_lives = []
        iris_bs, lid_dbs, lid_das, lid_drops = [], [], [], []
        skin_abs, b_dlabs, drv_bdlabs, ffts, drv_ffts = [], [], [], [], []
        cnt_errs, jaw_ratios, creases, drv_creases = [], [], [], []
        eo_errs, mo_errs, consec_jits = [], [], []
        iods, persps, ages, genders = [], [], [], []
        sampled_frames = []

        idx = 0
        prev_lab = None
        while True:
            ok_s, fr_s = cap_s.read()
            if not ok_s:
                break
            ok_d, fr_d = cap_d.read() if cap_d is not None else (False, None)
            is_main = idx % stride == 0
            is_next = (idx % stride == 1) and (prev_lab is not None)
            if is_main or is_next:
                fs_s = self.app.get(fr_s)
                if fs_s:
                    f_s = max(fs_s, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                    fp_s = self.extract_fiswg_and_photo(fr_s, f_s)
                    if is_next:
                        consec_jits.append(float(np.linalg.norm(fp_s["skin_lab"] - prev_lab)))
                        prev_lab = None
                    else:
                        prev_lab = fp_s["skin_lab"]
                        sampled_frames.append(fr_s)

                        # Layer 2c: MiniFASNetV2 Passive Anti-Spoofing
                        pad = self.run_minifasnet_pad(fr_s, f_s.bbox)
                        pad_lives.append(pad["live_prob"])

                        # Layer 3: Dual-Backbone 1:1 Face Matching (ArcFace + AdaFace!)
                        arc = (f_s.embedding / np.linalg.norm(f_s.embedding)).astype(np.float32)
                        ada = self.extract_adaface_emb(fr_s, f_s.kps)
                        s_arc = float(np.dot(ref_arc, arc))
                        s_ada = float(np.dot(ref_ada, ada))
                        arc_sims.append(s_arc)
                        ada_sims.append(s_ada)
                        yaw = abs(estimate_yaw(f_s.kps))
                        pitch = abs(estimate_pitch(f_s.kps))
                        if yaw >= 0.25:
                            side_sims.append(0.5 * (s_arc + s_ada))

                        iris_bs.append(fp_s["iris_neg_b"])
                        lid_dbs.append(fp_s["lid_db"])
                        lid_das.append(fp_s["lid_da"])
                        lid_drops.append(fp_s["lid_drop"])
                        skin_abs.append(fp_s["skin_lab"][1:])
                        b_dlabs.append(fp_s["boundary_dlab"])
                        ffts.append(fp_s["fft_ratio"])
                        creases.append(fp_s["crease_p95"])
                        iods.append(fp_s["iod_px"])
                        persps.append(fp_s["persp_ratio"])
                        ages.append(fp_s["age"])
                        genders.append(fp_s["gender"])

                        if yaw < 0.22 and pitch < 0.14:
                            cnt_errs.append(float(np.mean(np.linalg.norm(fp_s["contour33"] - ref_fp["contour33"], axis=1))))
                            jaw_ratios.append(fp_s["jaw_ratio"])

                        if ok_d and fr_d is not None:
                            fs_d = self.app.get(fr_d)
                            if fs_d:
                                f_d = max(fs_d, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                                fp_d = self.extract_fiswg_and_photo(fr_d, f_d)
                                drv_bdlabs.append(fp_d["boundary_dlab"])
                                drv_ffts.append(fp_d["fft_ratio"])
                                drv_creases.append(fp_d["crease_p95"])
                                eo_errs.append(abs(fp_s["eye_open"] - fp_d["eye_open"]))
                                mo_errs.append(abs(fp_s["mouth_open"] - fp_d["mouth_open"]))
            idx += 1

        cap_s.release()
        if cap_d is not None:
            cap_d.release()

        # Layer 1 offline stream integrity
        l1 = self.check_layer1_iad(None, [], sampled_frames)

        # Layer 2b: 3D Perspective cue (correlation between face scale IOD & nose/cheek ratio)
        persp_corr = float(np.corrcoef(iods, persps)[0, 1]) if len(iods) >= 5 and np.std(iods) > 2.0 else 0.0

        # Aggregate metrics
        m_arc = float(np.mean(arc_sims))
        m_ada = float(np.mean(ada_sims))
        m_pad = float(np.mean(pad_lives))
        m_cnt = float(np.mean(cnt_errs)) if cnt_errs else 0.16
        m_iris = float(np.mean(iris_bs))
        m_lid_db = float(np.mean(lid_dbs))
        m_lid_da = float(np.mean(lid_das))
        m_lid_drop = float(np.mean(lid_drops))
        m_skin_ab = np.mean(np.stack(skin_abs), axis=0)
        ref_skin_ab = ref_fp["skin_lab"][1:]
        skin_gap = float(np.linalg.norm(m_skin_ab - ref_skin_ab))
        fft_rel = float(np.mean(ffts) / max(np.mean(drv_ffts), 1e-5)) if drv_ffts else 1.0
        ex_dlab = max(0.0, float(np.mean(b_dlabs) - np.mean(drv_bdlabs))) if drv_bdlabs else 0.0
        ex_crease = max(0.0, float(np.mean(creases) - np.mean(drv_creases))) if drv_creases else 0.0
        expr_mae = 0.5 * float(np.mean(eo_errs)) + 0.5 * float(np.mean(mo_errs)) if eo_errs else 0.02
        consec_jit = float(np.mean(consec_jits)) if consec_jits else 0.5
        m_age = float(np.mean(ages)) if ages else 30.0
        ref_age = float(ref_fp["age"])
        age_gap = abs(m_age - ref_age)
        ref_gender = int(ref_fp["gender"])
        gender_match_pct = float(np.mean([1.0 if g == ref_gender else 0.0 for g in genders]) * 100.0) if genders else 100.0

        # === 3-Layer 100-Point Verification Score ===
        # Layer 3 (Dual-Backbone 1:1 Identity — 30 pts: 15 ArcFace + 15 AdaFace!)
        p_id = float(
            np.clip((m_arc - 0.50) / 0.36, 0.0, 1.0) * 15.0
            + np.clip((m_ada - 0.40) / 0.38, 0.0, 1.0) * 15.0
        )
        # Layer 2c PAD (MiniFASNetV2 Live Prob — 15 pts)
        p_pad = float(np.clip(m_pad, 0.0, 1.0) * 15.0)
        # FISWG Jaw & Silhouette (15 pts)
        p_jaw = float(np.clip(1.0 - (m_cnt - 0.04) / 0.15, 0.0, 1.0) * 15.0)
        # FISWG Ocular + Two-Sided Eyelid Halo (15 pts)
        iris_err = abs(m_iris - ref_fp["iris_neg_b"])
        p_ocu = float(
            np.clip(1.0 - iris_err / 10.0, 0.0, 1.0) * 7.0
            + np.clip(1.0 - max(0.0, m_lid_db - 1.5) / 6.0, 0.0, 1.0) * 4.5
            + np.clip(1.0 - max(0.0, m_lid_da - 1.5) / 6.0, 0.0, 1.0) * 1.5
            + np.clip(1.0 - max(0.0, m_lid_drop - (ref_fp["lid_drop"] + 2.5)) / 10.0, 0.0, 1.0) * 2.0
        )
        # FISWG Skin Complexion + FFT + Neck Boundary (15 pts)
        p_skin = float(
            np.clip(1.0 - max(0.0, skin_gap - 1.8) / 10.0, 0.0, 1.0) * 7.0
            + np.clip((fft_rel - 0.78) / 0.24, 0.0, 1.0) * 4.5
            + np.clip(1.0 - ex_dlab / 5.0, 0.0, 1.0) * 3.5
        )
        # Expression + Cleanliness + Stability + Demographic Age/Gender Consistency (10 pts)
        p_demo = float(
            np.clip(1.0 - max(0.0, age_gap - 2.0) / 14.0, 0.0, 1.0) * 2.5
            + (gender_match_pct / 100.0) * 1.0
        )
        p_dyn = float(
            np.clip(1.0 - expr_mae / 0.07, 0.0, 1.0) * 3.0
            + np.clip(1.0 - ex_crease / 16.0, 0.0, 1.0) * 2.0
            + np.clip(1.0 - max(0.0, consec_jit - 0.4) / 2.0, 0.0, 1.0) * 1.5
            + p_demo
        )
        total = p_id + p_pad + p_jaw + p_ocu + p_skin + p_dyn

        flags = list(l1["flags"])
        if ref_fp.get("eyeglass_ratio", 0.0) > 0.008:
            flags.append(f"REF_GLASSES_DETECTED ({ref_fp['eyeglass_ratio']*100:.1f}% — remove glasses before training!)")
        if m_pad < 0.70:
            flags.append(f"PAD_SPOOF_FLAG (live={m_pad*100:.0f}%)")
        if m_ada < 0.50:
            flags.append(f"ADAFACE_ID_LOW ({m_ada:.3f})")
        if m_cnt > 0.11:
            flags.append(f"JAW_SHAPE_GAP ({m_cnt:.3f})")
        ref_lid_tol = max(float(ref_fp["lid_db"]) + 1.2, 4.8)
        if m_lid_db > ref_lid_tol or m_lid_da > 3.2:
            flags.append(f"EYELID_HALO (db={m_lid_db:.1f} vs ref {ref_fp['lid_db']:.1f},da={m_lid_da:.1f})")
        if skin_gap > 4.5:
            flags.append(f"SKIN_TONE_GAP ({skin_gap:.1f}: b*={m_skin_ab[1]:+.1f} vs {ref_skin_ab[1]:+.1f})")
        if iris_err > 2.5:
            flags.append(f"IRIS_COLOR_MISS ({m_iris:+.1f} vs {ref_fp['iris_neg_b']:+.1f})")
        if age_gap > 7.0:
            flags.append(f"AGE_MISMATCH ({m_age:.1f}y vs ref {ref_age:.1f}y)")
        if gender_match_pct < 90.0:
            flags.append(f"GENDER_MISMATCH ({gender_match_pct:.0f}%)")

        decision = "PASS" if (total >= 78.0 and m_pad >= 0.70 and m_arc >= 0.75 and m_ada >= 0.55) else (
            "REVIEW" if total >= 65.0 else "FAIL"
        )
        return {
            "video": swap_video.name,
            "decision": decision,
            "total_100": round(total, 1),
            "layers": {
                "L1_iad": l1,
                "L2_pad_15": round(p_pad, 1),
                "L2_jaw_15": round(p_jaw, 1),
                "L2_ocular_15": round(p_ocu, 1),
                "L2_skin_fft_15": round(p_skin, 1),
                "L2_dyn_clean_10": round(p_dyn, 1),
                "L3_dual_id_30": round(p_id, 1),
            },
            "raw": {
                "arcface_id": round(m_arc, 3),
                "adaface_id": round(m_ada, 3),
                "minifas_live_pct": round(m_pad * 100.0, 1),
                "contour33_err": round(m_cnt, 3),
                "iris_neg_b": round(m_iris, 1),
                "ref_iris_neg_b": round(ref_fp["iris_neg_b"], 1),
                "lid_db": round(m_lid_db, 1),
                "lid_da": round(m_lid_da, 1),
                "skin_a": round(float(m_skin_ab[0]), 1),
                "skin_b": round(float(m_skin_ab[1]), 1),
                "ref_skin_a": round(float(ref_skin_ab[0]), 1),
                "ref_skin_b": round(float(ref_skin_ab[1]), 1),
                "skin_gap": round(skin_gap, 1),
                "fft_rel": round(fft_rel, 3),
                "excess_dlab": round(ex_dlab, 2),
                "expr_mae": round(expr_mae, 4),
                "consec_jitter": round(consec_jit, 2),
                "persp_3d_corr": round(persp_corr, 3),
                "pred_age": round(m_age, 1),
                "ref_age": round(ref_age, 1),
                "age_gap": round(age_gap, 1),
                "gender_match_pct": round(gender_match_pct, 1),
            },
            "flags": flags,
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone 3-Layer Anti-Deepfake & Forensics CLI")
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--ref", default=str(ROOT_DIR / "samples" / "sample_a.jpg"))
    ap.add_argument(
        "--driving",
        default="",
        help="Optional driving video path for optical/temporal baseline comparison",
    )
    ap.add_argument("--stride", type=int, default=16)
    args = ap.parse_args()

    v = ThreeLayerBiometricVerifier()
    out = []
    for vid in args.videos:
        r = v.audit_video(Path(vid), Path(args.ref), Path(args.driving), stride=args.stride)
        out.append(r)
        L = r["layers"]
        raw = r["raw"]
        print(
            f"[{r['decision']:6s}] {r['video']:28s} | TOTAL={r['total_100']:5.1f}/100 "
            f"[L3_ID={L['L3_dual_id_30']:4.1f}/30 (AF={raw['arcface_id']:.3f},Ada={raw['adaface_id']:.3f}) | "
            f"PAD={raw['minifas_live_pct']:4.1f}% | Age={raw['pred_age']:.1f}y(ref {raw['ref_age']:.1f}y) G={raw['gender_match_pct']:.0f}% | "
            f"Ocu={L['L2_ocular_15']:4.1f}/15(ir={raw['iris_neg_b']:+.1f},lid={raw['lid_db']:.1f}) | "
            f"Skin={L['L2_skin_fft_15']:4.1f}/15(b*={raw['skin_b']:+.1f} vs {raw['ref_skin_b']:+.1f})]"
        )
        print(f"         FLAGS: {', '.join(r['flags']) if r['flags'] else 'ALL_CLEAR'}")

    (ROOT_DIR / "eval" / "verify_suite_audit.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
