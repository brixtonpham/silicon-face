#!/usr/bin/env python3
"""
Standalone 3-Layer Live Camera Anti-Deepfake & Forensics Server (`verify_suite`).

Implements a local 3-layer ISO 30107-3 / CEN/TS 18099 defensive liveness & anti-deepfake research pipeline:
  1. POST /api/verify/session  -> Issues one-time HMAC-SHA256 signed session_token (60s TTL)
                                  + random 5-color Face Flashing challenge + zoom challenge
  2. POST /api/verify/submit   -> Consumes session token (blocks replay!) and runs ALL 3 LAYERS:
                                  [Layer 1] Injection Attack Detection (virtual cam, getUserMedia hook, timing, dup frames)
                                  [Layer 2a] Color Flash Reflection (NDSS 2018 Von Kries ΔRGB + 3D Lambertian spread)
                                  [Layer 2b] 3D Perspective Zoom Ratio (projective vs flat 2D affine scaling)
                                  [Layer 2c] Passive PAD (`MiniFASNetV2` ONNX) + FISWG v2.0 Forensics
                                  [Layer 3] Dual-Backbone 1:1 Match (`ArcFace` + `AdaFace` ONNX) + 1:N SQLite Dedupe

Launch:
  python3 verify_suite/server.py --port 8769
"""

from __future__ import annotations

import argparse
import base64
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from verifier import ROOT_DIR, SUITE_DIR, SessionManager, ThreeLayerBiometricVerifier

STATIC_HTML = (SUITE_DIR / "static" / "index.html").read_text(encoding="utf-8")


def decode_data_url_bgr(data_url: str) -> np.ndarray | None:
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    raw = base64.b64decode(data_url)
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def make_handler(verifier: ThreeLayerBiometricVerifier, sessions: SessionManager, ref_path: Path):
    ref_bgr = cv2.imread(str(ref_path))
    ref_face = max(verifier.app.get(ref_bgr), key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    ref_arc = (ref_face.embedding / np.linalg.norm(ref_face.embedding)).astype(np.float32)
    ref_ada = verifier.extract_adaface_emb(ref_bgr, ref_face.kps)
    ref_fp = verifier.extract_fiswg_and_photo(ref_bgr, ref_face)

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: dict):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = STATIC_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/verify/health":
                self._send_json(200, {"status": "ok", "ref_image": ref_path.name, "layers": 3})
            else:
                self._send_json(404, {"error": "Not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
            except Exception:
                return self._send_json(400, {"error": "Invalid JSON"})

            if self.path == "/api/verify/session":
                rec = sessions.create_session()
                return self._send_json(
                    200,
                    {
                        "session_id": rec["session_id"],
                        "token": rec["token"],
                        "expires_in_sec": sessions.ttl_sec,
                        "color_sequence": rec["color_sequence"],
                        "zoom_challenge": rec["zoom_challenge"],
                    },
                )

            if self.path == "/api/verify/submit":
                token = str(body.get("token", ""))
                ok, reason, rec = sessions.consume_session(token)
                if not ok or rec is None:
                    return self._send_json(403, {"decision": "FAIL", "reason": reason})

                neutral_frames = [
                    im for im in (decode_data_url_bgr(x) for x in body.get("neutral_frames", [])) if im is not None
                ]
                flash_frames = [
                    im for im in (decode_data_url_bgr(x) for x in body.get("flash_frames", [])) if im is not None
                ]
                timestamps_ms = [float(t) for t in body.get("timestamps_ms", [])]
                client_signals = body.get("client_signals", {})
                all_frames = neutral_frames + flash_frames
                if not neutral_frames:
                    return self._send_json(400, {"decision": "FAIL", "reason": "NO_NEUTRAL_FRAMES"})

                # --- Layer 1: Injection Attack Detection (IAD) ---
                l1 = verifier.check_layer1_iad(client_signals, timestamps_ms, all_frames)

                # --- Layer 2a: Color Flash Reflection (NDSS 2018) ---
                l2_flash = verifier.check_layer2_color_flash(
                    neutral_frames[0], flash_frames, rec["color_sequence"]
                )

                # --- Layer 2b + 2c + Layer 3 on neutral & zoom frames ---
                pad_scores, df_reals, arc_sims, ada_sims = [], [], [], []
                iris_bs, lid_dbs, skin_gaps, ages, genders = [], [], [], [], []
                best_arc, best_ada = None, None
                for fr in neutral_frames:
                    fs = verifier.app.get(fr)
                    if not fs:
                        continue
                    f = max(fs, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
                    pad_scores.append(verifier.run_minifasnet_pad(fr, f.bbox)["live_prob"])
                    df_reals.append(verifier.run_deepfake_detector(fr, f.bbox)["real_prob"])
                    arc = (f.embedding / np.linalg.norm(f.embedding)).astype(np.float32)
                    ada = verifier.extract_adaface_emb(fr, f.kps)
                    arc_sims.append(float(np.dot(ref_arc, arc)))
                    ada_sims.append(float(np.dot(ref_ada, ada)))
                    best_arc, best_ada = arc, ada
                    fp = verifier.extract_fiswg_and_photo(fr, f)
                    iris_bs.append(fp["iris_neg_b"])
                    lid_dbs.append(fp["lid_db"])
                    skin_gaps.append(float(np.linalg.norm(fp["skin_lab"][1:] - ref_fp["skin_lab"][1:])))
                    ages.append(fp["age"])
                    genders.append(fp["gender"])

                if not arc_sims:
                    return self._send_json(200, {"decision": "FAIL", "reason": "NO_FACE_DETECTED"})

                l2_zoom = verifier.check_layer2_3d_zoom(neutral_frames + flash_frames)
                sensor_forensics = verifier.analyze_sensor_and_compression(neutral_frames)

                m_pad = float(np.mean(pad_scores))
                m_df = float(np.mean(df_reals)) if df_reals else 1.0
                m_arc = float(np.mean(arc_sims))
                m_ada = float(np.mean(ada_sims))
                m_age = float(np.mean(ages))
                ref_age = float(ref_fp["age"])
                age_gap = abs(m_age - ref_age)
                gender_match = all(g == int(ref_fp["gender"]) for g in genders)
                dedupe_hits = verifier.dedupe.search_1n(best_arc, best_ada) if best_arc is not None else []
                if body.get("enroll_label") and best_arc is not None:
                    verifier.dedupe.enroll(str(body["enroll_label"]), best_arc, best_ada)

                flash_ok = l2_flash.get("status") == "PASS"
                passed = (
                    l1["passed"]
                    and flash_ok
                    and m_pad >= 0.70
                    and m_df >= 0.35
                    and m_arc >= 0.72
                    and m_ada >= 0.52
                    and age_gap <= 9.0
                    and gender_match
                )
                decision = "PASS" if passed else ("REVIEW" if (m_pad >= 0.60 and m_arc >= 0.65 and m_df >= 0.35) else "FAIL")
                conf = round(
                    0.25 * l1["score"]
                    + 0.25 * (l2_flash["score"] or 0.0)
                    + 0.20 * (m_pad * 100.0)
                    + 0.30 * (50.0 * m_arc + 50.0 * m_ada),
                    1,
                )
                return self._send_json(
                    200,
                    {
                        "decision": decision,
                        "confidence_100": conf,
                        "layer1_iad": l1,
                        "layer2_color_flash": l2_flash,
                        "layer2_3d_zoom": l2_zoom,
                        "layer2_passive_pad": {
                            "minifas_live_pct": round(m_pad * 100.0, 1),
                            "deepfake_vit_real_pct": round(m_df * 100.0, 1),
                            "iris_neg_b": round(float(np.mean(iris_bs)), 1),
                            "lid_db": round(float(np.mean(lid_dbs)), 1),
                            "skin_gap": round(float(np.mean(skin_gaps)), 1),
                        },
                        "optical_sensor_forensics": sensor_forensics,
                        "layer3_demographics": {
                            "pred_age": round(m_age, 1),
                            "ref_age": round(ref_age, 1),
                            "age_gap": round(age_gap, 1),
                            "gender_match": gender_match,
                        },
                        "layer3_face_match": {
                            "arcface_1v1": round(m_arc, 4),
                            "adaface_1v1": round(m_ada, 4),
                            "dedupe_1vN_matches": dedupe_hits[:5],
                        },
                    },
                )

            if self.path == "/api/verify/offline":
                frames = [
                    im for im in (decode_data_url_bgr(x) for x in body.get("frames", [])) if im is not None
                ]
                timestamps_ms = [float(t) for t in body.get("timestamps_ms", [])]
                if not frames:
                    return self._send_json(400, {"decision": "FAIL", "reason": "NO_OFFLINE_FRAMES"})

                l1 = verifier.check_layer1_iad(body.get("client_signals", {}), timestamps_ms, frames)
                sensor_forensics = verifier.analyze_sensor_and_compression(frames)
                pad_scores, df_reals, arc_sims, ada_sims = [], [], [], []
                ages, genders, lid_dbs, ffts = [], [], [], []
                for fr in frames[:8]:
                    fs = verifier.app.get(fr)
                    if not fs:
                        continue
                    f = max(fs, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
                    pad_scores.append(verifier.run_minifasnet_pad(fr, f.bbox)["live_prob"])
                    df_reals.append(verifier.run_deepfake_detector(fr, f.bbox)["real_prob"])
                    arc = (f.embedding / np.linalg.norm(f.embedding)).astype(np.float32)
                    ada = verifier.extract_adaface_emb(fr, f.kps)
                    arc_sims.append(float(np.dot(ref_arc, arc)))
                    ada_sims.append(float(np.dot(ref_ada, ada)))
                    fp = verifier.extract_fiswg_and_photo(fr, f)
                    ages.append(fp["age"])
                    genders.append(fp["gender"])
                    lid_dbs.append(fp["lid_db"])
                    ffts.append(fp["fft_ratio"])

                if not pad_scores:
                    return self._send_json(200, {"decision": "FAIL", "reason": "NO_FACE_DETECTED"})

                m_pad = float(np.mean(pad_scores))
                m_df = float(np.mean(df_reals))
                m_arc = float(np.mean(arc_sims))
                m_ada = float(np.mean(ada_sims))
                all_flags = list(l1["flags"]) + list(sensor_forensics["flags"])
                if m_df < 0.35:
                    all_flags.append(f"DEEPFAKE_DETECTED (real={m_df*100:.1f}%)")
                elif m_df < 0.58:
                    all_flags.append(f"DEEPFAKE_SUSPECTED (real={m_df*100:.1f}%)")
                if m_pad < 0.55:
                    all_flags.append(f"PAD_SPOOF_DETECTED (live={m_pad*100:.1f}%)")

                hard_fail = m_df < 0.35 or m_pad < 0.55 or not l1["passed"]
                decision = "FAIL" if hard_fail else ("REVIEW" if all_flags else "PASS")
                conf = round(0.35 * (m_df * 100.0) + 0.35 * (m_pad * 100.0) + 0.30 * l1["score"], 1)
                return self._send_json(
                    200,
                    {
                        "mode": "offline_forensics",
                        "decision": decision,
                        "confidence_100": conf,
                        "frames_analyzed": len(pad_scores),
                        "flags": all_flags,
                        "layer1_temporal": l1,
                        "anti_deepfake_vit": {
                            "real_pct": round(m_df * 100.0, 1),
                            "deepfake_pct": round((1.0 - m_df) * 100.0, 1),
                        },
                        "passive_pad": {
                            "minifas_live_pct": round(m_pad * 100.0, 1),
                            "lid_db": round(float(np.mean(lid_dbs)), 2),
                            "fft_ratio": round(float(np.mean(ffts)), 3),
                        },
                        "optical_sensor_forensics": sensor_forensics,
                        "demographics": {
                            "pred_age": round(float(np.mean(ages)), 1),
                            "ref_age": round(float(ref_fp["age"]), 1),
                        },
                        "reference_match": {
                            "ref_image": ref_path.name,
                            "arcface_1v1": round(m_arc, 4),
                            "adaface_1v1": round(m_ada, 4),
                        },
                    },
                )

            return self._send_json(404, {"error": "Unknown endpoint"})

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Standalone 3-Layer Live Camera Biometric Verification Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--ref", default=str(ROOT_DIR / "samples" / "sample_a.jpg"))
    args = ap.parse_args()

    print(f"[verify_suite] Loading 3-Layer Biometric Verifier (ArcFace + AdaFace + MiniFASNetV2 + BiSeNet)...")
    verifier = ThreeLayerBiometricVerifier()
    sessions = SessionManager(ttl_sec=60)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(verifier, sessions, Path(args.ref)))
    print(f"[verify_suite] Live 3-Layer Verification Server ready at http://{args.host}:{args.port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
