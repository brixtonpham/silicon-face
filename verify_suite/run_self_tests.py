#!/usr/bin/env python3
"""
Automated 13-Case E2E Self-Test Suite for the Standalone 3-Layer Biometric Verification System
(`verify_suite/server.py` + `verify_suite/verifier.py`).

Auto-generates positive & adversarial payloads for ALL 3 defense layers + Demographic Age/Gender:
  - Layer 1 IAD: HMAC tamper, one-time token replay, virtual cam, getUserMedia hook, frozen frames
  - Layer 2a Color Flash (NDSS 2018): static replay fail, flat 2D uniform fail, 3D Lambertian pass
  - Layer 2b 3D Perspective Zoom: flat 2D affine zoom-in rejection
  - Layer 2c Passive PAD (MiniFASNetV2): real camera vs synthetic screen-moiré attack
  - Layer 3 1:1 & 1:N + Demographics: impostor/age rejection, full 3-layer genuine PASS, 1:N dedupe

Run:
  python3 verify_suite/run_self_tests.py
"""

from __future__ import annotations

import base64
import json
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from server import make_handler
from verifier import ROOT_DIR, DedupeStore, SessionManager, ThreeLayerBiometricVerifier


def encode_jpg_data_url(bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def read_video_frames(path: Path, indices: list[int]) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    out = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, fr = cap.read()
        assert ok, f"Could not read frame {idx} from {path}"
        out.append(fr)
    cap.release()
    return out


def synthesize_color_flash_frames(
    base_frames: list[np.ndarray],
    color_sequence: list[dict],
    verifier: ThreeLayerBiometricVerifier,
    mode: str = "3d_lambertian",
) -> list[np.ndarray]:
    """
    Auto-generate test flash frames:
      - mode='3d_lambertian': realistic 3D surface-normal reflectance (nose tip reflects 2.1x,
        cheeks 1.1x, forehead 0.65x, zero outside face — models physical NDSS 2018 Lambertian light!)
      - mode='flat_2d': uniform flat-plane RGB tint across the entire face (simulates 2D screen/photo!)
      - mode='wrong_color': uncorrelated static frames (simulates replay/injection without flash!)
    """
    out = []
    for i, spec in enumerate(color_sequence):
        fr = base_frames[i % len(base_frames)].copy().astype(np.float32)
        if mode == "wrong_color":
            out.append(fr.astype(np.uint8))
            continue
        r, g, b = [float(c) for c in spec["rgb"]]
        tint_bgr = np.array([b, g, r], dtype=np.float32) / 255.0
        h, w = fr.shape[:2]
        if mode == "flat_2d":
            fr = np.clip(fr + tint_bgr[None, None, :] * 24.0, 0, 255)
        elif mode == "3d_lambertian":
            fs = verifier.app.get(fr.astype(np.uint8))
            assert fs
            f = max(fs, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
            lmk = f.landmark_2d_106
            nose = lmk[86]
            l_ck = 0.5 * (lmk[2] + lmk[83])
            r_ck = 0.5 * (lmk[18] + lmk[77])
            brow = 0.5 * (lmk[49] + lmk[100])
            fh = brow - np.array([0.0, 0.35 * max(np.linalg.norm(nose - brow), 20.0)], dtype=np.float32)
            yy, xx = np.mgrid[:h, :w].astype(np.float32)
            iod = max(float(np.linalg.norm(lmk[88] - lmk[38])), 30.0)
            # Physically protruding nose reflects strongest (normal points directly at screen);
            # cheeks & forehead have angled normals -> distinct 3D Lambertian spread!
            gain = (
                2.2 * np.exp(-((xx - nose[0]) ** 2 + (yy - nose[1]) ** 2) / (2 * (0.45 * iod) ** 2))
                + 1.0 * np.exp(-((xx - l_ck[0]) ** 2 + (yy - l_ck[1]) ** 2) / (2 * (0.55 * iod) ** 2))
                + 1.0 * np.exp(-((xx - r_ck[0]) ** 2 + (yy - r_ck[1]) ** 2) / (2 * (0.55 * iod) ** 2))
                + 0.55 * np.exp(-((xx - fh[0]) ** 2 + (yy - fh[1]) ** 2) / (2 * (0.60 * iod) ** 2))
            )
            fr = np.clip(fr + gain[:, :, None] * tint_bgr[None, None, :] * 18.0, 0, 255)
        out.append(fr.astype(np.uint8))
    return out


def synthesize_flat_2d_affine_zoom(frame: np.ndarray, scales=(1.0, 1.08, 1.16, 1.24)) -> list[np.ndarray]:
    """Uniform 2D affine scale-up around image center (simulates moving a flat photo/screen closer!)."""
    h, w = frame.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    out = []
    for s in scales:
        M = cv2.getRotationMatrix2D((cx, cy), 0.0, s)
        out.append(cv2.warpAffine(frame, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
    return out


def synthesize_screen_moire_spoof(frame: np.ndarray) -> np.ndarray:
    """Simulate a printed/OLED screen replay attack (subpixel RGB stripe moiré + contrast wash + bevel)."""
    h, w = frame.shape[:2]
    f = frame.astype(np.float32)
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    moire = 18.0 * np.sin(2.0 * np.pi * xx / 3.0) + 12.0 * np.sin(2.0 * np.pi * yy / 4.0)
    f = f * 0.82 + 28.0 + moire[:, :, None]
    # Add dark bezel border like filming a phone/monitor screen
    out = np.clip(f, 0, 255).astype(np.uint8)
    out = cv2.resize(out, (int(w * 0.72), int(h * 0.72)))
    canvas = np.full((h, w, 3), 18, dtype=np.uint8)
    y0, x0 = (h - out.shape[0]) // 2, (w - out.shape[1]) // 2
    canvas[y0 : y0 + out.shape[0], x0 : x0 + out.shape[1]] = out
    return canvas


def http_post(url: str, payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload or {}).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def synthesize_natural_burst(frame: np.ndarray, count: int, seed: int = 7) -> list[np.ndarray]:
    """Generate a realistic short webcam burst with subtle micro-sway and sensor shot noise."""
    rng = np.random.default_rng(seed)
    h, w = frame.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    out = []
    for i in range(count):
        angle = float(rng.uniform(-0.35, 0.35))
        dx = float(rng.uniform(-2.0, 2.0))
        dy = float(rng.uniform(-1.5, 1.5))
        M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
        M[0, 2] += dx
        M[1, 2] += dy
        warped = cv2.warpAffine(frame, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        noise = rng.normal(0.0, 1.8, size=warped.shape).astype(np.float32)
        noisy = np.clip(warped.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        out.append(noisy)
    return out


def main() -> None:
    ref_path = ROOT_DIR / "samples" / "sample_a.jpg"
    demo_swap_path = ROOT_DIR / "samples" / "sample_a_demo_swap.jpg"
    demo_swap_3q_path = ROOT_DIR / "samples" / "sample_a_demo_swap_3q.jpg"
    impostor_path = ROOT_DIR / "samples" / "sample_impostor.jpg"

    print("[self-test] Initializing real 3-Layer Biometric Verifier + ephemeral HTTP server...")
    verifier = ThreeLayerBiometricVerifier()
    with tempfile.TemporaryDirectory() as tmpdir:
        verifier.dedupe = DedupeStore(Path(tmpdir) / "test_dedupe.sqlite")
        sessions = SessionManager(ttl_sec=60)
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(verifier, sessions, ref_path))
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        base = f"http://127.0.0.1:{port}"

        demo_swap_img = cv2.imread(str(demo_swap_path))
        assert demo_swap_img is not None, f"Missing synthetic demo swap fixture: {demo_swap_path}"
        demo_swap_3q_img = cv2.imread(str(demo_swap_3q_path))
        assert demo_swap_3q_img is not None, f"Missing synthetic 3/4 demo swap fixture: {demo_swap_3q_path}"
        impostor_img = cv2.imread(str(impostor_path))
        assert impostor_img is not None, f"Missing synthetic impostor fixture: {impostor_path}"
        v5_neutral = synthesize_natural_burst(demo_swap_img, 4, seed=11)
        v5_flash_src = synthesize_natural_burst(demo_swap_img, 5, seed=23)
        v5_alt_angle = synthesize_natural_burst(demo_swap_3q_img, 3, seed=41)
        raw_impostor = synthesize_natural_burst(impostor_img, 4, seed=37)
        clean_signals = {
            "device_label": "FaceTime HD Camera",
            "fps": 30,
            "width": 1280,
            "height": 720,
            "get_user_media_hooked": False,
            "webdriver_detected": False,
        }
        good_ts = [1000.0 + i * 165.0 for i in range(9)]

        results = []

        def record(tid: str, desc: str, ok: bool, detail: str):
            results.append({"id": tid, "desc": desc, "pass": ok, "detail": detail})
            print(f"  [{'PASS' if ok else 'FAIL'}] {tid} | {desc:44s} -> {detail}")

        # --- T01: Tampered HMAC Token ---
        code, resp = http_post(f"{base}/api/verify/submit", {"token": "fake:nonce:12345:badsignature"})
        record("T01", "L1 Tampered HMAC token rejected (403)", code == 403 and resp.get("reason") == "INVALID_SIGNATURE", f"http={code} reason={resp.get('reason')}")

        # --- T02: One-Time Token Replay Blocked ---
        _, s2 = http_post(f"{base}/api/verify/session")
        fl_ok = synthesize_color_flash_frames(v5_flash_src, s2["color_sequence"], verifier, "3d_lambertian")
        p_valid = {
            "token": s2["token"],
            "client_signals": clean_signals,
            "neutral_frames": [encode_jpg_data_url(f) for f in v5_neutral],
            "flash_frames": [encode_jpg_data_url(f) for f in fl_ok],
            "timestamps_ms": good_ts,
        }
        c_first, r_first = http_post(f"{base}/api/verify/submit", p_valid)
        c_replay, r_replay = http_post(f"{base}/api/verify/submit", p_valid)
        record("T02", "L1 One-time session token replay blocked", c_first == 200 and c_replay == 403 and r_replay.get("reason") == "TOKEN_REPLAY_DETECTED", f"1st={c_first} 2nd={c_replay} ({r_replay.get('reason')})")

        # --- T03: Virtual Camera Injection Detected ---
        _, s3 = http_post(f"{base}/api/verify/session")
        fl3 = synthesize_color_flash_frames(v5_flash_src, s3["color_sequence"], verifier, "3d_lambertian")
        _, r3 = http_post(f"{base}/api/verify/submit", {
            "token": s3["token"],
            "client_signals": {**clean_signals, "device_label": "OBS Virtual Camera"},
            "neutral_frames": [encode_jpg_data_url(f) for f in v5_neutral],
            "flash_frames": [encode_jpg_data_url(f) for f in fl3],
            "timestamps_ms": good_ts,
        })
        l1_3 = r3["layer1_iad"]
        record("T03", "L1 Virtual Camera (OBS) caught & blocked", (not l1_3["passed"]) and r3["decision"] != "PASS", f"decision={r3['decision']} flags={l1_3['flags']}")

        # --- T04: getUserMedia Monkey-Patch Hook Detected ---
        _, s4 = http_post(f"{base}/api/verify/session")
        fl4 = synthesize_color_flash_frames(v5_flash_src, s4["color_sequence"], verifier, "3d_lambertian")
        _, r4 = http_post(f"{base}/api/verify/submit", {
            "token": s4["token"],
            "client_signals": {**clean_signals, "get_user_media_hooked": True},
            "neutral_frames": [encode_jpg_data_url(f) for f in v5_neutral],
            "flash_frames": [encode_jpg_data_url(f) for f in fl4],
            "timestamps_ms": good_ts,
        })
        l1_4 = r4["layer1_iad"]
        record("T04", "L1 getUserMedia hook caught & blocked", (not l1_4["passed"]) and r4["decision"] != "PASS", f"decision={r4['decision']} flags={l1_4['flags']}")

        # --- T05: Frozen-Frame Replay Attack Detected ---
        _, s5 = http_post(f"{base}/api/verify/session")
        frozen = [encode_jpg_data_url(v5_neutral[0])] * 4
        _, r5 = http_post(f"{base}/api/verify/submit", {
            "token": s5["token"],
            "client_signals": clean_signals,
            "neutral_frames": frozen,
            "flash_frames": [encode_jpg_data_url(v5_neutral[0])] * 5,
            "timestamps_ms": good_ts,
        })
        record("T05", "L1 Frozen-frame replay flagged", any("REPLAY_FROZEN" in f for f in r5["layer1_iad"]["flags"]), f"dup={r5['layer1_iad']['dup_frame_ratio']} flags={r5['layer1_iad']['flags']}")

        # --- T06: Layer 2a Un-flashed / Wrong-Color Replay Rejected ---
        _, s6 = http_post(f"{base}/api/verify/session")
        fl6 = synthesize_color_flash_frames(v5_flash_src, s6["color_sequence"], verifier, "wrong_color")
        _, r6 = http_post(f"{base}/api/verify/submit", {
            "token": s6["token"],
            "client_signals": clean_signals,
            "neutral_frames": [encode_jpg_data_url(f) for f in v5_neutral],
            "flash_frames": [encode_jpg_data_url(f) for f in fl6],
            "timestamps_ms": good_ts,
        })
        record("T06", "L2a Un-flashed replay fails Color Flash", r6["layer2_color_flash"]["status"] == "FAIL" and r6["decision"] != "PASS", f"flash={r6['layer2_color_flash']}")

        # --- T07: Layer 2a Flat 2D Uniform Screen Reflection Rejected ---
        _, s7 = http_post(f"{base}/api/verify/session")
        fl7 = synthesize_color_flash_frames(v5_flash_src, s7["color_sequence"], verifier, "flat_2d")
        _, r7 = http_post(f"{base}/api/verify/submit", {
            "token": s7["token"],
            "client_signals": clean_signals,
            "neutral_frames": [encode_jpg_data_url(f) for f in v5_neutral],
            "flash_frames": [encode_jpg_data_url(f) for f in fl7],
            "timestamps_ms": good_ts,
        })
        record("T07", "L2a Flat 2D uniform reflection flagged", any("FLAT_2D" in f for f in r7["layer2_color_flash"]["flags"]), f"spread={r7['layer2_color_flash']['lambertian_3d_spread']} flags={r7['layer2_color_flash']['flags']}")

        # --- T08: Layer 2a True 3D Lambertian Reflection Passes ---
        fl_res = r_first["layer2_color_flash"]
        record("T08", "L2a 3D Lambertian Color Flash PASSES", fl_res["status"] == "PASS" and fl_res["color_correlation"] >= 0.80, f"corr={fl_res['color_correlation']} spread={fl_res['lambertian_3d_spread']} score={fl_res['score']}")

        # --- T09: Layer 2b Flat 2D Affine Zoom Rejected ---
        affine_zoom_frames = synthesize_flat_2d_affine_zoom(v5_neutral[0])
        z_res = verifier.check_layer2_3d_zoom(affine_zoom_frames)
        record("T09", "L2b Flat 2D affine zoom-in rejected", z_res["status"] == "FAIL" and any("FLAT_2D" in f for f in z_res["flags"]), f"scale={z_res['scale_change_pct']}% persp_delta={z_res['persp_delta']} flags={z_res['flags']}")

        # --- T10: Layer 2c MiniFASNetV2 PAD Real vs Synthetic Screen Moiré ---
        f_real = max(verifier.app.get(raw_impostor[0]), key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        pad_real = verifier.run_minifasnet_pad(raw_impostor[0], f_real.bbox)["live_prob"]
        spoof_img = synthesize_screen_moire_spoof(raw_impostor[0])
        f_sp = verifier.app.get(spoof_img)
        pad_spoof = verifier.run_minifasnet_pad(spoof_img, f_sp[0].bbox)["live_prob"] if f_sp else 0.0
        record("T10", "L2c MiniFASNet separates live vs screen", pad_real >= 0.85 and pad_spoof < pad_real, f"real_live={pad_real*100:.1f}% screen_spoof_live={pad_spoof*100:.1f}%")

        # --- T11: Layer 3 Impostor + Demographic Age Gap Rejected ---
        _, s11 = http_post(f"{base}/api/verify/session")
        fl11 = synthesize_color_flash_frames(raw_impostor + [raw_impostor[0]], s11["color_sequence"], verifier, "3d_lambertian")
        _, r11 = http_post(f"{base}/api/verify/submit", {
            "token": s11["token"],
            "client_signals": clean_signals,
            "neutral_frames": [encode_jpg_data_url(f) for f in raw_impostor],
            "flash_frames": [encode_jpg_data_url(f) for f in fl11],
            "timestamps_ms": good_ts,
        })
        fm11 = r11["layer3_face_match"]
        dm11 = r11["layer3_demographics"]
        record(
            "T11",
            "L3 Impostor & Age Gap caught (FAIL)",
            r11["decision"] == "FAIL" and fm11["arcface_1v1"] < 0.20 and fm11["adaface_1v1"] < 0.25 and dm11["age_gap"] >= 8.0,
            f"decision={r11['decision']} AF={fm11['arcface_1v1']:.3f} Ada={fm11['adaface_1v1']:.3f} age={dm11['pred_age']}y vs ref {dm11['ref_age']}y",
        )

        # --- T12: Full 3-Layer Genuine E2E Verification on Synthetic Swap + Demographics ---
        fm12 = r_first["layer3_face_match"]
        dm12 = r_first["layer3_demographics"]
        record(
            "T12",
            "Full 3-Layer E2E PASS on Synthetic Sample A",
            r_first["decision"] == "PASS" and dm12["gender_match"] and dm12["age_gap"] <= 9.0,
            f"decision={r_first['decision']} conf={r_first['confidence_100']} AF={fm12['arcface_1v1']:.3f} Ada={fm12['adaface_1v1']:.3f} age={dm12['pred_age']}y(ref {dm12['ref_age']}y)",
        )

        # --- T13: Layer 3 1:N SQLite Vector Deduplication (Cross-Angle Hit + Zero Impostor Collision) ---
        _, s13a = http_post(f"{base}/api/verify/session")
        fl13a = synthesize_color_flash_frames(v5_flash_src, s13a["color_sequence"], verifier, "3d_lambertian")
        http_post(f"{base}/api/verify/submit", {
            "token": s13a["token"],
            "enroll_label": "user_target1_enrolled",
            "client_signals": clean_signals,
            "neutral_frames": [encode_jpg_data_url(f) for f in v5_neutral],
            "flash_frames": [encode_jpg_data_url(f) for f in fl13a],
            "timestamps_ms": good_ts,
        })
        _, s13b = http_post(f"{base}/api/verify/session")
        fl13b = synthesize_color_flash_frames(v5_alt_angle + v5_alt_angle[:2], s13b["color_sequence"], verifier, "3d_lambertian")
        _, r13b = http_post(f"{base}/api/verify/submit", {
            "token": s13b["token"],
            "client_signals": clean_signals,
            "neutral_frames": [encode_jpg_data_url(f) for f in v5_alt_angle],
            "flash_frames": [encode_jpg_data_url(f) for f in fl13b],
            "timestamps_ms": good_ts[:8],
        })
        hits_same = r13b["layer3_face_match"]["dedupe_1vN_matches"]
        # Check impostor does NOT collide in 1:N store
        _, s13c = http_post(f"{base}/api/verify/session")
        fl13c = synthesize_color_flash_frames(raw_impostor + [raw_impostor[0]], s13c["color_sequence"], verifier, "3d_lambertian")
        _, r13c = http_post(f"{base}/api/verify/submit", {
            "token": s13c["token"],
            "client_signals": clean_signals,
            "neutral_frames": [encode_jpg_data_url(f) for f in raw_impostor],
            "flash_frames": [encode_jpg_data_url(f) for f in fl13c],
            "timestamps_ms": good_ts,
        })
        hits_imp = r13c["layer3_face_match"]["dedupe_1vN_matches"]
        ok_1n = (len(hits_same) >= 1 and hits_same[0]["label"] == "user_target1_enrolled" and len(hits_imp) == 0)
        record("T13", "L3 1:N Dedupe matches cross-angle, 0 FP", ok_1n, f"same_hits={hits_same[:1]} impostor_hits={len(hits_imp)}")

        # --- T14: Pre-Training BiSeNet Eyeglass Occlusion Gate (clean vs glasses portrait) ---
        im_clean = cv2.imread(str(ref_path))
        f_clean = max(verifier.app.get(im_clean), key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
        gr_clean = verifier.extract_fiswg_and_photo(im_clean, f_clean)["eyeglass_ratio"]
        glass_ref = ROOT_DIR / "samples" / "sample_glasses.jpg"
        im_glass = cv2.imread(str(glass_ref))
        f_glass = max(verifier.app.get(im_glass), key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
        gr_glass = verifier.extract_fiswg_and_photo(im_glass, f_glass)["eyeglass_ratio"]
        record(
            "T14",
            "Pre-Train BiSeNet Eyeglass Gate (clean vs glass)",
            gr_clean <= 0.008 and gr_glass > 0.05,
            f"clean={gr_clean*100:.2f}% glasses={gr_glass*100:.2f}%",
        )

        # --- T15: Active Constraint Probe no-op + OS/Camera mismatch caught ---
        _, s15 = http_post(f"{base}/api/verify/session")
        fl15 = synthesize_color_flash_frames(v5_alt_angle + [v5_alt_angle[0], v5_alt_angle[0]], s15["color_sequence"], verifier, "3d_lambertian")
        _, r15 = http_post(f"{base}/api/verify/submit", {
            "token": s15["token"],
            "client_signals": {
                "device_label": "FaceTime HD Camera",
                "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
                "fps": 30,
                "constraint_probe": {"tested": True, "applied_ok": True, "pixel_dim_changed": False},
            },
            "neutral_frames": [encode_jpg_data_url(f) for f in v5_alt_angle],
            "flash_frames": [encode_jpg_data_url(f) for f in fl15],
            "timestamps_ms": good_ts[:8],
        })
        f15 = r15["layer1_iad"]["flags"]
        ok15 = (not r15["layer1_iad"]["passed"]) and any("OS_CAMERA_MISMATCH" in x for x in f15) and any("CONSTRAINT_PROBE_NOOP" in x for x in f15)
        record("T15", "L1 Active Probe no-op + OS/Cam mismatch caught", ok15, f"flags={f15}")

        # --- T16: High Closed-Loop Flash RTT (240ms) + Exact Zero-Diff Frames caught ---
        l1_16 = verifier.check_layer1_iad(
            {"device_label": "FaceTime HD Camera", "fps": 30, "flash_rtt_ms": 240.0},
            good_ts,
            [v5_alt_angle[0], v5_alt_angle[0], v5_alt_angle[0], v5_alt_angle[0]],
        )
        ok16 = any("HIGH_CLOSED_LOOP_LATENCY" in x for x in l1_16["flags"]) and any("EXACT_ZERO_DIFF_FRAMES" in x for x in l1_16["flags"])
        record("T16", "L1 High RTT (240ms) + Zero-Diff Dup caught", ok16, f"flags={l1_16['flags']}")

        # --- T17: Offline Forensics API (/api/verify/offline) E2E ---
        c17, r17 = http_post(f"{base}/api/verify/offline", {
            "frames": [encode_jpg_data_url(f) for f in v5_alt_angle],
            "timestamps_ms": [0, 200, 410],
        })
        ok17 = (
            c17 == 200
            and r17.get("mode") == "offline_forensics"
            and "optical_sensor_forensics" in r17
            and "anti_deepfake_vit" in r17
            and r17["optical_sensor_forensics"]["dct_blockiness"] > 0
        )
        record(
            "T17",
            "Offline Forensics API (ViT + PAD + ShotNoise + DCT)",
            ok17,
            f"decision={r17.get('decision')} df={r17.get('anti_deepfake_vit',{}).get('real_pct')}% dct={r17.get('optical_sensor_forensics',{}).get('dct_blockiness')}",
        )

        # --- T18: ISO/IEC 29794-5 FIQA Gate (clean studio vs underexposed + blurry + harsh shadow) ---
        fp_good = verifier.extract_fiswg_and_photo(im_clean, f_clean)
        fiqa_good = verifier.check_iso_fiqa([fp_good])
        dark_blur = cv2.GaussianBlur((im_clean.astype(np.float32) * 0.25).astype(np.uint8), (21, 21), 5.0)
        f_db = verifier.app.get(dark_blur)
        if f_db:
            fp_bad = verifier.extract_fiswg_and_photo(dark_blur, f_db[0])
            fiqa_bad = verifier.check_iso_fiqa([fp_bad])
        else:
            fiqa_bad = {"status": "FAIL", "score": 0.0, "flags": ["NO_FACE_FOR_FIQA"]}
        ok18 = (
            fiqa_good["status"] == "PASS"
            and fiqa_bad["score"] < fiqa_good["score"] - 25.0
            and len(fiqa_bad["flags"]) >= 1
        )
        record(
            "T18",
            "ISO 29794-5 FIQA separates clean vs dark/blur",
            ok18,
            f"clean={fiqa_good['score']}({fiqa_good['status']}) bad={fiqa_bad['score']}({fiqa_bad['status']}) flags={fiqa_bad['flags']}",
        )

        # --- T19: Multi-Scale PAD + 2D FFT Screen Moire & NPR Seam Forensics ---
        pad_c = verifier.run_minifasnet_pad(raw_impostor[0], f_real.bbox)
        # Synthesize crisp diagonal periodic screen-grid moire over face patch
        moire_im = raw_impostor[0].astype(np.float32).copy()
        yy, xx = np.indices(moire_im.shape[:2], dtype=np.float32)
        grid = 28.0 * np.sin(2.0 * np.pi * (xx / 5.0 + yy / 5.0))
        moire_im = np.clip(moire_im + grid[:, :, None], 0, 255).astype(np.uint8)
        z_clean = pad_c["moire_peak_z"]
        z_moire = verifier.analyze_moire_spectrum(moire_im, f_real.bbox)
        ok19 = (z_moire > z_clean + 3.0) and (z_moire > 9.5) and (0.45 <= fp_good["npr_io_ratio"] <= 2.5)
        record(
            "T19",
            "L2c 2D FFT Moire + CVPR-24 NPR Seam Forensics",
            ok19,
            f"clean_z={z_clean:.1f} moire_z={z_moire:.1f} npr_io={fp_good['npr_io_ratio']:.2f}",
        )

        # --- T20: Server-Verified Randomized Pose Challenge & Out-of-Order Replay Block ---
        good_poses = {
            "center": {"detected": True, "yaw_deg": 0.5, "pitch_deg": -0.4},
            "right": {"detected": True, "yaw_deg": -24.0, "pitch_deg": 0.2},
            "up": {"detected": True, "yaw_deg": 1.0, "pitch_deg": -9.5},
            "left": {"detected": True, "yaw_deg": 26.0, "pitch_deg": 0.5},
            "down": {"detected": True, "yaw_deg": -1.2, "pitch_deg": 10.2},
        }
        chal_ok = verifier.check_challenge_and_behavior(
            ["center", "right", "up", "left", "down"],
            good_poses,
            {"center": 1000.0, "right": 2400.0, "up": 3700.0, "left": 5100.0, "down": 6400.0},
        )
        chal_tampered = verifier.check_challenge_and_behavior(
            ["center", "right", "up", "left", "down"],
            {**good_poses, "right": {"detected": True, "yaw_deg": 22.0, "pitch_deg": 0.0}},
            {"center": 1000.0, "right": 5100.0, "up": 3700.0, "left": 2400.0, "down": 6400.0},
        )
        ok20 = (
            chal_ok["status"] == "PASS"
            and chal_tampered["status"] == "FAIL"
            and any("CHALLENGE_ORDER_VIOLATION" in f for f in chal_tampered["flags"])
            and any("CHALLENGE_POSE_NOT_MET" in f for f in chal_tampered["flags"])
        )
        record(
            "T20",
            "L2d Randomized Challenge catches replay/wrong pose",
            ok20,
            f"ok={chal_ok['status']} tampered={chal_tampered['status']} flags={chal_tampered['flags']}",
        )

        # --- T21: Full kyc_worker v2 9-Gate Schema + Persona Sensor Metadata & Velocity ---
        import kyc_worker  # noqa: E402
        t21_dir = Path(tempfile.mkdtemp(prefix="kyc_t21_"))
        try:
            t21_ref = t21_dir / "ref.jpg"
            t21_p0 = t21_dir / "neutral_00.jpg"
            cv2.imwrite(str(t21_ref), im_clean)
            cv2.imwrite(str(t21_p0), v5_neutral[0])
            res21 = kyc_worker.evaluate_request(
                verifier,
                {
                    "mode": "quick",
                    "ref_path": str(t21_ref),
                    "neutral_paths": [str(t21_p0)],
                    "client_signals": {
                        "device_label": "Synthetic Capture",
                        "fps": 30.0,
                        "camera_metadata": {
                            "probed": True,
                            "has_exposure": False,
                            "has_iso": False,
                            "has_white_balance": False,
                        },
                    },
                },
            )
        finally:
            import shutil
            shutil.rmtree(t21_dir, ignore_errors=True)
        gate_ids = [g["id"] for g in res21.get("gates", [])]
        ok21 = (
            res21.get("ok") is True
            and len(gate_ids) == 9
            and "fiqa" in gate_ids
            and "zoom_3d" in gate_ids
            and "challenge" in gate_ids
            and res21.get("risk_tier") in ("LOW", "MEDIUM", "HIGH")
            and any("MISSING_CAMERA_SENSOR_METADATA" in f for f in res21.get("flags", []))
        )
        record(
            "T21",
            "kyc_worker v2 9-Gate Schema + Sensor Metadata IAD",
            ok21,
            f"gates={len(gate_ids)} tier={res21.get('risk_tier')} action={res21.get('recommended_action')} flags={res21.get('flags')}",
        )

        # --- T22: Physiological POS-rPPG Pulse Recovery (72 BPM) vs Static Noise LOW_SNR ---
        rppg_frames, rppg_ts = [], []
        base_f = raw_impostor[0].astype(np.float32)
        for k in range(45):
            t_sec = k / 15.0  # 15 FPS for 3.0 seconds
            # 1.2 Hz (72 BPM) green-dominant PPG absorption signal
            sig = np.sin(2.0 * np.pi * 1.2 * t_sec)
            fr = base_f.copy()
            fr[:, :, 1] = np.clip(fr[:, :, 1] + 2.6 * sig, 0, 255)  # G channel strongest
            fr[:, :, 2] = np.clip(fr[:, :, 2] + 0.8 * sig, 0, 255)  # R channel weak
            rppg_frames.append(fr.astype(np.uint8))
            rppg_ts.append(t_sec * 1000.0)
        rppg_live = verifier.check_rppg_pos(rppg_frames, rppg_ts)
        rppg_static = verifier.check_rppg_pos([raw_impostor[0]] * 45, rppg_ts)
        ok22 = (
            rppg_live["status"] == "PASS"
            and rppg_live["bpm"] is not None
            and abs(rppg_live["bpm"] - 72.0) <= 8.0
            and rppg_live["snr_db"] >= 3.0
            and rppg_static["status"] == "LOW_SNR"
        )
        record(
            "T22",
            "L2e POS-rPPG recovers 72 BPM pulse & gates static",
            ok22,
            f"live={rppg_live} static={rppg_static}",
        )

        srv.shutdown()

    passed_n = sum(1 for r in results if r["pass"])
    print(f"\n[self-test] SUMMARY: {passed_n}/{len(results)} E2E tests PASSED.")
    (ROOT_DIR / "eval" / "verify_self_test_report.json").write_text(json.dumps(results, indent=2))
    assert passed_n == len(results), f"Some self-tests failed ({passed_n}/{len(results)})!"


if __name__ == "__main__":
    main()
