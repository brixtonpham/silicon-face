#!/usr/bin/env python3
"""
Empirical benchmark comparing Silicon-Face Studio's 1-Shot vs Multi-View PoseBank
vs Fine-Tuned Persona modes through the real `silicon-face image` binary and the
strictly defensive `verify_suite/kyc_worker.py` (9-gate KYC v2 evaluator).

Outputs JSON + Markdown summary table so UI learning cards and documentation
reflect real Apple Silicon measurements rather than estimates.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "dist" / "Silicon-Face.app" / "Contents" / "MacOS" / "silicon-face"
ORT_DYLIB = os.environ.get(
    "ORT_DYLIB_PATH",
    "libonnxruntime.dylib",
)

sys.path.insert(0, str(ROOT / "verify_suite"))


TARGETS = [
    ("frontal", ROOT / "samples" / "target_user.jpg"),
    ("yaw_25", ROOT / "samples" / "gemini_angles_user" / "04_left_25.jpg"),
    ("yaw_45", ROOT / "samples" / "gemini_angles_user" / "01_left_45.jpg"),
    ("pitch_up", ROOT / "samples" / "gemini_angles_user" / "02_up_20.jpg"),
]


def make_posebank_dir(tmp_root: Path) -> Path:
    pb_dir = tmp_root / "t1_posebank_5view"
    pb_dir.mkdir(parents=True, exist_ok=True)
    src_front = ROOT / "samples" / "source_user.jpg"
    os.symlink(src_front, pb_dir / "00_front.jpg")
    pb_src = ROOT / "samples" / "target1_posebank"
    for p in sorted(pb_src.glob("*.jpg")):
        os.symlink(p, pb_dir / p.name)
    return pb_dir


def run_swap(
    swapper: str,
    enhancer: str,
    source_path: Path,
    target_path: Path,
    output_path: Path,
    enhancer_blend: float = 0.55,
) -> tuple[float, str]:
    cmd = [
        str(BIN),
        "--swapper",
        swapper,
        "--enhancer",
        enhancer,
        "--enhancer-blend",
        str(enhancer_blend),
        "--id-weight",
        "0.78",
        "--face-shape-strength",
        "0.68",
        "--color-strength",
        "0.90",
        "--skin-tone-preserve",
        "0.90",
        "--sharpen",
        "0.45",
        "--pore-transfer",
        "0.18",
        "--mask-blur",
        "4.0",
        "image",
        "--source",
        str(source_path),
        "--target",
        str(target_path),
        "--output",
        str(output_path),
    ]
    env = os.environ.copy()
    if os.path.exists(ORT_DYLIB):
        env.setdefault("ORT_DYLIB_PATH", ORT_DYLIB)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    # Parse engine swap timing if logged (e.g., "in 42.3 ms" or "Swapped in ...")
    m = re.search(r"(\d+(?:\.\d+)?)\s*ms", combined)
    engine_ms = float(m.group(1)) if m else wall_ms
    return engine_ms, combined


def run_steady_bench(swapper: str, enhancer: str, source_path: Path, target_path: Path) -> float | None:
    cmd = [
        str(BIN),
        "--swapper",
        swapper,
        "--enhancer",
        enhancer,
        "bench",
        "--source",
        str(source_path),
        "--target",
        str(target_path),
        "--iters",
        "12",
    ]
    env = os.environ.copy()
    if os.path.exists(ORT_DYLIB):
        env.setdefault("ORT_DYLIB_PATH", ORT_DYLIB)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    text = (proc.stdout or "") + "\n" + (proc.stderr or "")
    for pat in [r"avg[:\s]+(\d+(?:\.\d+)?)\s*ms", r"Total[^\d]*(\d+(?:\.\d+)?)\s*ms", r"(\d+(?:\.\d+)?)\s*ms/frame"]:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return float(m.group(1))
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--keep-images", action="store_true")
    args = parser.parse_args()

    if not BIN.exists():
        print(f"ERROR: missing binary {BIN}", file=sys.stderr)
        return 1

    from kyc_worker import evaluate_request  # noqa: E402
    from verifier import ThreeLayerBiometricVerifier  # noqa: E402

    scratch_base = Path(os.environ.get("BENCH_OUT_DIR", ".cache/bench_one_shot"))
    scratch_base.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="one_shot_bench_", dir=str(scratch_base)))

    try:
        pb_dir = make_posebank_dir(tmp_dir)
        t1_src = ROOT / "samples" / "source_user.jpg"
        t2_src = ROOT / "samples" / "source_target2.jpg"

        t1_ref_link = tmp_dir / "ref_t1.jpg"
        t2_ref_link = tmp_dir / "ref_t2.jpg"
        os.symlink(t1_src, t1_ref_link)
        os.symlink(t2_src, t2_ref_link)

        modes = [
            {
                "id": "t1_1shot_raw",
                "label": "1-Shot Raw Base (Natural)",
                "identity": "Target 1 (1 photo)",
                "swapper": "hyperswap_1c_256_coreml.onnx",
                "enhancer": "none",
                "source": t1_src,
                "ref": t1_ref_link,
            },
            {
                "id": "t1_1shot_gfpgan",
                "label": "1-Shot Studio Photo (Base + GFPGAN)",
                "identity": "Target 1 (1 photo)",
                "swapper": "hyperswap_1c_256_coreml.onnx",
                "enhancer": "gfpgan_1.4.onnx",
                "source": t1_src,
                "ref": t1_ref_link,
            },
            {
                "id": "t1_1shot_ft_gfpgan",
                "label": "1-Shot Fine-Tuned (Blue-Eye FT + GFPGAN)",
                "identity": "Target 1 (1 photo)",
                "swapper": "hyperswap_1c_blueeye_ft_coreml.onnx",
                "enhancer": "gfpgan_1.4.onnx",
                "source": t1_src,
                "ref": t1_ref_link,
            },
            {
                "id": "t1_5view_ft_natural",
                "label": "5-View PoseBank + FT (Natural Live)",
                "identity": "Target 1 (5 views)",
                "swapper": "hyperswap_1c_blueeye_ft_coreml.onnx",
                "enhancer": "none",
                "source": pb_dir,
                "ref": t1_ref_link,
            },
            {
                "id": "t1_5view_ft_gfpgan",
                "label": "5-View PoseBank + FT (High + GFPGAN)",
                "identity": "Target 1 (5 views)",
                "swapper": "hyperswap_1c_blueeye_ft_coreml.onnx",
                "enhancer": "gfpgan_1.4.onnx",
                "source": pb_dir,
                "ref": t1_ref_link,
            },
            {
                "id": "t2_unseen_1shot_raw",
                "label": "Unseen Identity 1-Shot Raw (Natural)",
                "identity": "Target 2 (Unseen 1 photo)",
                "swapper": "hyperswap_1c_256_coreml.onnx",
                "enhancer": "none",
                "source": t2_src,
                "ref": t2_ref_link,
            },
            {
                "id": "t2_unseen_1shot_gfpgan",
                "label": "Unseen Identity 1-Shot Studio (GFPGAN)",
                "identity": "Target 2 (Unseen 1 photo)",
                "swapper": "hyperswap_1c_256_coreml.onnx",
                "enhancer": "gfpgan_1.4.onnx",
                "source": t2_src,
                "ref": t2_ref_link,
            },
        ]

        print("Loading defensive ThreeLayerBiometricVerifier (one warm instance)...", flush=True)
        verifier = ThreeLayerBiometricVerifier()

        # Measure steady-state per-frame latency once for Base Natural vs Base GFPGAN
        bench_natural_ms = run_steady_bench(
            "hyperswap_1c_256_coreml.onnx", "none", t1_src, ROOT / "samples" / "target_user.jpg"
        )
        bench_high_ms = run_steady_bench(
            "hyperswap_1c_256_coreml.onnx", "gfpgan_1.4.onnx", t1_src, ROOT / "samples" / "target_user.jpg"
        )
        print(
            f"Steady-state bench (target_user.jpg): Natural={bench_natural_ms} ms | High+GFPGAN={bench_high_ms} ms",
            flush=True,
        )

        results = []
        for mode in modes:
            mode_rows = []
            for t_name, t_path in TARGETS:
                if not t_path.exists():
                    continue
                out_jpg = tmp_dir / f"{mode['id']}__{t_name}.jpg"
                swap_ms, _ = run_swap(
                    mode["swapper"],
                    mode["enhancer"],
                    mode["source"],
                    t_path,
                    out_jpg,
                )
                kyc = evaluate_request(
                    verifier,
                    {
                        "mode": "photo",
                        "ref_path": str(mode["ref"]),
                        "neutral_paths": [str(out_jpg)],
                    },
                )
                m = kyc.get("metrics") or {}
                fiqa = kyc.get("fiqa") or {}
                row = {
                    "mode_id": mode["id"],
                    "label": mode["label"],
                    "identity": mode["identity"],
                    "target": t_name,
                    "swap_ms": round(swap_ms, 1),
                    "decision": kyc.get("decision"),
                    "risk_tier": kyc.get("risk_tier"),
                    "total_score": kyc.get("score"),
                    "arcface": m.get("arcface"),
                    "adaface": m.get("adaface"),
                    "fiqa_score": fiqa.get("score"),
                    "pad_live_pct": m.get("pad_live_pct"),
                    "df_real_pct": m.get("df_real_pct"),
                    "npr_io_ratio": m.get("npr_io_ratio"),
                    "boundary_dlab": m.get("boundary_dlab"),
                    "flags": kyc.get("flags") or [],
                }
                mode_rows.append(row)
                print(
                    f"[{mode['id']:22s} | {t_name:8s}] score={str(row['total_score']):>5s} "
                    f"arc={row['arcface']} ada={row['adaface']} "
                    f"fiqa={row['fiqa_score']} pad={row['pad_live_pct']}% vit={row['df_real_pct']}% "
                    f"npr={row['npr_io_ratio']} dec={row['decision']}",
                    flush=True,
                )
            results.extend(mode_rows)

        payload = {
            "bench_natural_ms": bench_natural_ms,
            "bench_high_ms": bench_high_ms,
            "rows": results,
        }
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(payload, indent=2))
            print(f"Saved JSON to {args.out_json}", flush=True)
        else:
            print(json.dumps(payload, indent=2))
    finally:
        if not args.keep_images:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
