#!/usr/bin/env python3
"""
Pre-training eyeglasses occlusion gate using BiSeNet (`CLS_EYE_G == 6`).

If a target reference photo contains eyeglasses (`eyeglass_ratio > 0.8%` of face area),
fine-tuning HyperSwap directly bakes ghost frame edges onto eyelids/nose-bridge and corrupts
periorbital / iris supervision. Run this gate BEFORE generating paired motion grids or training;
when exit code is 2, generate a clean glasses-removed portrait first (e.g. via Gemini) and re-verify.

Usage:
    python scripts/check_target_glasses.py samples/source_user.jpg
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "verify_suite"))
from verifier import ThreeLayerBiometricVerifier  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Check target source portrait for eyeglasses before training.")
    ap.add_argument("image", type=Path, help="Path to target source portrait")
    ap.add_argument("--threshold", type=float, default=0.008, help="Max allowed eyeglass pixel fraction (default 0.008)")
    args = ap.parse_args()

    im = cv2.imread(str(args.image))
    if im is None:
        print(json.dumps({"error": f"Cannot read image: {args.image}"}))
        return 1

    v = ThreeLayerBiometricVerifier()
    faces = v.app.get(im)
    if not faces:
        print(json.dumps({"error": f"No face detected in {args.image}"}))
        return 1

    f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    fp = v.extract_fiswg_and_photo(im, f)
    ratio = float(fp.get("eyeglass_ratio", 0.0))
    has_glasses = ratio > args.threshold
    res = {
        "image": str(args.image),
        "eyeglass_ratio": round(ratio, 4),
        "eyeglass_pct": round(ratio * 100.0, 2),
        "threshold_pct": round(args.threshold * 100.0, 2),
        "status": "GLASSES_DETECTED" if has_glasses else "CLEAN_NO_GLASSES",
        "action": (
            "Generate a glasses-removed portrait first (preserving exact identity, eye color, eyelids, nose bridge, and age), then re-run check before training."
            if has_glasses
            else "Proceed to paired motion grid generation & fine-tuning."
        ),
    }
    print(json.dumps(res, indent=2))
    return 2 if has_glasses else 0


if __name__ == "__main__":
    raise SystemExit(main())
