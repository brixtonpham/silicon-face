#!/usr/bin/env python3
"""
Build a tight biometric close-up comparison grid across 4 representative poses
(frontal, 3/4 left, 3/4 right, talking/expression) for visual inspection of:
  - Iris blueness & eye clarity
  - Outer jaw/cheek contour & brow ridge geometry
  - Forehead hairline/bangs seam & face-to-neck color continuity

Usage:
  python scripts/make_blueeye_compare_grid.py \
      --out eval/blueeye_compare_grid.jpg \
      --cols "Original:/path/to/raw_capture.mp4" \
             "1-Shot 1c:eval/blueeye_base_1c_pro.mp4" \
             "FT v1:eval/blueeye_ft_v1_fast.mp4"
"""

from __future__ import annotations

import argparse
import os
import cv2
import numpy as np


def read_frame(cap: cv2.VideoCapture, idx: int) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    return frame if ok else None


def crop_face_region(frame: np.ndarray, box: tuple[int, int, int, int], out_size: int = 384) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    side = max(x2 - x1, y2 - y1) * 1.65
    rx1 = int(round(cx - side * 0.5))
    ry1 = int(round(cy - side * 0.52))
    rx2 = rx1 + int(round(side))
    ry2 = ry1 + int(round(side))
    pad_l = max(0, -rx1)
    pad_t = max(0, -ry1)
    pad_r = max(0, rx2 - w)
    pad_b = max(0, ry2 - h)
    if any((pad_l, pad_t, pad_r, pad_b)):
        frame = cv2.copyMakeBorder(frame, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
        rx1 += pad_l
        rx2 += pad_l
        ry1 += pad_t
        ry2 += pad_t
    crop = frame[ry1:ry2, rx1:rx2]
    return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default="samples/source_user.jpg")
    ap.add_argument("--frames", default="45,145,255,365", help="Comma-separated frame indices")
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--cols", nargs="+", required=True, help="Label:path pairs")
    args = ap.parse_args()

    from insightface.app import FaceAnalysis

    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))

    col_specs: list[tuple[str, str]] = []
    for item in args.cols:
        label, path = item.split(":", 1)
        col_specs.append((label.strip(), path.strip()))

    frame_idxs = [int(x) for x in args.frames.split(",")]
    caps = [cv2.VideoCapture(path) for _, path in col_specs]

    # Detect consistent crop box per frame from column 0 (Original driving video)
    boxes: list[tuple[int, int, int, int]] = []
    for fidx in frame_idxs:
        f0 = read_frame(caps[0], fidx)
        assert f0 is not None, f"Failed to read frame {fidx} from {col_specs[0][1]}"
        faces = app.get(f0)
        if faces:
            faces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
            b = faces[0].bbox
            boxes.append((int(b[0]), int(b[1]), int(b[2]), int(b[3])))
        else:
            h, w = f0.shape[:2]
            boxes.append((w // 4, h // 6, 3 * w // 4, 5 * h // 6))

    # Optional reference column on the right
    ref_crop = None
    if args.ref and os.path.exists(args.ref):
        ref_img = cv2.imread(args.ref)
        if ref_img is not None:
            rfaces = app.get(ref_img)
            if rfaces:
                rfaces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
                rb = rfaces[0].bbox
                ref_crop = crop_face_region(ref_img, (int(rb[0]), int(rb[1]), int(rb[2]), int(rb[3])), args.size)
            else:
                ref_crop = cv2.resize(ref_img, (args.size, args.size))

    tile = args.size
    header_h = 36
    ncols = len(col_specs) + (1 if ref_crop is not None else 0)
    nrows = len(frame_idxs)
    canvas = np.full((header_h + nrows * tile, ncols * tile, 3), 24, dtype=np.uint8)

    headers = [lbl for lbl, _ in col_specs] + (["Reference"] if ref_crop is not None else [])
    for c_i, title in enumerate(headers):
        cv2.putText(
            canvas,
            title,
            (c_i * tile + 12, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (240, 240, 240),
            2,
            cv2.LINE_AA,
        )

    row_tags = ["Frontal", "3/4 Left", "3/4 Right", "Expr/Talk"]
    for r_i, (fidx, box) in enumerate(zip(frame_idxs, boxes)):
        y0 = header_h + r_i * tile
        for c_i, cap in enumerate(caps):
            fr = read_frame(cap, fidx)
            if fr is None:
                continue
            crop = crop_face_region(fr, box, tile)
            if c_i == 0:
                tag = f"{row_tags[r_i] if r_i < len(row_tags) else f'f{fidx}'} (#{fidx})"
                cv2.rectangle(crop, (0, 0), (190, 26), (0, 0, 0), -1)
                cv2.putText(crop, tag, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 230, 120), 1, cv2.LINE_AA)
            canvas[y0 : y0 + tile, c_i * tile : (c_i + 1) * tile] = crop
        if ref_crop is not None:
            canvas[y0 : y0 + tile, (ncols - 1) * tile : ncols * tile] = ref_crop

    for cap in caps:
        cap.release()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    cv2.imwrite(args.out, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
    print(f"Saved {args.out} ({canvas.shape[1]}x{canvas.shape[0]})")


if __name__ == "__main__":
    main()
