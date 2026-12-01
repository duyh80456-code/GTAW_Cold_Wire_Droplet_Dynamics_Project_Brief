"""Bring the Droplet Mask Studio labels (RLE masks on their own ROI) into this pipeline.

    python scripts/import_rle_labels.py VIDEO LABELS.json [--use trusted] [--val-frac 0.25]

LABELS.json is the studio export / droplet_labels_auto_v*_all.json:
    {"roi": [x, y, w, h], "labels": [{"frame", "rle", "w", "h", "auto", "review", ...}]}
RLE = row-major run lengths starting with background.

It writes two things:

1. U-Net training data in the layout droplet/stage1/annotations.py expects
       data/annotations/<stem>__train/{_median.png, fNNNNN.png, fNNNNN.json}
       data/annotations/<stem>__val/...
   The masks are moved from the studio ROI into this pipeline's ROI (configs: geometry.roi_origin,
   roi_size) and stored as LabelMe 'droplet' polygons. Train and val are two contiguous blocks of
   the SAME video separated by a purge gap, so
       python scripts/train_unet.py --train "<stem>__train" --val "<stem>__val"
   runs with one video. That validation IoU is within-video only; it says nothing about other
   process conditions.

2. The Stage I descriptor table straight from the label masks (no segmenter in between)
       outputs/descriptors/<stem>.csv  (+ <stem>.json, method = "label_masks")
   which scripts/03_train.py reads.

--use  manual   only masks drawn/accepted by hand
       trusted  manual + automatic masks that are not flagged for review   (default)
       all      every mask in the file
selects the U-Net training frames. The descriptor table always uses every frame; frames whose
mask is flagged for review get valid = 0 and NaN descriptors there unless --keep-review is given
(Stage III then treats them as missing inputs and never as targets). Transfers are nevertheless
detected on the mask area of every labelled frame, review included; <stem>.json reports how
many transfers lie in a review stretch (events.transfers_in_review).
"""
import argparse
import json
from pathlib import Path

import _common  # noqa: F401
import cv2
import numpy as np
import pandas as pd

from droplet.config import capture_fps, geometry_for, load_config, stem
from droplet.io import LABEL_METHOD, event_config, iter_frames, load_conditions
from droplet.stage1.annotations import (is_manual, is_review, mask_to_labelme, rle_decode,
                                        split_stem, split_train_val, to_pipeline_roi)
from droplet.stage1.calibration import measure_wire_diameter_px, mm_per_px
from droplet.stage1.descriptors import DESCRIPTORS, compute_descriptors
from droplet.stage1.extract import finalize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("labels")
    ap.add_argument("--config")
    ap.add_argument("--use", choices=["manual", "trusted", "all"], default="trusted")
    ap.add_argument("--val-frac", type=float, default=0.25, help="last part of the video -> val")
    ap.add_argument("--purge", type=int, default=60, help="frames dropped between train and val")
    ap.add_argument("--every", type=int, default=1, help="keep every n-th automatic frame for the U-Net")
    ap.add_argument("--keep-review", action="store_true",
                    help="descriptor table: keep frames flagged for review as valid")
    args = ap.parse_args()

    cfg = load_config(args.config)
    s = stem(args.video)
    geom = geometry_for(cfg, s)
    J = json.load(open(args.labels))
    src_origin = J["roi"][:2]
    labels = {int(l["frame"]): l for l in J["labels"]}

    # ---------------------------------------------------------------- pass over the video
    frames, masks = {}, {}
    med_stack, lost = [], 0
    for i, _, roi in iter_frames(args.video, geom.roi_box):
        if i % 5 == 0:
            med_stack.append(roi)
        frames[i] = roi
        l = labels.get(i)
        if l is None:
            continue
        w, h = int(l["w"]), int(l["h"])
        m = rle_decode(l["rle"], w, h) if not l.get("none") else np.zeros((h, w), bool)
        masks[i], cut_px = to_pipeline_roi(m, [*src_origin, w, h], geom.roi_origin, geom.roi_size)
        lost += cut_px
    n = len(frames)
    median = np.median(np.stack(med_stack), 0).astype(np.uint8)
    total = sum(int(m.sum()) for m in masks.values())
    print(f"{s}: {n} frames, {len(masks)} labelled "
          f"({sum(is_manual(labels[i]) for i in masks)} manual, "
          f"{sum(is_review(labels[i]) for i in masks)} flagged for review)")
    print(f"mask pixels outside the pipeline ROI (clipped): {lost} of {total} "
          f"({100.0 * lost / max(total, 1):.3f} %)")

    # ---------------------------------------------------------------- 1. U-Net annotations
    parts = dict(zip(("train", "val"), split_train_val(
        [labels[i] for i in sorted(masks)], n, args.val_frac, args.purge, args.use, args.every)))
    ann_root = _common.ROOT / "data" / "annotations"
    counts = {}
    for part, keep in parts.items():
        d = ann_root / split_stem(s, part)
        d.mkdir(parents=True, exist_ok=True)
        for old in list(d.glob("f*.png")) + list(d.glob("f*.json")):
            old.unlink()
        cv2.imwrite(str(d / "_median.png"), median)
        for i in keep:
            name = f"f{i:05d}.png"
            cv2.imwrite(str(d / name), frames[i])
            json.dump(mask_to_labelme(masks[i], name), open(d / f"f{i:05d}.json", "w"))
        counts[part] = (len(keep), sum(is_manual(labels[i]) for i in keep))
        print(f"annotations {d.relative_to(_common.ROOT)}: {counts[part][0]} frames "
              f"({counts[part][1]} manual)")

    # ---------------------------------------------------------------- 2. descriptor table
    if geom.wire_diameter_px is None:
        geom.wire_diameter_px = measure_wire_diameter_px(median, geom)["wire_diameter_px"]
    cond = load_conditions(_common.ROOT / cfg["paths"]["conditions"])
    dw = cond.loc[s, "wire_diameter_mm"] if s in cond.index else np.nan
    scale = mm_per_px(dw if pd.notna(dw) else None, geom.wire_diameter_px)
    fps = capture_fps(cfg)          # real time: t_s = frame / capture_fps
    rows, area_all, vol_all = [], np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n):
        m = masks.get(i, np.zeros((geom.roi_size, geom.roi_size), bool))
        d = compute_descriptors(m, frames[i], geom, scale)
        d["frame"], d["t_s"] = i, i / fps
        # events are detected on every frame that has a mask, review or not (finalize)
        if i in masks:
            area_all[i], vol_all[i] = d["area_mm2"], d["volume_mm3"]
        l = labels.get(i)
        # confidence: 1 = drawn by hand, 0.5 = automatic, 0 = automatic and flagged for review
        d["confidence"] = np.nan if l is None else (1.0 if is_manual(l) else 0.0 if is_review(l) else 0.5)
        if l is None or (is_review(l) and not is_manual(l) and not args.keep_review):
            for k in DESCRIPTORS:
                if k not in ("plume", "glare", "confidence", "transfer"):
                    d[k] = np.nan
            d["valid"] = 0
        rows.append(d)
    df = finalize(pd.DataFrame(rows), fps, event_config(cfg, LABEL_METHOD), area_all, vol_all)
    out = _common.ROOT / cfg["paths"]["outputs"] / "descriptors"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{s}.csv", index=False)
    meta = {"video": s, "method": LABEL_METHOD, "baseline": False, "labels_file": Path(args.labels).name,
            "mm_per_px": scale, "units": "mm" if np.isfinite(scale) else "px",
            "wire_diameter_px": geom.wire_diameter_px, "frames": len(df),
            "transfers": int(df["transfer"].sum()), "valid_frac": float(df["valid"].mean()),
            "events": df.attrs.get("events", {}),
            "unet_train_frames": counts["train"][0], "unet_val_frames": counts["val"][0]}
    json.dump(meta, open(out / f"{s}.json", "w"), indent=2, default=float)
    print(json.dumps(meta, default=float))
    if not np.isfinite(scale):
        print("WARNING: wire_diameter_mm is empty in data/conditions.csv -> the table is in PIXELS; "
              "Stage III must be run with --no-physics until it is filled in.")


if __name__ == "__main__":
    main()
