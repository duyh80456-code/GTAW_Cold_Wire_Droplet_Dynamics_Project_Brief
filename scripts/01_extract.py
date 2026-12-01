"""Stage I: video -> descriptor table <root>/descriptors/<stem>.csv (+ overlay samples).

    python scripts/01_extract.py VIDEO [--method classical|unet] [--ckpt checkpoints/unet.pt]

<root> is outputs/ for the learned segmenters and outputs/baseline_classical/ for the classical
reference, whose tables are not results (see droplet/io.py).
A table that scripts/import_rle_labels.py computed from label masks (method = "label_masks") is
kept unless --overwrite is given.
"""
import argparse
import json

import _common  # noqa: F401
import cv2
import numpy as np
import pandas as pd

from droplet.config import capture_fps, geometry_for, load_config, stem
from droplet.io import (BASELINE_METHODS, BASELINE_NOTICE, LABEL_METHOD, event_config, is_label_table,
                        load_conditions, stage_root)
from droplet.stage1.calibration import measure_wire_diameter_px, mm_per_px
from droplet.stage1.extract import extract_descriptors, median_roi
from droplet.stage1.segment_classical import ClassicalSegmenter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--config")
    ap.add_argument("--method", choices=["classical", "unet"])
    ap.add_argument("--ckpt", default="checkpoints/unet.pt")
    ap.add_argument("--overlay_every", type=int, default=100)
    ap.add_argument("--overwrite", action="store_true",
                    help=f"replace an existing table computed from label masks (method = {LABEL_METHOD})")
    args = ap.parse_args()
    cfg = load_config(args.config)
    method = args.method or cfg["segmentation"]["method"]
    fps = capture_fps(cfg)          # real time: t_s = frame / capture_fps
    cond = load_conditions(_common.ROOT / cfg["paths"]["conditions"])
    for v in args.videos:
        s = stem(v)
        root = stage_root(_common.ROOT / cfg["paths"]["outputs"], method)
        out = root / "descriptors"
        if is_label_table(out / f"{s}.csv") and not args.overwrite:
            print(f"SKIP {s}: {out / f'{s}.csv'} was computed from "
                  f"label masks (method = {LABEL_METHOD}); not replaced. Pass --overwrite to "
                  f"replace it with the {method} segmentation.")
            continue
        geom = geometry_for(cfg, s)
        med = median_roi(v, geom)
        if geom.wire_diameter_px is None:
            geom.wire_diameter_px = measure_wire_diameter_px(med, geom)["wire_diameter_px"]
        dw = cond.loc[s, "wire_diameter_mm"] if s in cond.index else np.nan
        scale = mm_per_px(dw if pd.notna(dw) else None, geom.wire_diameter_px)
        if not np.isfinite(scale):
            print(f"WARNING {s}: wire diameter (mm) unknown -> descriptors stay in PIXELS")
        if method == "classical":
            seg = ClassicalSegmenter(geom, **cfg["segmentation"]["classical"])
        else:
            from droplet.stage1.unet import UNetSegmenter
            seg = UNetSegmenter(_common.ROOT / args.ckpt, geom, med)
        ov = out / f"{s}_overlays"
        ov.mkdir(parents=True, exist_ok=True)
        if method in BASELINE_METHODS:
            (root / "NOT_RESULTS.txt").write_text(BASELINE_NOTICE)
            print(f"NOTE {s}: classical baseline -> {root} (not results)")

        def overlay(i, roi, mask):
            if i % args.overlay_every == 0:
                c = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
                cnt, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(c, cnt, -1, (0, 0, 255), 1)
                cv2.imwrite(str(ov / f"f{i:05d}.png"), c)

        df = extract_descriptors(v, geom, seg, scale, fps, event_config(cfg, method), on_frame=overlay)
        df.to_csv(out / f"{s}.csv", index=False)
        meta = {"video": s, "method": method, "baseline": method in BASELINE_METHODS,
                "mm_per_px": scale, "units": "mm" if np.isfinite(scale) else "px",
                "wire_diameter_px": geom.wire_diameter_px, "frames": len(df),
                "transfers": int(df["transfer"].sum()), "valid_frac": float(df["valid"].mean()),
                "events": df.attrs.get("events", {})}
        json.dump(meta, open(out / f"{s}.json", "w"), indent=2, default=float)
        print(json.dumps(meta, default=float))


if __name__ == "__main__":
    main()
