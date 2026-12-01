"""Export ROI crops for manual annotation (LabelMe) -- spread over the video and dense around events.

    python scripts/export_frames.py VIDEO --n 60 [--events outputs/audit/<stem>/signals.csv]
Creates data/annotations/<stem>/{_median.png, fNNNNN.png}. Annotate with LabelMe:
polygon labels 'droplet' and 'wire'; JSON files are saved next to the PNGs.
"""
import argparse

import _common  # noqa: F401
import cv2
import numpy as np
import pandas as pd

from droplet.config import geometry_for, load_config, stem
from droplet.io import iter_frames
from droplet.stage1.extract import median_roi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--config")
    ap.add_argument("--n", type=int, default=60, help="uniformly spaced frames")
    ap.add_argument("--events", help="signals.csv from 00_audit.py; adds frames around events")
    ap.add_argument("--around", type=int, default=3)
    args = ap.parse_args()
    cfg = load_config(args.config)
    s = stem(args.video)
    geom = geometry_for(cfg, s)
    out = _common.ROOT / "data" / "annotations" / s
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "_median.png"), median_roi(args.video, geom))
    n_total = sum(1 for _ in iter_frames(args.video, geom.roi_box, step=50)) * 50
    pick = set(np.linspace(0, n_total - 1, args.n).astype(int).tolist())
    if args.events:
        ev = pd.read_csv(args.events)
        for e in ev.index[ev["auto_event"] > 0]:
            pick.update(range(e - args.around, e + args.around + 1))
    k = 0
    for i, _, roi in iter_frames(args.video, geom.roi_box):
        if i in pick:
            cv2.imwrite(str(out / f"f{i:05d}.png"), roi)
            k += 1
    print(f"wrote {k} frames to {out}")


if __name__ == "__main__":
    main()
