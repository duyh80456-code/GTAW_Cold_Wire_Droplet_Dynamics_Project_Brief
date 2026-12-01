"""aligned.npz of the "final_package_droplet_dynamics" bundle -> one descriptor table per cycle.

    python scripts/import_aligned_cycles.py /path/to/aligned.npz --config configs/package12.yaml

The bundle holds the droplet MASKS of 12 transfer cycles (5663 frames; 130 / 180 / 230 A), each
aligned to the wire tip of its cycle and stored at half resolution (mask_mr, 160 x 224). It has
no camera images, so nothing here involves a segmenter: the masks are the measurement.

For every cycle <name> this writes, under <paths.outputs>/descriptors/,
    pk12_<name>.csv   the usual Stage I table (droplet/stage1/descriptors.py)
    pk12_<name>.json  method = "label_masks", mm_per_px = NaN (units: px)
and it regenerates the conditions table named in the config (paths.conditions).

What the table is and is not:
  * Units are PIXELS of the original frames (the half-resolution mask is enlarged x2). The
    calibration is unknown -> no physics losses (scripts/03_train.py --no-physics).
  * plume, glare, confidence and gap_mm are empty (NaN): they need the image / a pool line.
  * The wire is not in the masks and its direction is not in the bundle. The droplet hangs below
    the anchor (the topmost point of the mask), so the axis used for volume_mm3 (solid of
    revolution) and neck_mm is the image vertical. Both are nominal shape numbers, not volumes.
  * transfer = 1 on frame 0 (the cycle starts right after the previous detachment) and on the
    frame of the largest area drop in the last part of the cycle (--tail). No threshold is tuned.
  * The frame rate is not in the bundle: t_s is the frame index divided by video.capture_fps of
    the config (1 -> "seconds" are frames).

--shape-pcs K additionally writes K PCA coefficients of the aligned SDF (sdf_lr) for every frame,
once per whole-table split of the ablation (scripts/03_train.py: ablation_splits = the withheld
cycles and every leave-one-<ablation.lolo_param>-out fold). The PCA of a split is fitted on the
frames of that split's TRAINING tables only:
    <paths.outputs>/shape/<split>/pk12_<name>.csv   frame, shape_pc1 .. shape_pcK
    <paths.outputs>/shape/<split>/pca.npz           mean, components, explained_variance_ratio
    <paths.outputs>/shape/<split>/split.json        the tables of train / val / test
"""
import argparse
import importlib
import json
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import pandas as pd

from droplet.config import Geometry, capture_fps, load_config
from droplet.io import LABEL_METHOD
from droplet.stage1.descriptors import DESCRIPTORS, compute_descriptors
from droplet.stage3.features import shape_cols, shape_pcs_from_sdf
from droplet.validation.splits import TEST, TRAIN, VAL

PREFIX = "pk12_"
NO_IMAGE = ("plume", "glare", "confidence")      # need the camera image, which the bundle lacks
UPSCALE = 2                                       # mask_mr is the aligned canvas at half resolution


def cycle_table(masks: np.ndarray, geom: Geometry, fps: float, tail: float) -> pd.DataFrame:
    """masks (T, H, W) bool, full-resolution canvas -> descriptor table of one cycle."""
    blank = np.zeros(masks.shape[1:], np.uint8)
    rows = []
    for t, m in enumerate(masks):
        d = compute_descriptors(m, blank, geom, np.nan)
        for k in NO_IMAGE:
            d[k] = np.nan
        d["frame"], d["t_s"] = t, t / fps
        rows.append(d)
    df = pd.DataFrame(rows)
    area = df["area_mm2"].fillna(0.0).to_numpy(float)
    vol = df["volume_mm3"].fillna(0.0).to_numpy(float)
    n = len(df)
    lo = max(int(np.floor((1.0 - tail) * n)), 1)
    end = lo + int(np.argmin(np.diff(area)[lo - 1:]))          # frame whose area fell the most
    flags = np.zeros(n, int)
    flags[0] = flags[end] = 1
    q = np.zeros(n)
    q[end] = max(vol[end - 1] - vol[end], 0.0)                 # frame 0: previous droplet not seen
    df["transfer"] = flags
    df["cycle"] = np.cumsum(flags) - 1
    df["q_transfer_mm3"] = q
    return df[["frame", "t_s"] + DESCRIPTORS + ["spatter_blobs", "valid", "cycle", "q_transfer_mm3"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--config", default="configs/package12.yaml")
    ap.add_argument("--tail", type=float, default=0.25,
                    help="the closing transfer is searched in this last fraction of the cycle")
    ap.add_argument("--shape-pcs", type=int, default=0,
                    help="K > 0: also write K PCA coefficients of sdf_lr per frame (per split)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    fps = capture_fps(cfg)
    z = np.load(args.npz, allow_pickle=False)
    names, cyc = [str(s) for s in z["names"]], z["cyc"]
    x0, x1, y0, y1 = (int(v) for v in z["canvas"])            # canvas relative to the anchor (px)
    h, w = (y1 - y0) // UPSCALE, (x1 - x0) // UPSCALE
    mr = np.unpackbits(z["mask_mr"], axis=-1)[:, :h * w].reshape(-1, h, w).astype(bool)
    geom = Geometry(roi_origin=(0, 0), roi_size=x1 - x0, tip=np.array([-x0, -y0], float),
                    wire_dir=np.array([0.0, -1.0]))             # nominal: wire above the anchor
    out = _common.ROOT / cfg["paths"]["outputs"] / "descriptors"
    out.mkdir(parents=True, exist_ok=True)
    cond, total = [], 0
    for ci, name in enumerate(names):
        m = mr[cyc == ci]
        m = m.repeat(UPSCALE, axis=1).repeat(UPSCALE, axis=2)
        df = cycle_table(m, geom, fps, args.tail)
        stem = PREFIX + name
        df.to_csv(out / f"{stem}.csv", index=False)
        ev = np.where(df["transfer"].to_numpy() > 0)[0]
        meta = {"video": stem, "method": LABEL_METHOD, "baseline": False,
                "source": f"{Path(args.npz).name} (mask_mr x{UPSCALE})", "mm_per_px": float("nan"),
                "units": "px", "frames": len(df), "transfers": int(len(ev)),
                "transfer_frames": [int(t) for t in ev], "valid_frac": float(df["valid"].mean()),
                "current_A": int(z["current"][ci]), "held_out_by_package_authors": bool(z["held"][ci]),
                "empty_columns": ["gap_mm", *NO_IMAGE]}
        json.dump(meta, open(out / f"{stem}.json", "w"), indent=2)
        cond.append({"video": stem, "condition_id": name.split("_")[0],
                     "current_A": int(z["current"][ci]), "wire_height_mm": np.nan,
                     "wire_feed_mm_s": np.nan, "travel_speed_mm_s": np.nan,
                     "wire_diameter_mm": np.nan, "material": "",
                     "notes": "from aligned.npz; held out by the package authors" if z["held"][ci]
                              else "from aligned.npz"})
        total += len(df)
        print(f"{stem}: {len(df)} frames, {int(z['current'][ci])} A, transfers at {ev.tolist()}, "
              f"area {df['area_mm2'].min():.0f} .. {df['area_mm2'].max():.0f} px^2, "
              f"valid {100 * df['valid'].mean():.1f} %")
    cpath = _common.ROOT / cfg["paths"]["conditions"]
    if cpath.name == "conditions.csv":
        raise SystemExit("refusing to overwrite data/conditions.csv: use a config whose "
                         "paths.conditions is the package table (configs/package12.yaml)")
    pd.DataFrame(cond).to_csv(cpath, index=False)
    print(f"{len(names)} cycles, {total} frames in total -> {out.relative_to(_common.ROOT)}; "
          f"conditions -> {cpath.relative_to(_common.ROOT)}")
    if args.shape_pcs > 0:
        sdf = {PREFIX + name: z["sdf_lr"][cyc == ci].astype(np.float32).reshape(int((cyc == ci).sum()), -1)
               for ci, name in enumerate(names)}
        write_shape_pcs(cfg, sdf, args.shape_pcs)


def write_shape_pcs(cfg, sdf, k):
    t3 = importlib.import_module("03_train")
    cond, tables = t3.load_real(cfg)
    for s, a in sdf.items():
        if len(a) != len(tables[s]):
            raise SystemExit(f"{s}: {len(a)} SDF frames but {len(tables[s])} table rows")
    root = _common.ROOT / cfg["paths"]["outputs"] / "shape"
    splits = t3.ablation_splits(cond, tables, cfg, (cfg.get("ablation") or {}).get("lolo_param"))
    for name, split in splits.items():
        train = sorted(s for s, v in split.items() if v == TRAIN)
        pcs, pca = shape_pcs_from_sdf(sdf, train, k)
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        for s, c in pcs.items():
            df = pd.DataFrame(c, columns=shape_cols(k))
            df.insert(0, "frame", np.arange(len(c)))
            df.to_csv(d / f"{s}.csv", index=False)
        np.savez(d / "pca.npz", **pca)
        json.dump({"train": train, "val": sorted(s for s, v in split.items() if v == VAL),
                   "test": sorted(s for s, v in split.items() if v == TEST),
                   "k": k, "fitted_on": "training tables only",
                   "explained_variance_ratio": [float(x) for x in pca["explained_variance_ratio"]]},
                  open(d / "split.json", "w"), indent=2)
        print(f"shape PCA [{name}]: K={k} fitted on {len(train)} training tables "
              f"({sum(len(sdf[s]) for s in train)} frames), explained variance "
              f"{100 * pca['explained_variance_ratio'].sum():.1f} % -> {d.relative_to(_common.ROOT)}")


if __name__ == "__main__":
    main()
