"""Stage I pipeline: video -> per-frame masks -> descriptor table (N x 12 + aux)."""
from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd

from ..config import Geometry
from ..io import iter_frames
from .descriptors import DESCRIPTORS, compute_descriptors
from .events import cycle_ids, detect_transfers, transferred_volume


def median_roi(video, geom: Geometry, step: int = 5) -> np.ndarray:
    frames = [g for _, _, g in iter_frames(video, geom.roi_box, step)]
    return np.median(np.stack(frames), 0).astype(np.uint8)


def extract_descriptors(video, geom: Geometry, segmenter: Callable, mm_per_px: float,
                        fps: float, event_cfg: Optional[Dict] = None,
                        on_frame: Optional[Callable] = None) -> pd.DataFrame:
    rows = []
    for i, t_ms, roi in iter_frames(video, geom.roi_box):
        mask, extra = segmenter(roi)
        d = compute_descriptors(mask, roi, geom, mm_per_px, prob=extra.get("prob"),
                                spatter_blobs=extra.get("spatter_blobs", 0))
        d["frame"], d["t_s"] = i, i / fps
        rows.append(d)
        if on_frame is not None:
            on_frame(i, roi, mask)
    df = pd.DataFrame(rows)
    return finalize(df, fps, event_cfg)


def area_ratio(area: np.ndarray, t: int, k: int = 5, reach: int = 20) -> float:
    """median of the first k finite areas from t on / median of the last k finite areas before t
    (both within `reach` frames) -- the quantity the persistence rule of events.area_drops tests."""
    before, after = area[max(t - reach - 1, 0):t], area[t:t + reach + 1]
    before, after = before[np.isfinite(before)][-k:], after[np.isfinite(after)][:k]
    if not len(before) or not len(after):
        return float("nan")
    return float(np.median(after) / np.median(before))


def finalize(df: pd.DataFrame, fps: float, event_cfg: Optional[Dict] = None,
             event_area: Optional[np.ndarray] = None,
             event_volume: Optional[np.ndarray] = None) -> pd.DataFrame:
    """Transfer flags, cycle index and Q_transfer from the raw per-frame descriptors.

    `event_area` / `event_volume` (default: the table's own columns): the series the events are
    detected on. scripts/import_rle_labels.py passes the area / volume of EVERY frame that has a
    mask, including the ones flagged for review, whose descriptors are NaN in the table
    (valid = 0). valid = 0 only keeps a frame out of the model's inputs and targets; a droplet
    that detaches inside a review stretch is still a transfer.

    With event_cfg["drop_zero_q"] (default on) a flag whose Q_transfer comes out as 0 -- no
    volume left the droplet -- is removed. df.attrs["events"] holds the counts, the flagged
    frames with their area ratio after/before, and how many lie in a review stretch
    (`transfers_in_review`: the flagged frame or the frame before it has valid = 0).
    """
    ec = event_cfg or {}
    refr = ec.get("refractory_frames", 20)
    k = ec.get("persist_frames", 5)
    area = df["area_mm2"].to_numpy(float) if event_area is None else np.asarray(event_area, float)
    vol = df["volume_mm3"].to_numpy(float) if event_volume is None else np.asarray(event_volume, float)
    flags, info = detect_transfers(area, df["glare"].to_numpy(),
                                   ec.get("area_drop_frac", 0.25), ec.get("glare_z", 5.0), refr,
                                   glare_mode=ec.get("glare_mode", "confirm"),
                                   persist_frames=k,
                                   glare_window=ec.get("glare_window", 5), return_info=True)
    q = transferred_volume(vol, flags, refr)
    info["dropped_zero_q"] = 0
    if ec.get("drop_zero_q", True):
        zero = (flags > 0) & ~(q > 0)
        info["dropped_zero_q"] = int(zero.sum())
        info["dropped_zero_q_frames"] = [int(i) for i in np.where(zero)[0]]
        flags = np.where(zero, 0, flags).astype(flags.dtype)
    ev = np.where(flags > 0)[0]
    valid = df["valid"].to_numpy(float) > 0
    in_review = [bool(not valid[t] or (t > 0 and not valid[t - 1])) for t in ev]
    info["transfers"] = int(len(ev))
    info["events_on"] = "table columns" if event_area is None else "every frame with a mask (valid = 0 included)"
    info["transfer_frames"] = [int(t) for t in ev]
    info["area_after_over_before"] = [round(area_ratio(area, t, max(k, 1), refr), 3) for t in ev]
    info["transfers_in_review"] = int(sum(in_review))
    info["transfers_in_review_frames"] = [int(t) for t, r in zip(ev, in_review) if r]
    df["transfer"] = flags
    df["cycle"] = cycle_ids(flags)
    df["q_transfer_mm3"] = q
    cols = ["frame", "t_s"] + DESCRIPTORS + ["spatter_blobs", "valid", "cycle", "q_transfer_mm3"]
    out = df[cols].copy()
    out.attrs["events"] = info
    return out
