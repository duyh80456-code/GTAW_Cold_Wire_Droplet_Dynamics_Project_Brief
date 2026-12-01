"""Transfer-event detection on the descriptor series and cycle segmentation."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    if not np.isfinite(x).any():
        return np.full(x.shape, np.nan)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med)) * 1.4826 + 1e-9
    return (x - med) / mad


def merge_candidates(cand: np.ndarray, refractory_frames: int) -> np.ndarray:
    """Keep the first candidate of every burst closer than `refractory_frames`."""
    flags = np.zeros(len(cand), np.int8)
    last = -10 ** 9
    for t in np.where(cand)[0]:
        if t - last >= refractory_frames:
            flags[t] = 1
            last = t
    return flags


def previous_valid(x: np.ndarray):
    """For every index t: (value, index) of the nearest finite sample strictly before t.

    value is NaN and index is -1 where no finite sample precedes t.
    """
    x = np.asarray(x, float)
    n = len(x)
    idx = np.where(np.isfinite(x), np.arange(n), -1)
    last = np.maximum.accumulate(idx) if n else idx
    prev = np.concatenate([[-1], last[:-1]]).astype(int)
    val = np.where(prev >= 0, x[np.maximum(prev, 0)], np.nan)
    return val, prev


GLARE_MODES = ("off", "confirm", "or")


def glare_jumps(glare: np.ndarray, glare_z: float = 5.0, max_gap: int = 20) -> np.ndarray:
    """True where the glare rises by more than `glare_z` robust SDs over the previous valid frame."""
    z = robust_z(np.asarray(glare, float))
    n = len(z)
    prev, idx = previous_valid(z)
    ok = np.isfinite(z) & (idx >= 0) & (np.arange(n) - idx - 1 <= max_gap)
    return ok & (np.nan_to_num(z - prev) > glare_z)


def area_drops(area: np.ndarray, area_drop_frac: float = 0.25, refractory_frames: int = 20,
               persist_frames: int = 5) -> np.ndarray:
    """True at frames where the projected area drops.

    persist_frames = 0 (legacy, classical baseline): A(t) < (1 - frac) * A(p), p = nearest valid
    frame before t.

    persist_frames = k > 0: the drop must last. With B = median of the last k valid frames up
    to p and F = median of the first k valid frames from t on (both taken within
    `refractory_frames` frames, at least k // 2 + 1 samples each), t is a drop when
    A(t) < (1 - frac) * B  and  F < (1 - frac) * B.
    The first condition dates the drop, the second one rejects a single small mask between
    normal ones (and a small mask with nothing valid after it).

    In both cases nothing is inferred when more than `refractory_frames` frames are missing
    between p and t.
    """
    area = np.asarray(area, float)
    n = len(area)
    prev, idx = previous_valid(area)
    gap = np.arange(n) - idx - 1                           # missing frames between p and t
    ok = np.isfinite(area) & (idx >= 0) & (gap <= refractory_frames)
    thr = 1 - area_drop_frac
    single = ok & (np.nan_to_num(area) < thr * np.nan_to_num(prev))
    if persist_frames <= 0:
        return single
    k, need = int(persist_frames), int(persist_frames) // 2 + 1
    out = np.zeros(n, bool)
    finite = np.isfinite(area)
    for t in np.where(ok)[0]:
        p = idx[t]
        lo = max(p - refractory_frames, 0)
        before = area[lo:p + 1][finite[lo:p + 1]][-k:]
        after = area[t:t + refractory_frames + 1][finite[t:t + refractory_frames + 1]][:k]
        if len(before) < need or len(after) < need:
            continue
        b = np.median(before)
        out[t] = area[t] < thr * b and np.median(after) < thr * b
    return out


def detect_transfers(area: np.ndarray, glare: Optional[np.ndarray] = None,
                     area_drop_frac: float = 0.25, glare_z: float = 5.0,
                     refractory_frames: int = 20, glare_mode: str = "confirm",
                     persist_frames: int = 5, glare_window: int = 5,
                     return_info: bool = False):
    """Binary transfer flag per frame (and, with `return_info`, a dict of counts).

    A transfer is a drop of the projected area (see `area_drops`). What the ROI glare (arc
    flash) may do is set by `glare_mode`:

      "off"      glare is ignored.
      "confirm"  glare never creates a transfer. A glare jump within +-`glare_window` frames of
                 an area drop confirms it (counted in info["glare_confirmed"]). If the drop was
                 hidden by invalid frames -- it is then dated at the first valid frame t after
                 them -- and a glare jump lies in that hidden stretch (p, t], the transfer is
                 dated at the jump instead. Q_transfer is the same either way.
      "or"       a glare jump of more than `glare_z` robust SDs is a transfer by itself
                 (classical baseline; on label masks this mostly flags flashes without any loss
                 of area).

    Flags closer than `refractory_frames` are merged (first one kept).

    Missing samples (NaN: invalid mask, frame under review). p is the nearest *valid* frame
    before t, so a block of invalid frames creates no event by starting (an invalid frame is
    never compared) or by ending (the first valid frame after it is compared with the valid
    frames before it, not with a filled-in value). If more than `refractory_frames` frames are
    missing between p and t, nothing is inferred across the gap: the droplet may have detached
    and regrown unseen, and a drop measured over such a gap cannot be dated.
    """
    if glare_mode not in GLARE_MODES:
        raise ValueError(f"glare_mode must be one of {GLARE_MODES}, got {glare_mode!r}")
    area = np.asarray(area, float)
    n = len(area)
    cand = area_drops(area, area_drop_frac, refractory_frames, persist_frames)
    jumps = np.zeros(n, bool)
    if glare is not None and glare_mode != "off":
        jumps = glare_jumps(glare, glare_z, refractory_frames)
    info = {"glare_mode": glare_mode, "area_drops": 0, "glare_jumps": int(jumps.sum()),
            "glare_confirmed": 0, "glare_retimed": 0, "glare_only": 0}
    if glare_mode == "or":
        flags = merge_candidates(cand | jumps, refractory_frames)
        info["area_drops"] = int(merge_candidates(cand, refractory_frames).sum())
        info["glare_only"] = int((flags.astype(bool) & ~cand).sum())
        return (flags, info) if return_info else flags
    flags = merge_candidates(cand, refractory_frames)
    info["area_drops"] = int(flags.sum())
    if jumps.any():
        _, idx = previous_valid(area)
        for t in np.where(flags)[0]:
            near = np.where(jumps[max(t - glare_window, 0):t + glare_window + 1])[0]
            if not len(near):
                continue
            info["glare_confirmed"] += 1
            hidden = np.where(jumps[idx[t] + 1:t])[0]       # jumps on the invalid frames before t
            if len(hidden):
                flags[t] = 0
                flags[idx[t] + 1 + hidden[0]] = 1
                info["glare_retimed"] += 1
    return (flags, info) if return_info else flags


def cycle_ids(flags: np.ndarray) -> np.ndarray:
    """Cycle index per frame: cycle k runs from transfer k (inclusive) to transfer k+1.

    Frames before the first transfer get -1 (incomplete cycle).
    """
    c = np.cumsum(flags) - 1
    return c.astype(int)


def transferred_volume(volume: np.ndarray, flags: np.ndarray,
                       max_gap: Optional[int] = None) -> np.ndarray:
    """Q_transfer per frame (mm^3): volume lost at flagged frames, else 0.

    Q(t) = V(last valid frame before t) - V(first valid frame at or after t), clipped at 0.
    Missing volumes are not interpolated (that would smear the drop over the gap). Q is 0 when
    one side has no valid frame or, with `max_gap`, when more than `max_gap` frames are missing
    between the two valid frames (wire fed in between would bias the difference).
    """
    v = np.asarray(volume, float)
    n = len(v)
    before, i_before = previous_valid(v)
    after_rev, i_rev = previous_valid(v[::-1])              # nearest valid strictly after t
    after = np.where(np.isfinite(v), v, after_rev[::-1])
    i_after = np.where(np.isfinite(v), np.arange(n), np.where(i_rev[::-1] >= 0, n - 1 - i_rev[::-1], -1))
    q = np.zeros(n)
    for t in np.where(np.asarray(flags)[1:] > 0)[0] + 1:
        if i_before[t] < 0 or i_after[t] < 0:
            continue
        if max_gap is not None and i_after[t] - i_before[t] - 1 > max_gap:
            continue
        q[t] = max(before[t] - after[t], 0.0)
    return q


def cycle_stats(flags: np.ndarray, fps: float) -> Dict:
    t = np.where(flags > 0)[0]
    iv = np.diff(t)
    return {
        "n_transfers": int(len(t)),
        "rate_hz": float(len(t) / (len(flags) / fps)),
        "interval_frames_median": float(np.median(iv)) if len(iv) else np.nan,
        "interval_cv": float(iv.std() / iv.mean()) if len(iv) > 1 else np.nan,
    }
