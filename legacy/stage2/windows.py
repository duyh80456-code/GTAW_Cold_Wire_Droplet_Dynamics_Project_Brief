"""Stage II: 1 s window statistics and dimensionless groups."""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from scipy import signal

from droplet.materials import G, Material
from droplet.stage1.events import previous_valid


def _slope(y: np.ndarray, fps: float) -> float:
    ok = np.isfinite(y)
    if ok.sum() < 5:
        return np.nan
    t = np.arange(len(y))[ok] / fps
    return float(np.polyfit(t, y[ok], 1)[0])


def _frac_positive(x: np.ndarray) -> float:
    ok = np.isfinite(x)
    return float((x[ok] > 0).mean()) if ok.any() else np.nan


def _detrended_std(y: np.ndarray) -> float:
    ok = np.isfinite(y)
    if ok.sum() < 5:
        return np.nan
    return float(np.std(signal.detrend(y[ok])))


def _nanmean(x) -> float:
    """Mean of the finite values; NaN (without a RuntimeWarning) if there are none."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    return float(x[ok].mean()) if ok.any() else np.nan


def window_stats(df: pd.DataFrame, fps: float, window: int = 60, hop: int = 30,
                 wire_diameter_mm: Optional[float] = None, material: Optional[Material] = None,
                 cv_context: int = 180, bridge_eps_mm: float = 0.0,
                 max_stale_frames: int = 20) -> pd.DataFrame:
    """One row per window [start, start+window).

    The transfer-interval CV needs >= 2 intervals; at ~1 transfer/s a 1 s window rarely has
    them, so the CV is computed over a centred context of `cv_context` frames (default 3 s).

    Frames with valid = 0 (no usable mask, or a mask flagged for review) do not contribute to
    any mask-derived statistic: their descriptors are treated as missing even if the table
    still holds numbers for them. Transfer flags are kept (they are events, not measurements).
    A window without usable frames gets NaN statistics and valid_frac = 0.
    `area_at_transfer` is the area on the last valid frame before the transfer, provided it
    is at most `max_stale_frames` old (an older area says nothing about the droplet that
    detached).
    """
    n = len(df)
    flags = df["transfer"].to_numpy()
    valid = (df["valid"].to_numpy(float) > 0) if "valid" in df else np.ones(n, bool)
    df = df.copy()
    masked = [c for c in ("area_mm2", "d_eq_mm", "xc_mm", "yc_mm", "aspect", "neck_mm", "gap_mm",
                          "volume_mm3", "plume", "confidence", "spatter_blobs") if c in df]
    df[masked] = df[masked].astype(float)
    df.loc[~valid, masked] = np.nan
    A = df["area_mm2"].to_numpy(float)
    A_before, i_before = previous_valid(A)     # area on the last valid frame before each frame
    A_before = np.where(np.arange(n) - i_before - 1 <= max_stale_frames, A_before, np.nan)
    rows = []
    for s in range(0, n - window + 1, hop):
        e = s + window
        w = df.iloc[s:e]
        f = flags[s:e]
        a = A[s:e]
        c0, c1 = max(0, (s + e) // 2 - cv_context // 2), min(n, (s + e) // 2 + cv_context // 2)
        iv = np.diff(np.where(flags[c0:c1] > 0)[0])
        at_transfer = A_before[s:e][f > 0]
        ok = valid[s:e]
        gap = w["gap_mm"].to_numpy(float)
        d_eq = w["d_eq_mm"].to_numpy(float)
        xc, yc = w["xc_mm"].to_numpy(float), w["yc_mm"].to_numpy(float)
        vel = np.hypot(np.gradient(xc), np.gradient(yc)) * fps  # mm/s
        r = {
            "start": s, "end": e, "t_center_s": (s + e) / 2 / fps,
            "f_transfer_hz": f.sum() / (window / fps),
            "interval_cv": float(iv.std() / iv.mean()) if len(iv) >= 2 else np.nan,
            "area_mean": _nanmean(a),
            "area_p95": np.nanpercentile(a, 95) if np.isfinite(a).any() else np.nan,
            "area_at_transfer": _nanmean(at_transfer),
            "osc_amp": np.hypot(_detrended_std(xc), _detrended_std(yc)),
            "bridge_frac": (float(np.mean(gap[ok] <= bridge_eps_mm))
                            if ok.any() and np.isfinite(gap[ok]).all() else np.nan),
            "neck_ratio": _nanmean(w["neck_mm"].to_numpy(float) / d_eq),
            "plume_level": _nanmean(w["plume"].to_numpy(float)),
            "dA_dt": _slope(a, fps),
            "gap_trend": _slope(gap, fps),
            "spatter_frac": _frac_positive(w["spatter_blobs"].to_numpy(float)),
            "valid_frac": float(ok.mean()),
        }
        d = _nanmean(d_eq) * 1e-3   # m
        v = _nanmean(vel) * 1e-3    # m/s
        if material is not None:
            r["bond"] = material.rho * G * d ** 2 / material.sigma
            r["weber"] = material.rho * v ** 2 * d / material.sigma
        if wire_diameter_mm:
            r["size_ratio"] = d * 1e3 / wire_diameter_mm
        rows.append(r)
    return pd.DataFrame(rows)


def frame_labels_from_windows(win: pd.DataFrame, n_frames: int, label_col: str = "regime") -> np.ndarray:
    """Per-frame label = label of the window whose centre is closest (for Stage III targets)."""
    centres = ((win["start"] + win["end"]) / 2).to_numpy()
    idx = np.abs(np.arange(n_frames)[:, None] - centres[None, :]).argmin(1)
    return win[label_col].to_numpy()[idx]
