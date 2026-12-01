"""Phase 0: data audit and the go/no-go experiment of the work plan.

Go/no-go question: does the ROI series show cycle-level structure (growth -> transfer)?
Three independent signals are computed on the wire-tip ROI:
  * pc1      - first principal component of the ROI pixels (unsupervised, no segmentation),
  * glare    - saturated-pixel fraction around the tip (arc flash at transfer),
  * area_px  - projected area from the classical baseline segmentation.
PC1 drops and glare flashes are detected independently; their agreement is reported (two
unrelated image cues for the same event), and both are compared with hand-marked transfer
instants when a CSV of frame indices is supplied (column `frame`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy import signal

from .config import Geometry
from .io import load_roi_stack
from .stage1.descriptors import glare as glare_fraction
from .stage1.events import merge_candidates, robust_z
from .stage1.segment_classical import ClassicalSegmenter


def roi_signals(video, geom: Geometry, seg_kwargs: Optional[Dict] = None) -> pd.DataFrame:
    frames, ts = load_roi_stack(video, geom.roi_box)
    n = len(frames)
    # PCA on a downsampled tight box around the tip
    x0, y0 = (geom.tip - 40).astype(int)
    tight = frames[:, max(y0, 0):y0 + 100, max(x0, 0):x0 + 110:2].reshape(n, -1).astype(np.float32)
    tight -= tight.mean(0)
    u, s, _ = np.linalg.svd(tight, full_matrices=False)
    pc1 = u[:, 0] * s[0]
    # orient PC1 so that it grows during droplet growth: correlate with classical area
    seg = ClassicalSegmenter(geom, **(seg_kwargs or {}))
    area = np.array([seg(f)[0].sum() for f in frames], float)
    if np.corrcoef(pc1, area)[0, 1] < 0:
        pc1 = -pc1
    glare = np.array([glare_fraction(f, geom) for f in frames])
    return pd.DataFrame({"frame": np.arange(n), "t_ms": ts, "pc1": pc1, "glare": glare,
                         "area_px": area, "mean": frames.reshape(n, -1).mean(1)})


def pc1_drops(pc1: np.ndarray, k: float = 0.35, span: int = 2, refractory: int = 20) -> np.ndarray:
    """Sharp PC1 drops: pc1[t-span] - pc1[t] > k * robust SD of pc1.

    Heuristic for a first look (thresholds in frames, set by eye on the reference video). It
    over-detects: most of its events are not transfers once checked against the label masks.
    The transfer flags of the pipeline come from stage1/events.py, not from here."""
    sd = 1.4826 * np.median(np.abs(pc1 - np.median(pc1))) + 1e-9
    drop = np.zeros(len(pc1), bool)
    drop[span:] = (pc1[:-span] - pc1[span:]) > k * sd
    return merge_candidates(drop, refractory)


def flashes(glare: np.ndarray, z: float = 5.0, refractory: int = 20) -> np.ndarray:
    """Arc flashes: jump of the robust z-score of the saturated fraction."""
    gz = robust_z(np.asarray(glare, float))
    return merge_candidates(np.diff(gz, prepend=gz[0]) > z, refractory)


def detect_auto_events(sig: pd.DataFrame, refractory: int = 20) -> np.ndarray:
    """Union of PC1 drops and flashes (one event per burst)."""
    both = (pc1_drops(sig["pc1"].to_numpy()) > 0) | (flashes(sig["glare"].to_numpy()) > 0)
    return merge_candidates(both, refractory)


def spectrum(x: np.ndarray, fps: float) -> Dict:
    x = signal.detrend(np.asarray(x, float))
    f, p = signal.welch(x, fs=fps, nperseg=min(256, len(x)))
    k = np.argmax(p[1:]) + 1
    ac = np.correlate(x, x, "full")[len(x) - 1:]
    ac /= ac[0]
    peaks, _ = signal.find_peaks(ac[: int(3 * fps)], height=0.1)
    return {"dominant_hz": float(f[k]), "acf_first_peak_frames": int(peaks[0]) if len(peaks) else None,
            "acf_first_peak_value": float(ac[peaks[0]]) if len(peaks) else None}


def compare_with_manual(auto_flags: np.ndarray, manual_frames, tol: int = 3) -> Dict:
    auto = np.where(auto_flags > 0)[0]
    manual = np.asarray(sorted(manual_frames))
    if len(manual) == 0:
        return {}
    hit = sum(np.any(np.abs(auto - m) <= tol) for m in manual)
    tp_auto = sum(np.any(np.abs(manual - a) <= tol) for a in auto)
    return {"manual_n": int(len(manual)), "auto_n": int(len(auto)),
            "recall": hit / len(manual), "precision": tp_auto / max(len(auto), 1),
            "tolerance_frames": tol}


def sawtooth_score(x: np.ndarray, flags: np.ndarray) -> Dict:
    """How saw-tooth-like is x between consecutive events?

    For every complete cycle: Spearman correlation of x with time inside the cycle (growth
    -> positive) and the drop across the event relative to the in-cycle range.
    """
    from scipy.stats import spearmanr
    ev = np.where(flags > 0)[0]
    rho, drops = [], []
    for a, b in zip(ev[:-1], ev[1:]):
        seg = x[a + 2:b - 1]  # skip flash frames
        if len(seg) >= 8:
            rho.append(spearmanr(np.arange(len(seg)), seg).correlation)
            rng = np.ptp(seg) + 1e-9
            drops.append((x[b - 2] - x[min(b + 2, len(x) - 1)]) / rng)
    return {"cycles": len(rho), "growth_rho_median": float(np.nanmedian(rho)) if rho else np.nan,
            "frac_cycles_growing": float(np.mean(np.asarray(rho) > 0.3)) if rho else np.nan,
            "drop_over_range_median": float(np.median(drops)) if drops else np.nan}


def plot_go_nogo(sig: pd.DataFrame, flags: np.ndarray, fps: float, out_png,
                 manual=None, title: str = ""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = sig["frame"].to_numpy() / fps
    fig, ax = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    for a, col, lab in zip(ax, ["pc1", "area_px", "glare"],
                           ["ROI PC1 (a.u.)", "classical area (px)", "glare (saturated frac.)"]):
        a.plot(t, sig[col], lw=0.7, color="#2b6cb0")
        a.set_ylabel(lab)
        for e in np.where(flags > 0)[0]:
            a.axvline(e / fps, color="#c53030", lw=0.5, alpha=0.5)
        if manual is not None:
            for m in manual:
                a.axvline(m / fps, color="#2f855a", lw=0.8, ls="--")
    ax[0].set_title(title + "  (red: auto events" + (", green dashed: manual" if manual is not None else "") + ")")
    ax[-1].set_xlabel("time (s)")
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=90)
    plt.close(fig)
