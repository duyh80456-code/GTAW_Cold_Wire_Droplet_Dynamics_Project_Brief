"""Metrics of Section 7."""
from __future__ import annotations

from typing import Callable, Dict

import numpy as np


def nrmse(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> Dict:
    """pred/target/mask (N, D) in physical units -> RMSE_d / SD_d(test), mean over descriptors."""
    out = []
    for d in range(target.shape[1]):
        m = mask[:, d] > 0
        if m.sum() < 3:
            continue
        sd = target[m, d].std()
        if sd < 1e-12:
            continue
        out.append(np.sqrt(np.mean((pred[m, d] - target[m, d]) ** 2)) / sd)
    return {"nrmse": float(np.mean(out)) if out else np.nan, "per_descriptor": out}


def hold_skill(pred: np.ndarray, hold: np.ndarray, target: np.ndarray, mask: np.ndarray) -> Dict:
    """Skill against the "nothing changes" reference  y(t + h) = y(t).

    pred / hold / target / mask: same shape, in STANDARDISED units (training-set scaler), so the
    descriptors can be pooled. hold = the measured y(t) of the frame the forecast is made at.
        rmse       = sqrt(mean (pred - target)^2)      over the entries with mask > 0
        rmse_hold  = sqrt(mean (hold - target)^2)      over the same entries
        skill      = 1 - rmse / rmse_hold      (0 = no better than hold, 1 = perfect, < 0 = worse)
    An entry whose y(t) is missing cannot be scored against hold; the caller leaves it out of
    `mask` so both errors are always taken over exactly the same entries. skill is NaN when
    there is nothing to score or the hold error is 0 (the target never moves)."""
    m = np.asarray(mask) > 0
    n = int(m.sum())
    if n == 0:
        return {"rmse": np.nan, "rmse_hold": np.nan, "skill": np.nan, "n": 0}
    e = float(np.sqrt(np.mean((np.asarray(pred)[m] - np.asarray(target)[m]) ** 2)))
    e0 = float(np.sqrt(np.mean((np.asarray(hold)[m] - np.asarray(target)[m]) ** 2)))
    return {"rmse": e, "rmse_hold": e0, "skill": float(1.0 - e / e0) if e0 > 1e-12 else np.nan, "n": n}


def transfer_time_error(pred_frames: np.ndarray, true_frames: np.ndarray, censored: np.ndarray) -> Dict:
    """`n_events` = scored frames that have a transfer after them (not censored). n_events = 0
    means there was nothing to score -- the medians are then NaN by definition, not by error."""
    ok = ~censored.astype(bool)
    e = np.abs(pred_frames[ok] - true_frames[ok])
    if e.size == 0:
        return {"median_frames": np.nan, "p90_frames": np.nan, "n": 0, "n_events": 0}
    return {"median_frames": float(np.median(e)), "p90_frames": float(np.percentile(e, 90)),
            "n": int(e.size), "n_events": int(e.size)}


def mass_residual_per_cycle(V: np.ndarray, q: np.ndarray, cycle: np.ndarray, feed_rate_mm3_s: float,
                            fps: float) -> np.ndarray:
    """|integrated mass-balance residual| per complete cycle, % of the wire volume fed in it."""
    res = []
    for c in np.unique(cycle[cycle >= 0]):
        idx = np.where(cycle == c)[0]
        if len(idx) < 3 or idx[-1] + 1 >= len(V):
            continue
        a, b = idx[0], idx[-1] + 1
        fed = feed_rate_mm3_s * (b - a) / fps
        dV = V[b] - V[a]
        res.append(100.0 * abs(dV - (fed - q[a + 1:b + 1].sum())) / fed)
    return np.asarray(res)


def rollout_correlation(pred: np.ndarray, true: np.ndarray) -> float:
    ok = np.isfinite(pred) & np.isfinite(true)
    if ok.sum() < 3 or np.std(pred[ok]) < 1e-12 or np.std(true[ok]) < 1e-12:
        return np.nan
    return float(np.corrcoef(pred[ok], true[ok])[0, 1])


def bootstrap_ci(values: np.ndarray, stat: Callable = np.mean, n_boot: int = 2000,
                 alpha: float = 0.05, seed: int = 0) -> Dict:
    """95 % bootstrap interval over test cycles (pass one value per cycle)."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"stat": np.nan, "lo": np.nan, "hi": np.nan}
    rng = np.random.default_rng(seed)
    boots = [stat(rng.choice(v, v.size, replace=True)) for _ in range(n_boot)]
    return {"stat": float(stat(v)), "lo": float(np.percentile(boots, 100 * alpha / 2)),
            "hi": float(np.percentile(boots, 100 * (1 - alpha / 2)))}
