"""Learning curve of the Stage III forecast: training subsets, raw predictions, pooled scores.

Folds (config `learning_curve.folds`): each fold keeps 3 test cycles; the other cycles are its
training pool. For fold f and draw r the pool (sorted by name) is shuffled ONCE with
numpy.random.default_rng(100 f + r); the first cycle of that order is the validation cycle and
the first k cycles are the subset of size k. The subsets of one draw are therefore nested
(3 in 5 in 7 in 9), they share the validation cycle, and k = |pool| is the whole pool.

Raw predictions (one file per run and model) are flat arrays with one entry per
(test cycle, origin frame t, horizon h, quantity q), t + h inside the cycle:
    cycle, frame (= t), seen (= t + 1), horizon, quantity, y_true (= y(t + h), raw),
    y_pred (median), y_lo / y_hi (10 / 90 % quantiles; NaN for ridge and hold)
in the same order for every model of a run, so hold can be matched entry by entry.

Scores (pooled over the test cycles of the 4 folds, per draw r and size k):
    R2    = 1 - sum (y - y_hat)^2 / sum (y - mean y)^2
    skill = 1 - RMSE / RMSE_hold
on the entries with seen >= min_seen where y, y_hat and the hold forecast are all finite.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

TRAIN, VAL, TEST = 0, 1, 2
FIELDS = ("cycle", "frame", "seen", "horizon", "quantity", "y_true", "y_pred", "y_lo", "y_hi")


def draw_seed(fold: int, r: int) -> int:
    return 100 * int(fold) + int(r)


def pool_of(folds: Dict, fold: int) -> List[str]:
    test = set(folds[fold])
    every = sorted({s for f in folds.values() for s in f})
    return [s for s in every if s not in test]


def draw_order(pool: Sequence[str], fold: int, r: int) -> List[str]:
    """The pool shuffled once with seed 100 fold + r; element 0 = the validation cycle."""
    rng = np.random.default_rng(draw_seed(fold, r))
    p = sorted(pool)
    return [p[i] for i in rng.permutation(len(p))]


def draw_subset(folds: Dict, fold: int, r: int, k: int):
    """(subset of k cycles, validation cycle); validation is in the subset."""
    order = draw_order(pool_of(folds, fold), fold, r)
    if not 2 <= k <= len(order):
        raise ValueError(f"k = {k}: needs 2 <= k <= {len(order)} (pool of fold {fold})")
    return order[:k], order[0]


def run_split(folds: Dict, fold: int, r: int, k: int, validation: bool = True) -> Dict[str, int]:
    """{stem: TRAIN / VAL / TEST} of one run; the pool cycles outside the subset are absent.
    validation = False: the first cycle of the draw trains too (all k cycles are TRAIN)."""
    sub, val = draw_subset(folds, fold, r, k)
    split = {s: (VAL if (validation and s == val) else TRAIN) for s in sub}
    split.update({s: TEST for s in folds[fold]})
    return split


def current_mix(stems: Sequence[str], current: Dict[str, float]) -> str:
    """'130:2;180:3;230:1' = number of cycles per current."""
    c: Dict[str, int] = {}
    for s in stems:
        key = f"{float(current[s]):g}"
        c[key] = c.get(key, 0) + 1
    return ";".join(f"{a}:{c[a]}" for a in sorted(c, key=float))


# ---------------------------------------------------------------------------- predictions
def flatten(names: Sequence[str], series: Dict[str, np.ndarray], forecast: Dict[str, np.ndarray],
            horizons: Sequence[int], quantities: Sequence[str]) -> Dict[str, np.ndarray]:
    """Flat raw predictions of one model.
    series[name]   (n, len(quantities)) measured raw values
    forecast[name] (n, H, Q) median, or (n, H, Q, 3) quantiles 10 / 50 / 90 %"""
    cols = {f: [] for f in FIELDS}
    for s in names:
        y, f = series[s], np.asarray(forecast[s], float)
        if f.ndim == 3:
            f = np.stack([np.full_like(f, np.nan), f, np.full_like(f, np.nan)], -1)
        n = len(y)
        for j, h in enumerate(horizons):
            t = np.arange(n - h)
            for qi, q in enumerate(quantities):
                m = len(t)
                cols["cycle"].append(np.full(m, s))
                cols["frame"].append(t)
                cols["seen"].append(t + 1)
                cols["horizon"].append(np.full(m, h))
                cols["quantity"].append(np.full(m, q))
                cols["y_true"].append(y[t + h, qi])
                cols["y_pred"].append(f[t, j, qi, 1])
                cols["y_lo"].append(f[t, j, qi, 0])
                cols["y_hi"].append(f[t, j, qi, 2])
    out = {k: np.concatenate(v) if v else np.zeros(0) for k, v in cols.items()}
    for k in ("cycle", "quantity"):
        out[k] = out[k].astype(str)
    for k in ("frame", "seen", "horizon"):
        out[k] = out[k].astype(np.int64)
    return out


def same_entries(a: Dict[str, np.ndarray], b: Dict[str, np.ndarray]) -> bool:
    return all(np.array_equal(a[k], b[k]) for k in ("cycle", "frame", "horizon", "quantity"))


def r2_skill(y: np.ndarray, p: np.ndarray, hold: np.ndarray) -> Dict[str, float]:
    ok = np.isfinite(y) & np.isfinite(p) & np.isfinite(hold)
    n = int(ok.sum())
    if n < 2:
        return {"r2": np.nan, "skill": np.nan, "rmse": np.nan, "rmse_hold": np.nan, "n": n}
    y, p, hold = y[ok], p[ok], hold[ok]
    sst = float(np.sum((y - y.mean()) ** 2))
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    rh = float(np.sqrt(np.mean((y - hold) ** 2)))
    return {"r2": 1 - float(np.sum((y - p) ** 2)) / sst if sst > 0 else np.nan,
            "skill": 1 - rmse / rh if rh > 0 else np.nan, "rmse": rmse, "rmse_hold": rh, "n": n}


def sort_entries(d: Dict[str, np.ndarray], order_keys=("cycle", "quantity", "horizon", "frame")):
    """Entries in a fixed order (independent of the order the files were read in)."""
    idx = np.lexsort(tuple(d[k] for k in reversed(order_keys)))
    return {k: v[idx] for k, v in d.items()}


def concat(parts: Sequence[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
