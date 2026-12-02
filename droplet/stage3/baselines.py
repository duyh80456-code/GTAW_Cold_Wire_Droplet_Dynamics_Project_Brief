"""Reference forecasts for the Stage III ablation: hold and ridge regression.

hold   y_hat(t + h) = y(t), the last measured value.

ridge  one linear model per forecast quantity and per horizon h:
           delta_hat = w . [x(t - k) - x(t)  for k = 1 .. N-1, every input column] + b
           y_hat(t + h) = x(t) + delta_hat
       x = the standardised model input (the raw descriptors, or their causal k-frame mean when
       the SSM of that ablation step uses smoothed inputs; optionally with the shape PCA
       coefficients as extra input columns). The target is the delta y(t + h) - x(t), with y the
       target series of that step (raw, or the symmetric k-frame mean).
       The penalty is chosen per quantity and horizon on the VALIDATION cycles; the weights are
       fitted on the TRAINING cycles only. Test cycles are only predicted.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from .dataset import Scaler, VideoSeries, model_inputs, target_series

ALPHAS = tuple(10.0 ** np.arange(-4.0, 8.01, 0.5))


def lag_features(xz: np.ndarray, origins: np.ndarray, N: int, in_idx: Sequence[int]) -> np.ndarray:
    """(len(origins), (N-1) * len(in_idx)): x(t - k) - x(t), k = 1 .. N-1 (needs t >= N-1)."""
    x = xz[:, in_idx]
    k = np.arange(1, N)
    lagged = x[origins[:, None] - k[None, :]]                         # (M, N-1, C)
    return (lagged - x[origins][:, None, :]).reshape(len(origins), -1)


def _rows(xz, tz, n, N, h, in_idx, out_idx, split, want):
    """Origins t of one series usable for (N, h): t >= N-1, t + h < n, split[t + h] == want
    (and split[t] == want), features and target finite."""
    t = np.arange(N - 1, n - h)
    t = t[(split[t] == want) & (split[t + h] == want)]
    if len(t) == 0:
        return t, np.zeros((0, (N - 1) * len(in_idx))), np.zeros((0, len(out_idx)))
    X = lag_features(xz, t, N, in_idx)
    Y = tz[t + h][:, out_idx] - xz[t][:, out_idx]
    ok = np.isfinite(X).all(1) & np.isfinite(Y).all(1)
    return t[ok], X[ok], Y[ok]


class RidgeBank:
    """Ridge models for one input configuration and one history length N:
    one per (horizon, quantity). Fitted on split == 0, penalty chosen on split == 1."""

    def __init__(self, N: int, horizons: Sequence[int], quantities: Sequence[str],
                 inputs: Sequence[str], opts: Optional[Dict] = None,
                 alphas: Sequence[float] = ALPHAS):
        self.N, self.H, self.Q, self.inputs = int(N), list(horizons), list(quantities), list(inputs)
        self.opts = dict(opts or {})
        self.alphas = list(alphas)
        self.coef: Dict = {}
        self.info: Dict = {}

    def _series(self, v: VideoSeries, ys: Scaler):
        xz = model_inputs(v, ys, self.opts)
        tz = target_series(v, ys, self.opts) if self.opts.get("smooth_frames", 1) > 1 else xz
        return xz, tz, [v.cols.index(c) for c in self.inputs], [v.cols.index(c) for c in self.Q]

    def fit(self, videos: Sequence[VideoSeries], ys: Scaler) -> "RidgeBank":
        for h in self.H:
            tr, va = [], []
            for v in videos:
                xz, tz, ii, oi = self._series(v, ys)
                tr.append(_rows(xz, tz, len(v.y), self.N, h, ii, oi, v.split, 0)[1:])
                va.append(_rows(xz, tz, len(v.y), self.N, h, ii, oi, v.split, 1)[1:])
            X = np.concatenate([a for a, _ in tr])
            Y = np.concatenate([b for _, b in tr])
            Xv = np.concatenate([a for a, _ in va])
            Yv = np.concatenate([b for _, b in va])
            if len(X) == 0:
                raise RuntimeError(f"ridge N={self.N} h={h}: no training rows")
            mx, my = X.mean(0), Y.mean(0)
            U, s, Vt = np.linalg.svd(X - mx, full_matrices=False)
            UtY = U.T @ (Y - my)
            sols = {a: Vt.T @ ((s / (s ** 2 + a))[:, None] * UtY) for a in self.alphas}
            for qi, q in enumerate(self.Q):
                if len(Xv):
                    err = {a: float(np.sqrt(np.mean(((Xv - mx) @ W[:, qi] + my[qi] - Yv[:, qi]) ** 2)))
                           for a, W in sols.items()}
                    best = min(err, key=err.get)
                else:                      # no validation rows: the middle of the grid
                    err, best = {}, self.alphas[len(self.alphas) // 2]
                W = sols[best][:, qi]
                self.coef[(h, q)] = (W, float(my[qi] - mx @ W))
                self.info[f"h{h}/{q}"] = {"alpha": best, "val_rmse_z": err.get(best, np.nan),
                                          "n_train": int(len(X)), "n_val": int(len(Xv)),
                                          "alpha_on_grid_edge": best in (self.alphas[0], self.alphas[-1])}
        return self

    def fit_cv(self, videos: Sequence[VideoSeries], ys: Scaler) -> "RidgeBank":
        """Fit on EVERY training series (split == 0); the penalty of each (horizon, quantity) is
        chosen by leaving out one training series at a time (pooled squared error over the
        left-out series). Validation / test series are never read."""
        train = [v for v in videos if (v.split == 0).any()]
        if len(train) < 2:
            raise RuntimeError("leave-one-cycle-out needs at least 2 training series")
        for h in self.H:
            parts = []
            for v in train:
                xz, tz, ii, oi = self._series(v, ys)
                _, X, Y = _rows(xz, tz, len(v.y), self.N, h, ii, oi, v.split, 0)
                if len(X):
                    parts.append((v.name, X, Y))
            if len(parts) < 2:
                raise RuntimeError(f"ridge N={self.N} h={h}: fewer than 2 training series with rows")
            stats = [(len(X), X.sum(0), Y.sum(0), X.T @ X, X.T @ Y) for _, X, Y in parts]

            def solve(use):
                n = sum(stats[i][0] for i in use)
                mx = sum(stats[i][1] for i in use) / n
                my = sum(stats[i][2] for i in use) / n
                G = sum(stats[i][3] for i in use) - n * np.outer(mx, mx)
                B = sum(stats[i][4] for i in use) - n * np.outer(mx, my)
                w, V = np.linalg.eigh((G + G.T) / 2)
                return mx, my, np.clip(w, 0.0, None), V, V.T @ B           # W(a) = V diag(1/(w+a)) VtB

            sse = np.zeros((len(self.alphas), len(self.Q)))
            nval = 0
            for j, (_, Xv, Yv) in enumerate(parts):
                mx, my, w, V, VtB = solve([i for i in range(len(parts)) if i != j])
                P = (Xv - mx) @ V
                for ai, a in enumerate(self.alphas):
                    pred = P @ (VtB / (w + a)[:, None]) + my
                    sse[ai] += ((pred - Yv) ** 2).sum(0)
                nval += len(Xv)
            mx, my, w, V, VtB = solve(range(len(parts)))
            n_train = sum(len(X) for _, X, _ in parts)
            for qi, q in enumerate(self.Q):
                ai = int(np.argmin(sse[:, qi]))
                best = self.alphas[ai]
                W = V @ (VtB[:, qi] / (w + best))
                self.coef[(h, q)] = (W, float(my[qi] - mx @ W))
                self.info[f"h{h}/{q}"] = {"alpha": best, "cv_rmse_z": float(np.sqrt(sse[ai, qi] / nval)),
                                          "n_train": int(n_train), "n_folds": len(parts),
                                          "selection": "leave one training cycle out",
                                          "alpha_on_grid_edge": best in (self.alphas[0], self.alphas[-1])}
        return self

    def predict(self, v: VideoSeries, ys: Scaler) -> np.ndarray:
        """(n, len(H), len(Q)) physical units; NaN where the forecast cannot be made
        (t < N-1, t + h past the end, or a missing input)."""
        xz, _, ii, oi = self._series(v, ys)
        n = len(v.y)
        out = np.full((n, len(self.H), len(self.Q)), np.nan)
        t = np.arange(self.N - 1, n)
        if len(t) == 0:
            return out
        X = lag_features(xz, t, self.N, ii)
        ok = np.isfinite(X).all(1)
        for j, h in enumerate(self.H):
            for qi, q in enumerate(self.Q):
                W, b = self.coef[(h, q)]
                z = xz[t, oi[qi]] + X @ W + b
                z = np.where(ok & (t + h < n), z, np.nan)
                out[t, j, qi] = z * ys.std[oi[qi]] + ys.mean[oi[qi]]
        return out

    def state(self) -> Dict:
        return {"N": self.N, "horizons": self.H, "quantities": self.Q, "inputs": self.inputs,
                "smooth_frames": self.opts.get("smooth_frames", 1), "info": self.info}


def hold_forecast(v: VideoSeries, horizons: Sequence[int], quantities: Sequence[str]) -> np.ndarray:
    """(n, len(H), len(Q)): y_hat(t + h) = y(t), raw last value; NaN past the end."""
    n = len(v.y)
    y = v.y[:, [v.cols.index(q) for q in quantities]]
    out = np.repeat(y[:, None, :], len(horizons), 1).astype(float)
    for j, h in enumerate(horizons):
        out[n - h:, j] = np.nan
    return out
