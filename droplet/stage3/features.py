"""Optional input / target transforms of the Stage III forecast (all OFF by default).

Every option is a key of the `model:` section of the config. With the defaults below the
dataset, the model and the training loop are exactly the ones of the plain window forecast.

    target_mode     absolute | delta   delta: target = y(t+h) - y(t) in standardised units;
                                       the forecast is y(t) + delta (y(t) = the model input at t)
    targets         None | [cols]      forecast targets (default: dataset.TARGET_COLS that are measured)
    smooth_frames   1 | k              k > 1: inputs = CAUSAL mean of the last k frames,
                                       targets = SYMMETRIC mean of k frames centred on the frame
    dropout         0.0 | p            dropout after every block (PhysicsSSM and LSTMModel)
    sequence_mode   window | cycle     cycle: one training sample = one whole cycle from frame 0
    shape_latent    0 | K              K PCA coefficients of the aligned SDF as extra inputs and
                                       auxiliary targets (loss weight shape_weight)
    forecast_mode   direct | rollout   rollout: one-frame-ahead delta, run on its own median
    osc_states      False | True       complex (oscillating) state matrix in every SSM block
    input_noise     0.0 | sigma        training only: Gaussian noise (standardised units) added to
                                       the measured inputs of every batch (not at evaluation)
    linear_branch   0 | N              SSM only: per-column linear map of the last N inputs added
                                       to every quantile of every head (DLinear-style skip path,
                                       zero-initialised, so the model starts as the plain SSM)
    The ridge residual mode (forecast = ridge + SSM) is not an option of this table: it is the
    per-series `base` array of dataset.VideoSeries (scripts/run_experiments.py).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

OPTION_DEFAULTS = dict(
    target_mode="absolute", targets=None, smooth_frames=1, dropout=0.0,
    sequence_mode="window", shape_latent=0, shape_weight=0.3, forecast_mode="direct",
    osc_states=False,
    min_loss_step=20,        # sequence_mode cycle: loss on steps t >= 20 of the cycle
    cycle_batch_size=2,      # sequence_mode cycle: cycles per batch (padded, length mask)
    unroll_steps=10,         # forecast_mode rollout: steps unrolled on the model's own median
    unroll_every=5,          # ... from every 5th frame of the cycle
    osc_period_frames=(20.0, 100.0),
    input_noise=0.0,
    linear_branch=0,
    selective="full",       # full | lti (constant delta, B, C) | fixdelta (constant delta)
    control_in_delta=True,   # the control term U c_t inside delta
)
CHOICES = dict(target_mode=("absolute", "delta"), sequence_mode=("window", "cycle"),
               forecast_mode=("direct", "rollout"), selective=("full", "lti", "fixdelta"))


def options(mcfg: Dict) -> Dict:
    """The option keys of a model config, defaults filled in, values checked."""
    o = {k: mcfg.get(k, v) for k, v in OPTION_DEFAULTS.items()}
    for k, allowed in CHOICES.items():
        if o[k] not in allowed:
            raise ValueError(f"model.{k} = {o[k]!r}; allowed: {allowed}")
    o["smooth_frames"] = int(o["smooth_frames"] or 1)
    o["shape_latent"] = int(o["shape_latent"] or 0)
    o["osc_states"] = bool(o["osc_states"])
    o["input_noise"] = float(o["input_noise"] or 0.0)
    o["linear_branch"] = int(o["linear_branch"] or 0)
    o["control_in_delta"] = bool(o["control_in_delta"])
    if o["selective"] != "full" and o["osc_states"]:
        raise ValueError("model.selective lti / fixdelta is implemented for real states only")
    if o["linear_branch"] and o["sequence_mode"] != "window":
        raise ValueError("linear_branch is implemented for sequence_mode window only")
    if o["forecast_mode"] == "rollout" and o["sequence_mode"] != "cycle":
        raise ValueError("forecast_mode rollout is implemented for sequence_mode cycle only")
    return o


def model_horizons(mcfg: Dict) -> List[int]:
    """Horizons of the model heads: rollout models predict one frame ahead only."""
    return [1] if options(mcfg)["forecast_mode"] == "rollout" else list(mcfg["horizons_frames"])


def smooth_shift(mcfg: Dict) -> int:
    """Frames between a causal k-mean and the symmetric k-mean it equals:
    causal mean at t + s == centred mean at t, s = (k - 1) // 2."""
    return (options(mcfg)["smooth_frames"] - 1) // 2


def shape_cols(k: int) -> List[str]:
    return [f"shape_pc{i + 1}" for i in range(int(k))]


# ------------------------------------------------------------------------------- smoothing
def _window_mean(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """NaN-aware mean of y[lo[t]:hi[t]] for every t (rows), per column."""
    ok = np.isfinite(y)
    c = np.concatenate([np.zeros((1, y.shape[1])), np.cumsum(np.where(ok, y, 0.0), 0)], 0)
    n = np.concatenate([np.zeros((1, y.shape[1])), np.cumsum(ok, 0)], 0)
    s, k = c[hi] - c[lo], n[hi] - n[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(k > 0, s / np.maximum(k, 1), np.nan)


def causal_smooth(y: np.ndarray, k: int, skip: Sequence[int] = ()) -> np.ndarray:
    """out[t] = mean of y[t-k+1 .. t] (the frames that exist and are measured). Never uses a
    frame after t. Columns in `skip` (event flags) are returned unchanged."""
    y = np.asarray(y, float)
    if k <= 1:
        return y.copy()
    t = np.arange(len(y))
    out = _window_mean(y, np.maximum(t - k + 1, 0), t + 1)
    out[:, list(skip)] = y[:, list(skip)]
    return out


def centered_smooth(y: np.ndarray, k: int, skip: Sequence[int] = ()) -> np.ndarray:
    """out[t] = mean of y[t-(k-1)//2 .. t+k//2] (target smoothing: looks ahead by design)."""
    y = np.asarray(y, float)
    if k <= 1:
        return y.copy()
    t = np.arange(len(y))
    out = _window_mean(y, np.maximum(t - (k - 1) // 2, 0), np.minimum(t + k // 2 + 1, len(y)))
    out[:, list(skip)] = y[:, list(skip)]
    return out


# ------------------------------------------------------------------------------- shape PCA
def fit_pca(frames: np.ndarray, k: int) -> Dict[str, np.ndarray]:
    """PCA of flattened frames (N, P) -> mean (P,), components (k, P), explained variance ratio.
    The sign of every component is fixed (largest loading positive) so refits agree."""
    x = np.asarray(frames, np.float64)
    mean = x.mean(0)
    xc = x - mean
    # Gram matrix: N (a few thousand frames) is smaller than P (pixels)
    g = xc @ xc.T
    w, v = np.linalg.eigh(g)
    order = np.argsort(w)[::-1][:k]
    w, v = np.clip(w[order], 0.0, None), v[:, order]
    comps = (v.T @ xc) / np.sqrt(np.maximum(w, 1e-12))[:, None]
    sign = np.sign(comps[np.arange(k), np.abs(comps).argmax(1)])
    comps *= np.where(sign == 0, 1.0, sign)[:, None]
    total = float((xc ** 2).sum())
    return {"mean": mean.astype(np.float32), "components": comps.astype(np.float32),
            "explained_variance_ratio": (w / total if total > 0 else w).astype(np.float64)}


def pca_transform(frames: np.ndarray, pca: Dict[str, np.ndarray]) -> np.ndarray:
    x = np.asarray(frames, np.float32).reshape(len(frames), -1)
    return (x - pca["mean"]) @ pca["components"].T


def shape_pcs_from_sdf(sdf_by_stem: Dict[str, np.ndarray], train_stems: Sequence[str],
                       k: int) -> (Dict[str, np.ndarray], Dict[str, np.ndarray]):
    """Fit the PCA on the frames of `train_stems` ONLY; coefficients for every stem."""
    missing = [s for s in train_stems if s not in sdf_by_stem]
    if missing:
        raise KeyError(f"no SDF frames for {missing}")
    fr = np.concatenate([sdf_by_stem[s].reshape(len(sdf_by_stem[s]), -1) for s in train_stems], 0)
    pca = fit_pca(fr, k)
    return {s: pca_transform(a, pca) for s, a in sdf_by_stem.items()}, pca


def target_weights(cols: Sequence[str], targets: Sequence[str], k_shape: int,
                   shape_weight: float) -> np.ndarray:
    """Loss weight of every column: 1 for a target, shape_weight for a shape coefficient
    (auxiliary target), 0 for an input-only column."""
    aux = set(shape_cols(k_shape))
    return np.array([shape_weight if c in aux else 1.0 if c in targets else 0.0 for c in cols],
                    np.float32)


def merge_model_cfg(base: Dict, *over: Optional[Dict]) -> Dict:
    out = dict(base)
    for o in over:
        out.update(o or {})
    return out
