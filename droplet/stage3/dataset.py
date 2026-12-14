"""Stage III data: per-video series -> fixed-length windows with multi-horizon targets.

Every step tau of a window carries its own targets (sequence-to-sequence training):
    y(tau + h) for h in horizons (h = 0 is a denoised nowcast, h = 1 drives rollouts);
        only TARGET_COLS are targets, the other descriptors are inputs only
    time to the next transfer (frames) with a censoring flag
    detachment (transfer) within (tau, tau + h]
    Q(tau, tau + h]  observed transferred volume, and whether the droplet stays pendant
Loss is applied only on the last `supervised_steps` of the window and only on frames whose
split label matches the dataset's split.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from ..stage1.descriptors import DESCRIPTORS
from .features import causal_smooth, centered_smooth

STATE_COLS = list(DESCRIPTORS)
# Forecast targets = the continuous physical state. The remaining columns (transfer flag, plume,
# confidence, glare) are model *inputs* only: they are flags / imaging nuisance, `transfer` has
# its own heads (det, ttt), and a quantile loss on the arc-flash spikes of `glare` would spend
# capacity on something that is never scored.
TARGET_COLS = ["area_mm2", "d_eq_mm", "xc_mm", "yc_mm", "aspect", "neck_mm", "gap_mm", "volume_mm3"]
TARGET_MASK = np.array([c in TARGET_COLS for c in STATE_COLS], np.float32)
# Everything computed from the mask. On frames with valid = 0 (no usable mask / mask flagged for
# review) these are missing by definition, whatever numbers the table holds: NaN -> xmask = 0 at
# the input and fut_mask = 0 as a target. `transfer` and `glare` are image/event level and stay.
MASK_DERIVED = TARGET_COLS + ["plume", "confidence"]


def active_target_cols(videos, candidates: Optional[Sequence[str]] = None) -> List[str]:
    """TARGET_COLS (or `candidates`) that are measured at all: a column that is NaN on every
    frame of every video (gap_mm without a pool line) is not a forecast target and is not scored."""
    y = np.concatenate([v.y for v in videos], 0)
    cols = videos[0].cols
    cand = TARGET_COLS if candidates is None else candidates
    return [c for c in cand if c in cols and np.isfinite(y[:, cols.index(c)]).any()]


def target_mask(cols: Optional[Sequence[str]] = None,
                all_cols: Optional[Sequence[str]] = None) -> np.ndarray:
    cols = TARGET_COLS if cols is None else cols
    return np.array([c in cols for c in (STATE_COLS if all_cols is None else all_cols)], np.float32)


def control_features(u: np.ndarray, u_scaler: "Scaler") -> np.ndarray:
    """Model input for the controls: [standardised value (0 where missing), available?].

    A control that is empty in data/conditions.csv is NOT a control at 0 A / 0 mm: its value
    slot is zero and its availability flag is 0, exactly like a missing descriptor (x, xmask)."""
    z = u_scaler.transform(np.asarray(u, float))
    return np.concatenate([np.nan_to_num(z), np.isfinite(z)], -1).astype(np.float32)


@dataclass
class VideoSeries:
    name: str
    y: np.ndarray                 # (N, D) raw descriptors, NaN = missing
    u: np.ndarray                 # (N, U) raw control inputs, NaN = not recorded
    transfer: np.ndarray          # (N,) 0/1
    q_transfer: np.ndarray        # (N,) mm^3 removed at transfer frames
    pendant: np.ndarray           # (N,) bool: droplet hanging on the wire, not touching the pool
    split: np.ndarray             # (N,) int: 0 train, 1 val, 2 test, -1 excluded
    cycle: np.ndarray             # (N,) int
    # vw_mm_s, dw_mm, rho, sigma, fps, mm_per_px (NaN = table is in pixels -> no physics)
    phys: Dict[str, float] = field(default_factory=dict)
    # names of the columns of y: the 12 descriptors, then optional extra columns (shape PCs)
    cols: List[str] = field(default_factory=lambda: list(STATE_COLS))
    # residual mode (scripts/run_experiments.py, ridge residual): (N, len(model horizons), D)
    # standardised offsets; the targets are y(t + h) - base[t, h] and the forecast adds base back.
    # None = the plain forecast. Must be finite (0 = no offset).
    base: Optional[np.ndarray] = None

    def with_columns(self, names: Sequence[str], values: np.ndarray) -> "VideoSeries":
        """A copy with extra columns appended to y (e.g. the shape PCA coefficients)."""
        values = np.asarray(values, float).reshape(len(self.y), -1)
        if values.shape[1] != len(names):
            raise ValueError(f"{len(names)} names for {values.shape[1]} columns")
        if self.base is not None:
            raise ValueError("add the extra columns before the residual base")
        return VideoSeries(self.name, np.concatenate([self.y, values], 1), self.u, self.transfer,
                           self.q_transfer, self.pendant, self.split, self.cycle, dict(self.phys),
                           list(self.cols) + list(names))

    @classmethod
    def from_frames(cls, name: str, df: pd.DataFrame, controls: Dict[str, float],
                    control_names: Sequence[str], split: np.ndarray, phys: Dict[str, float],
                    pendant_if_gap_unknown: bool = False,
                    pendant_from_mask: bool = False) -> "VideoSeries":
        """Which frames count as a pendant droplet (the only ones the physics losses see):

        pendant_from_mask = True (tables with method = "label_masks"): the masks are drawn from
            the wire tip up to the moment the droplet touches the pool, so a frame with a valid
            mask of area > 0 IS a pendant droplet. gap_mm / pool_line are not needed.
        otherwise: gap_mm > 0; where the gap is NaN (no pool line) `pendant_if_gap_unknown`
            decides. The safe default is False: no physics on frames of unknown state, because
            the mass balance is wrong while a liquid bridge drains into the pool.
        """
        n = len(df)
        valid = (df["valid"].to_numpy(float) > 0) if "valid" in df else np.ones(n, bool)
        if pendant_from_mask:
            pendant = np.nan_to_num(df["area_mm2"].to_numpy(float)) > 0
        else:
            gap = df["gap_mm"].to_numpy(float)
            pendant = np.where(np.isnan(gap), pendant_if_gap_unknown, gap > 0)
        pendant = pendant & valid

        def ctrl(c):
            v = pd.to_numeric(controls.get(c, np.nan), errors="coerce")
            return float(v) if np.isfinite(v) else np.nan
        u = np.tile([ctrl(c) for c in control_names], (n, 1))
        y = df[STATE_COLS].to_numpy(float)
        y[np.ix_(~valid, [STATE_COLS.index(c) for c in MASK_DERIVED])] = np.nan
        return cls(name, y, u, df["transfer"].to_numpy(int),
                   df["q_transfer_mm3"].to_numpy(float), pendant.astype(bool),
                   np.asarray(split), df["cycle"].to_numpy(int), phys)


class Scaler:
    """Per-column standardisation with training-set statistics (NaN-aware)."""

    def __init__(self, mean=None, std=None):
        self.mean, self.std = mean, std

    def fit(self, arrays: List[np.ndarray]) -> "Scaler":
        x = np.concatenate(arrays, 0)
        with warnings.catch_warnings():     # all-NaN column (gap without a pool line, empty control)
            warnings.simplefilter("ignore", RuntimeWarning)
            m = np.nanmean(x, 0)
            s = np.nanstd(x, 0)
        self.mean = np.nan_to_num(m)
        self.std = np.where(np.isfinite(s) & (s > 1e-8), s, 1.0)
        return self

    def transform(self, x):
        return (x - self.mean) / self.std

    def inverse(self, x, cols=None):
        if cols is None:
            return x * self.std + self.mean
        return x * self.std[cols] + self.mean[cols]

    def state_dict(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_state(cls, d):
        return cls(np.asarray(d["mean"]), np.asarray(d["std"]))


def _future_any(flags: np.ndarray, h: int) -> np.ndarray:
    """out[t] = any(flags[t+1 : t+h+1]) (h = 0 -> flags[t])."""
    if h == 0:
        return flags.astype(bool)
    c = np.concatenate([[0], np.cumsum(flags.astype(int))])
    n = len(flags)
    hi = np.minimum(np.arange(n) + h + 1, n)
    return (c[hi] - c[np.arange(n) + 1]) > 0


def _future_sum(x: np.ndarray, h: int) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(x)])
    n = len(x)
    hi = np.minimum(np.arange(n) + h + 1, n)
    return c[hi] - c[np.arange(n) + 1]


def _all_true_ahead(flags: np.ndarray, h: int) -> np.ndarray:
    """out[t] = all(flags[t : t+h+1]) and t+h < n."""
    n = len(flags)
    bad = np.concatenate([[0], np.cumsum(~flags.astype(bool))])
    t = np.arange(n)
    hi = np.minimum(t + h + 1, n)
    return ((bad[hi] - bad[t]) == 0) & (t + h < n)


def time_to_next(flags: np.ndarray):
    """Frames from t to the next transfer strictly after t; censored if none follows."""
    n = len(flags)
    nxt = np.full(n, -1)
    last = -1
    for t in range(n - 1, -1, -1):
        nxt[t] = last
        if flags[t]:
            last = t
    cens = nxt < 0
    ttt = np.where(cens, n - 1 - np.arange(n), nxt - np.arange(n)).astype(float)
    return ttt, cens


def model_inputs(v: VideoSeries, ys: Scaler, opts: Optional[Dict] = None,
                 input_cols: Optional[Sequence[str]] = None) -> np.ndarray:
    """Standardised model input of every frame (NaN = missing): the raw descriptors, or their
    CAUSAL k-frame mean (options smooth_frames = k). `input_cols` (rollout models): every other
    column is dropped (NaN)."""
    k = (opts or {}).get("smooth_frames", 1) or 1
    skip = [v.cols.index("transfer")] if "transfer" in v.cols else []
    xin = causal_smooth(v.y, k, skip) if k > 1 else v.y
    xz = ys.transform(xin)
    if input_cols is not None:
        xz = np.where(np.array([c in input_cols for c in v.cols])[None], xz, np.nan)
    return xz


def target_series(v: VideoSeries, ys: Scaler, opts: Optional[Dict] = None) -> np.ndarray:
    """Standardised target series: raw, or the SYMMETRIC k-frame mean (smooth_frames = k)."""
    k = (opts or {}).get("smooth_frames", 1) or 1
    skip = [v.cols.index("transfer")] if "transfer" in v.cols else []
    return ys.transform(centered_smooth(v.y, k, skip) if k > 1 else v.y)


def series_arrays(v: VideoSeries, ys: Scaler, us: Scaler, H: Sequence[int], tmask: np.ndarray,
                  opts: Optional[Dict] = None, input_cols: Optional[Sequence[str]] = None
                  ) -> Dict[str, np.ndarray]:
    """Every per-frame array a training sample is cut from.

    Default options: x = standardised y, fut[t, j] = x[t + h_j] -- the plain window forecast.
    target_mode delta: fut[t, j] = target[t + h_j] - x[t] (needs a measured x[t]).
    forecast_mode rollout: the target series IS the input series (one-frame-ahead delta of the
    model input, so the median can be fed back)."""
    opts = opts or {}
    n, D = v.y.shape
    xz = model_inputs(v, ys, opts, input_cols)
    if opts.get("forecast_mode", "direct") == "rollout":
        tz = xz
    elif (opts.get("smooth_frames", 1) or 1) > 1:
        tz = target_series(v, ys, opts)
    else:
        tz = xz
    fut = np.full((n, len(H), D), np.nan)
    for j, h in enumerate(H):
        fut[: n - h, j] = tz[h:]
    if opts.get("target_mode", "absolute") == "delta":
        fut = fut - xz[:, None, :]
    if v.base is not None:                     # residual mode: target = y(t + h) - base[t, h]
        if v.base.shape != fut.shape or not np.isfinite(v.base).all():
            raise ValueError(f"{v.name}: base {v.base.shape} must be finite, shape {fut.shape}")
        fut = fut - v.base
    ttt, cens = time_to_next(v.transfer)
    return {
        "x": np.nan_to_num(xz).astype(np.float32),
        "xmask": np.isfinite(xz).astype(np.float32),
        "u": control_features(v.u, us),
        "fut": np.nan_to_num(fut).astype(np.float32),
        "fut_mask": np.isfinite(fut).astype(np.float32) * tmask,
        "ttt": np.log1p(ttt).astype(np.float32),
        "cens": cens.astype(np.float32),
        "det": np.stack([_future_any(v.transfer, h) for h in H], 1).astype(np.float32),
        "Qh": np.stack([_future_sum(v.q_transfer, h) for h in H], 1).astype(np.float32),
        "pend_h": np.stack([_all_true_ahead(v.pendant, h) for h in H], 1).astype(np.float32),
        "pendant": v.pendant.astype(np.float32),
        "split": v.split,
    }


ITEM_KEYS = ("x", "xmask", "u", "fut", "fut_mask", "ttt", "cens", "det", "Qh", "pend_h", "pendant")
PHYS_KEYS = ("vw_mm_s", "dw_mm", "rho", "sigma", "fps")


class WindowDataset(torch.utils.data.Dataset):
    def __init__(self, videos: List[VideoSeries], split: int, y_scaler: Scaler,
                 u_scaler: Scaler, history: int, horizons: Sequence[int],
                 supervised_steps: int, hop: int, target_cols: Optional[Sequence[str]] = None,
                 opts: Optional[Dict] = None, weights: Optional[np.ndarray] = None,
                 input_cols: Optional[Sequence[str]] = None):
        """All lengths in frames. `hop` = distance between the starts of two windows.
        `target_cols` (default TARGET_COLS): the descriptors that are forecast targets.
        `opts` (features.options), `weights` (per-column loss weight, replaces the 0/1 target
        mask) and `input_cols` are the optional transforms; None = the plain forecast."""
        self.L, self.H = history, list(horizons)
        cols = videos[0].cols
        self.target_mask = (np.asarray(weights, np.float32) if weights is not None
                            else target_mask(target_cols, cols))
        self.sup = supervised_steps
        self.ys, self.us = y_scaler, u_scaler
        self.opts, self.input_cols = opts, input_cols
        self.videos = videos
        self.pre = [self._precompute(v) for v in videos]
        self.index = []
        for vi, v in enumerate(videos):
            n = len(v.y)
            for s in range(0, n - history + 1, hop):
                steps = np.arange(s + history - supervised_steps, s + history)
                if np.any(v.split[steps] == split):
                    self.index.append((vi, s))
        self.split = split

    def _precompute(self, v: VideoSeries) -> Dict[str, np.ndarray]:
        return series_arrays(v, self.ys, self.us, self.H, self.target_mask, self.opts,
                             self.input_cols)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        vi, s = self.index[i]
        p, v = self.pre[vi], self.videos[vi]
        sl = slice(s, s + self.L)
        loss_mask = np.zeros(self.L, np.float32)
        loss_mask[-self.sup:] = 1.0
        loss_mask *= (p["split"][sl] == self.split)
        item = {k: torch.from_numpy(np.ascontiguousarray(p[k][sl])) for k in ITEM_KEYS}
        item["loss_mask"] = torch.from_numpy(loss_mask)
        for k in PHYS_KEYS:
            item[k] = torch.tensor(float(v.phys.get(k, np.nan)), dtype=torch.float32)
        item["video"], item["start"] = vi, s
        return item


class CycleDataset(torch.utils.data.Dataset):
    """sequence_mode cycle: one sample = one whole table (one cycle) from frame 0 to its end.

    The loss is applied on every frame t >= `min_step` whose split label is the dataset's split.
    Samples of different lengths are padded by `pad_collate` (padded steps: loss_mask = 0); the
    models are causal, so the padding after the end never reaches a real step."""

    def __init__(self, videos: List[VideoSeries], split: int, y_scaler: Scaler, u_scaler: Scaler,
                 horizons: Sequence[int], weights: np.ndarray, opts: Dict, min_step: int = 20,
                 input_cols: Optional[Sequence[str]] = None):
        self.H, self.target_mask = list(horizons), np.asarray(weights, np.float32)
        self.videos, self.split, self.min_step = videos, split, min_step
        self.pre = [series_arrays(v, y_scaler, u_scaler, self.H, self.target_mask, opts, input_cols)
                    for v in videos]
        self.index = [vi for vi, v in enumerate(videos)
                      if np.any(v.split[min_step:] == split)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        vi = self.index[i]
        p, v = self.pre[vi], self.videos[vi]
        n = len(v.y)
        loss_mask = ((np.arange(n) >= self.min_step) & (p["split"] == self.split)).astype(np.float32)
        item = {k: torch.from_numpy(np.ascontiguousarray(p[k])) for k in ITEM_KEYS}
        item["loss_mask"] = torch.from_numpy(loss_mask)
        for k in PHYS_KEYS:
            item[k] = torch.tensor(float(v.phys.get(k, np.nan)), dtype=torch.float32)
        item["video"], item["start"], item["length"] = vi, 0, n
        return item


def pad_collate(batch):
    """Stack samples of different lengths: zero padding at the end (loss_mask 0 there)."""
    L = max(int(b["x"].shape[0]) for b in batch)
    out = {}
    for k in batch[0]:
        v = [b[k] for b in batch]
        if torch.is_tensor(v[0]) and v[0].dim() >= 1:
            pad = lambda t: torch.cat([t, t.new_zeros((L - t.shape[0],) + tuple(t.shape[1:]))], 0)
            out[k] = torch.stack([pad(t) for t in v])
        elif torch.is_tensor(v[0]):
            out[k] = torch.stack(v)
        else:
            out[k] = torch.tensor(v)
    return out
