"""Training, evaluation and autoregressive rollouts for the Stage III models."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

from ..validation import metrics as M
from ..validation.splits import TRAIN, VAL
from .dataset import (STATE_COLS, TARGET_COLS, Scaler, VideoSeries, WindowDataset,
                      active_target_cols, control_features, target_mask)
from .losses import PhysicsLoss, data_loss
from .model import build_model, n_params

# descriptors scored by nRMSE = the ones trained on (continuous physical state)
SCORED = TARGET_COLS
PHYS_REQUIRED = ("mm_per_px", "vw_mm_s", "dw_mm", "rho", "sigma", "fps")


def check_physics_inputs(videos: Sequence[VideoSeries]) -> None:
    """Refuse to enable the physics losses on data they cannot be evaluated on.

    An uncalibrated descriptor table keeps PIXELS in the *_mm / *_mm3 columns (descriptors.py),
    so L_mass would compare px^3 with the fed volume in mm^3 and L_detach would use px as mm --
    silently. Missing feed rate / wire diameter would silently mask the loss to zero.
    """
    bad = {}
    for v in videos:
        miss = [k for k in PHYS_REQUIRED if not np.isfinite(float(v.phys.get(k, np.nan)))]
        if miss:
            bad[v.name] = miss
    if bad:
        raise ValueError(
            "physics losses need calibrated descriptors (mm) and the process parameters, but "
            f"these are missing/NaN: {bad}. mm_per_px comes from wire_diameter_mm in "
            "data/conditions.csv at extraction time (re-run scripts/01_extract.py after filling "
            "it in); vw_mm_s / dw_mm come from wire_feed_mm_s / wire_diameter_mm. "
            "Or train data-only with use_physics=False (scripts/03_train.py --no-physics).")


def fit_scalers(videos: Sequence[VideoSeries]):
    ys = Scaler().fit([v.y[v.split == TRAIN] for v in videos])
    us = Scaler().fit([v.u[v.split == TRAIN] for v in videos])
    return ys, us


def make_datasets(videos, ys, us, mcfg, splits=(0, 1, 2), target_cols=None):
    kw = dict(history=mcfg["history"], horizons=mcfg["horizons_frames"],
              supervised_steps=mcfg["supervised_steps"], hop=mcfg["window_hop"],
              target_cols=target_cols)
    return {s: WindowDataset(videos, s, ys, us, **kw) for s in splits}


def _collate(batch):
    out = {}
    for k in batch[0]:
        v = [b[k] for b in batch]
        out[k] = torch.stack(v) if torch.is_tensor(v[0]) else torch.tensor(v)
    return out


def pick_device(device: Optional[str] = None) -> torch.device:
    """None / "auto" -> cuda when there is one, otherwise cpu."""
    if device in (None, "auto"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def _device(model) -> torch.device:
    """Device of the model's parameters (cpu for a module without parameters)."""
    return next((p.device for p in model.parameters()), torch.device("cpu"))


def _to(b, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in b.items()}


def _step_losses(model, b, mcfg, phys: Optional[PhysicsLoss], use_physics: bool):
    b = _to(b, _device(model))
    out = model(b["x"], b["xmask"], b["u"])
    L = data_loss(out, b, mcfg["quantiles"])
    lam = mcfg["lambdas"]
    total = lam[0] * L["data"]
    if use_physics and phys is not None:
        L["mass"] = phys.mass(out, b)
        L["detach"] = phys.detach(out, b)
        total = total + lam[1] * L["mass"] + lam[2] * L["detach"]
    L["total"] = total
    return out, L


def train_model(kind: str, videos: List[VideoSeries], mcfg: Dict, seed: int, out_dir,
                use_physics: Optional[bool] = None, log: Callable = print,
                max_epochs: Optional[int] = None, device: Optional[str] = None) -> Dict:
    """Train one model with one seed; early stopping on the validation data loss.
    `device`: "cpu", "cuda", ... (default: cuda when available)."""
    dev = pick_device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    use_physics = (kind in ("ssm", "pinn")) if use_physics is None else use_physics
    if use_physics:
        check_physics_inputs(videos)
    pend = float(np.mean(np.concatenate([v.pendant for v in videos])))
    if use_physics and pend == 0.0:
        log(f"[{kind}] WARNING: physics is on but no frame is marked pendant (segmenter table "
            "without `pool_line`: the gap is unknown) -> L_mass and L_detach are masked out everywhere")
    targets = active_target_cols(videos)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ys, us = fit_scalers(videos)
    ds = make_datasets(videos, ys, us, mcfg, target_cols=targets)
    if len(ds[TRAIN]) == 0:
        raise RuntimeError("no training windows (videos shorter than the history window?)")
    dl = torch.utils.data.DataLoader(ds[TRAIN], batch_size=mcfg["batch_size"], shuffle=True,
                                     collate_fn=_collate, drop_last=False)
    dlv = torch.utils.data.DataLoader(ds[VAL], batch_size=mcfg["batch_size"], collate_fn=_collate)
    model = build_model(kind, len(STATE_COLS), 2 * videos[0].u.shape[1], mcfg).to(dev)   # value + flag
    cols = {c: i for i, c in enumerate(STATE_COLS)}
    phys = PhysicsLoss(ys.mean, ys.std, cols, mcfg["horizons_frames"], mcfg.get("kappa", 1.5),
                       mcfg.get("mass_only_when_pendant", True),
                       mcfg.get("detach_only_when_pendant", True),
                       mcfg.get("mass_min_horizon_frames", 30),
                       mcfg.get("detach_max_horizon_frames", 1))
    opt = torch.optim.AdamW(model.parameters(), lr=mcfg["lr"], weight_decay=mcfg.get("weight_decay", 0.01))
    epochs = max_epochs or mcfg["max_epochs"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, bad, history = np.inf, 0, []
    val_empty = len(ds[VAL]) == 0
    if val_empty:
        log(f"[{kind}] WARNING: the validation split is EMPTY -> no early stopping on held-out "
            "data; the checkpoint is selected on the TRAINING data loss (val_empty = true in the "
            "result file). Do not read the selected epoch as validated.")
    ckpt = out_dir / f"{kind}_seed{seed}.pt"
    log(f"[{kind}] params={n_params(model):,} train windows={len(ds[TRAIN])} "
        f"val windows={len(ds[VAL])} device={dev} physics={use_physics} pendant frames={100 * pend:.1f} % "
        f"targets={targets}")
    for ep in range(epochs):
        model.train()
        t0, agg = time.time(), {}
        for b in dl:
            _, L = _step_losses(model, b, mcfg, phys, use_physics)
            opt.zero_grad()
            L["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            for k, v in L.items():
                agg[k] = agg.get(k, 0.0) + float(v) / len(dl)
        sched.step()
        val = evaluate_loss(model, dlv, mcfg, phys, use_physics) if len(ds[VAL]) else {"data": np.nan}
        history.append({"epoch": ep, **{f"train_{k}": v for k, v in agg.items()},
                        **{f"val_{k}": v for k, v in val.items()}})
        log(f"[{kind}] ep {ep:3d} train {agg['total']:.4f} (data {agg['data']:.4f}"
            + (f", mass {agg['mass']:.4f}, detach {agg['detach']:.4f}" if 'mass' in agg else "")
            + f") val data {val['data']:.4f}  {time.time() - t0:.1f}s")
        score = val["data"] if np.isfinite(val["data"]) else agg["data"]
        if score < best - 1e-5:
            best, bad = score, 0
            torch.save({"kind": kind, "state_dict": model.state_dict(), "mcfg": mcfg,
                        "y_scaler": ys.state_dict(), "u_scaler": us.state_dict()}, ckpt)
        else:
            bad += 1
            if bad >= mcfg.get("patience", 15):
                break
    state = torch.load(ckpt, map_location=dev)
    model.load_state_dict(state["state_dict"])
    result = {"kind": kind, "seed": seed, "best_val": best, "epochs": len(history),
              "physics": bool(use_physics), "pendant_frac": pend, "target_cols": targets,
              "val_empty": bool(val_empty),
              "checkpoint_selected_on": "train data loss" if val_empty else "val data loss",
              "device": str(dev),
              "windows": {"train": len(ds[TRAIN]), "val": len(ds[VAL]), "test": len(ds[2])},
              "tables": {name: sorted({v.name for v in videos if (v.split == k).any()})
                         for name, k in (("train", 0), ("val", 1), ("test", 2))},
              "frames": {name: int(sum((v.split == k).sum() for v in videos))
                         for name, k in (("train", 0), ("val", 1), ("test", 2), ("purged", -1))},
              "history_frames": mcfg["history"], "horizons_frames": list(mcfg["horizons_frames"]),
              "checkpoint": str(ckpt), "history": history}
    return {"model": model, "scalers": (ys, us), "datasets": ds, "result": result}


@torch.no_grad()
def evaluate_loss(model, dl, mcfg, phys, use_physics) -> Dict[str, float]:
    model.eval()
    agg, n = {}, 0
    for b in dl:
        _, L = _step_losses(model, b, mcfg, phys, use_physics)
        for k, v in L.items():
            agg[k] = agg.get(k, 0.0) + float(v)
        n += 1
    return {k: v / max(n, 1) for k, v in agg.items()}


@torch.no_grad()
def predict_frames(model, ds: WindowDataset) -> Dict:
    """Per-frame predictions at supervised steps (one prediction per frame: longest history)."""
    model.eval()
    dev = _device(model)
    keep = {}
    for i in range(len(ds)):
        b = _collate([ds[i]])
        out = model(b["x"].to(dev), b["xmask"].to(dev), b["u"].to(dev))
        out = {k: v.cpu() for k, v in out.items()}
        steps = torch.nonzero(b["loss_mask"][0] > 0).flatten().tolist()
        for t in steps:
            key = (int(b["video"][0]), int(b["start"][0]) + t)
            keep[key] = {k: (out[k][0, t].numpy(), b[k2][0, t].numpy())
                         for k, k2 in (("q", "fut"), ("ttt", "ttt"), ("det", "det"))}
            keep[key]["fut_mask"] = b["fut_mask"][0, t].numpy()
            keep[key]["cens"] = float(b["cens"][0, t])
            # the measured state at the frame the forecast is made at = the "hold" forecast
            keep[key]["now"] = (b["x"][0, t].numpy(), b["xmask"][0, t].numpy())
    return keep


def hold_scores(med: np.ndarray, fut: np.ndarray, fm: np.ndarray, now: np.ndarray,
                now_mask: np.ndarray, horizons: Sequence[int], groups: Optional[Dict] = None) -> Dict:
    """Skill against the hold forecast y(t + h) = y(t), in standardised units.

    med / fut / fm (N, H, D): median forecast, target, target mask (already restricted to the
    scored columns); now / now_mask (N, D): the measured state at the forecast frame.
    For every horizon h > 0: rmse_h, rmse_hold_h, skill_h (validation.metrics.hold_skill), over
    the entries nrmse_h scores that also have a measured y(t).
    `groups` {label: boolean index over N} adds the same numbers per group (per test cycle)."""
    out, rows = {}, {g: {} for g in (groups or {})}
    for j, h in enumerate(horizons):
        if h <= 0:
            continue                       # the nowcast has no hold reference (hold = target)
        m = (fm[:, j] > 0) & (now_mask > 0)
        hold = np.broadcast_to(now, fut[:, j].shape)
        s = M.hold_skill(med[:, j], hold, fut[:, j], m)
        out[f"rmse_h{h}"], out[f"rmse_hold_h{h}"], out[f"skill_h{h}"] = s["rmse"], s["rmse_hold"], s["skill"]
        out[f"n_scored_h{h}"] = s["n"]
        for g, i in (groups or {}).items():
            sg = M.hold_skill(med[i, j], hold[i], fut[i, j], m[i])
            rows[g].update({f"rmse_h{h}": sg["rmse"], f"rmse_hold_h{h}": sg["rmse_hold"],
                            f"skill_h{h}": sg["skill"], f"n_scored_h{h}": sg["n"]})
    if groups is not None:
        out["groups"] = rows
    return out


def score(model, ds: WindowDataset, ys: Scaler, mcfg: Dict) -> Dict:
    preds = predict_frames(model, ds)
    if not preds:
        return {}
    H = mcfg["horizons_frames"]
    sc = [STATE_COLS.index(c) for c in SCORED]
    keys = sorted(preds)
    q = np.stack([preds[k]["q"][0] for k in keys])                 # (N, H, D, Q)
    fut = np.stack([preds[k]["q"][1] for k in keys])               # (N, H, D)
    fm = np.stack([preds[k]["fut_mask"] for k in keys])
    med = q[..., q.shape[-1] // 2]
    res = {"n_frames": len(keys),
           "scored_cols": [c for c, k in zip(STATE_COLS, ds.target_mask) if k > 0]}
    for j, h in enumerate(H):
        p = ys.inverse(med[:, j])[:, sc]
        y = ys.inverse(fut[:, j])[:, sc]
        res[f"nrmse_h{h}"] = M.nrmse(p, y, fm[:, j][:, sc])["nrmse"]
        cover = ((ys.inverse(q[:, j, :, 0])[:, sc] <= y) & (y <= ys.inverse(q[:, j, :, -1])[:, sc]))
        m = fm[:, j][:, sc] > 0
        res[f"coverage80_h{h}"] = float(cover[m].mean()) if m.any() else np.nan
    tp = np.expm1(np.array([preds[k]["ttt"][0] for k in keys]))
    tt = np.expm1(np.array([preds[k]["ttt"][1] for k in keys]))
    cens = np.array([preds[k]["cens"] for k in keys])
    res["transfer_time"] = M.transfer_time_error(tp, tt, cens)
    # per test cycle -> 95 % bootstrap intervals (Section 7: intervals over test cycles)
    cyc = np.array([ds.videos[v].cycle[f] + 10_000 * v for v, f in keys])
    j30 = next((j for j, h in enumerate(H) if h > 1), len(H) - 1)   # first real forecast horizon
    err = (ys.inverse(med[:, j30]) - ys.inverse(fut[:, j30]))[:, sc] / ys.std[sc]
    m30 = fm[:, j30][:, sc] > 0
    per_cycle_rmse, per_cycle_tte = [], []
    for c in np.unique(cyc):
        i = cyc == c
        if m30[i].any():
            per_cycle_rmse.append(np.sqrt(np.mean(err[i][m30[i]] ** 2)))
        ok = i & (cens < 0.5)
        if ok.any():
            per_cycle_tte.append(np.median(np.abs(tp[ok] - tt[ok])))
    # hold reference y(t + h) = y(t): overall, per descriptor, per test cycle and per test table
    now = np.stack([preds[k]["now"][0] for k in keys])[:, sc]
    now_mask = np.stack([preds[k]["now"][1] for k in keys])[:, sc]
    vid = np.array([v for v, _ in keys])
    cyc_of = np.array([ds.videos[v].cycle[f] for v, f in keys])
    by_cycle = {(ds.videos[v].name, int(c)): (vid == v) & (cyc_of == c)
                for v, c in sorted({(int(a), int(b)) for a, b in zip(vid, cyc_of)})}
    by_table = {ds.videos[v].name: vid == v for v in sorted(set(vid.tolist()))}
    hs = hold_scores(med[:, :, sc], fut[:, :, sc], fm[:, :, sc], now, now_mask, H, by_cycle)
    per_cycle = hs.pop("groups")
    res.update(hs)
    res["per_cycle"] = [{"video": v, "cycle": c, "frames": int(i.sum()), **per_cycle[(v, c)]}
                        for (v, c), i in by_cycle.items()]
    per_table = hold_scores(med[:, :, sc], fut[:, :, sc], fm[:, :, sc], now, now_mask, H, by_table)["groups"]
    res["per_table"] = [{"video": v, "frames": int(i.sum()), **per_table[v]} for v, i in by_table.items()]
    res["skill_per_descriptor"] = {
        SCORED[d]: {f"h{h}": M.hold_skill(med[:, j, sc[d]], now[:, d], fut[:, j, sc[d]],
                                         (fm[:, j, sc[d]] > 0) & (now_mask[:, d] > 0))["skill"]
                    for j, h in enumerate(H) if h > 0}
        for d in range(len(sc)) if ds.target_mask[sc[d]] > 0}
    res["hold_note"] = ("skill_h = 1 - rmse_h / rmse_hold_h; hold forecast y(t+h) = y(t); "
                        "standardised units (training-set scaler), pooled over the scored columns")
    res["cycles"] = len(np.unique(cyc))
    res[f"ci_rmse_std_h{H[j30]}"] = M.bootstrap_ci(np.asarray(per_cycle_rmse))
    res["ci_transfer_time_frames"] = M.bootstrap_ci(np.asarray(per_cycle_tte), np.median)
    return res


@torch.no_grad()
def rollout(model, video: VideoSeries, start: int, n_steps: int, ys: Scaler, us: Scaler,
            history: int, one_step_index: int = 1, target_cols=None) -> np.ndarray:
    """Autoregressive rollout from frame `start` using the h=1 median as the next input.

    Only the target columns (`target_cols`, default TARGET_COLS) are forecast, so the fed-back frames carry the predicted physical state and
    the input-only columns (transfer, plume, confidence, glare) are marked missing (mask 0).
    The control input is the recorded u for the frames of the input window; past the end of the
    recording the last value is held.
    Returns predicted raw descriptors for frames start .. start+n_steps-1, shape (n_steps, D);
    input-only columns are NaN.
    """
    if not history <= start <= len(video.y):
        raise ValueError(f"start={start} must lie in [history={history}, {len(video.y)}]")
    model.eval()
    z = ys.transform(video.y[start - history:start])
    x = np.nan_to_num(z).astype(np.float32)
    xm = np.isfinite(z).astype(np.float32)
    u = control_features(video.u, us)
    tmask = target_mask(target_cols)
    colmask = xm[-1] * tmask
    preds = []
    for k in range(n_steps):
        t = start + k                                              # frame being predicted
        uu = u[np.clip(np.arange(t - history, t), 0, len(u) - 1)]  # frames t-history .. t-1
        dev = _device(model)
        out = model(torch.from_numpy(x[None]).to(dev), torch.from_numpy(xm[None]).to(dev),
                    torch.from_numpy(uu[None]).to(dev))
        q = out["q"][0, -1, one_step_index].cpu()                  # (D, Q)
        nxt = q[:, q.shape[-1] // 2].numpy() * colmask
        preds.append(np.where(tmask > 0, nxt, np.nan))
        x = np.concatenate([x[1:], nxt[None]], 0)
        xm = np.concatenate([xm[1:], colmask[None]], 0)
    return ys.inverse(np.stack(preds))


def save_json(obj, path):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=conv)
