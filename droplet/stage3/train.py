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
from .dataset import (STATE_COLS, TARGET_COLS, CycleDataset, Scaler, VideoSeries, WindowDataset,
                      active_target_cols, control_features, model_inputs, pad_collate, target_mask)
from .features import model_horizons, options, shape_cols, smooth_shift, target_weights
from .losses import PhysicsLoss, data_loss, pinball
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


def forecast_targets(videos, mcfg) -> List[str]:
    """Target columns: model.targets (or the measured TARGET_COLS), plus the shape
    coefficients (auxiliary targets) when model.shape_latent = K > 0."""
    o = options(mcfg)
    t = active_target_cols(videos, o["targets"])
    if o["targets"] and len(t) < len(o["targets"]):
        raise ValueError(f"model.targets {o['targets']}: not measured / not in the table: "
                         f"{sorted(set(o['targets']) - set(t))}")
    k = o["shape_latent"]
    if k:
        miss = [c for c in shape_cols(k) if c not in videos[0].cols]
        if miss:
            raise ValueError(f"model.shape_latent = {k} but the series have no columns {miss} "
                             "(scripts/run_ablation.py adds them from the SDF PCA)")
        t = t + shape_cols(k)
    return t


def dataset_options(videos, mcfg, target_cols):
    """(opts, weights, input_cols) for the datasets; (None, None, None) = the plain forecast."""
    o = options(mcfg)
    if all(o[k] == v for k, v in (("target_mode", "absolute"), ("smooth_frames", 1),
                                  ("shape_latent", 0), ("forecast_mode", "direct"),
                                  ("sequence_mode", "window"))) and not o["targets"]:
        return None, None, None
    w = target_weights(videos[0].cols, target_cols, o["shape_latent"], o["shape_weight"])
    inp = list(target_cols) if o["forecast_mode"] == "rollout" else None
    return o, w, inp


def make_datasets(videos, ys, us, mcfg, splits=(0, 1, 2), target_cols=None):
    opts, w, inp = dataset_options(videos, mcfg, target_cols if target_cols is not None
                                   else active_target_cols(videos))
    if opts is not None and opts["sequence_mode"] == "cycle":
        return {s: CycleDataset(videos, s, ys, us, model_horizons(mcfg), w, opts,
                                opts["min_loss_step"], inp) for s in splits}
    kw = dict(history=mcfg["history"], horizons=mcfg["horizons_frames"],
              supervised_steps=mcfg["supervised_steps"], hop=mcfg["window_hop"],
              target_cols=target_cols)
    if opts is not None:
        kw.update(opts=opts, weights=w, input_cols=inp)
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


def unroll_loss(model, b, out, mcfg, weights: torch.Tensor) -> torch.Tensor:
    """forecast_mode rollout: from every `unroll_every`-th frame t (>= min_loss_step) run the
    model `unroll_steps` frames on its own median (x_hat(t+1) = x(t) + median delta, fed back
    through step()) and apply the quantile loss to every fed-back step:
    quantiles of x(t+k+1) = x_hat(t+k) + delta quantiles, against the measured x(t+k+1).
    The recurrent state at t comes from the teacher-forced pass (`out` with states)."""
    o = options(mcfg)
    lm = b["loss_mask"]
    B, L = lm.shape
    K, dev = o["unroll_steps"], lm.device
    ts = torch.arange(o["min_loss_step"], max(L - K, 0), o["unroll_every"], device=dev)
    if K < 2 or len(ts) == 0:
        return lm.new_zeros(())
    bb = torch.arange(B, device=dev).repeat_interleave(len(ts))
    tt = ts.repeat(B)
    ok = torch.stack([lm[bb, tt + k] for k in range(K + 1)], 1).min(1).values > 0
    bb, tt = bb[ok], tt[ok]
    if len(bb) == 0:
        return lm.new_zeros(())
    mid = out["q"].shape[-1] // 2
    col = (weights > 0).float()
    caches = model.caches_at(out["states"], bb, tt)
    cur = b["x"][bb, tt] + out["q"][bb, tt, 0, :, mid] * col          # x_hat(t+1)
    xm = col.expand_as(cur)
    losses = []
    for k in range(1, K):
        step_out, caches = model.step(cur, xm, b["u"][bb, tt + k], caches)
        q = step_out["q"][:, 0, 0]                                      # (M, D, Q) delta quantiles
        tgt = b["x"][bb, tt + k + 1]
        m = b["xmask"][bb, tt + k + 1] * weights * lm[bb, tt + k + 1][:, None]
        losses.append(pinball(cur.unsqueeze(-1) + q, tgt, m, mcfg["quantiles"]))
        cur = cur + q[..., mid] * col
    return torch.stack(losses).mean()


def _step_losses(model, b, mcfg, phys: Optional[PhysicsLoss], use_physics: bool,
                 weights: Optional[torch.Tensor] = None):
    b = _to(b, _device(model))
    sigma = options(mcfg)["input_noise"]
    if sigma > 0 and model.training:          # model.input_noise: training batches only
        b = {**b, "x": b["x"] + sigma * torch.randn_like(b["x"]) * b["xmask"]}
    rollout_mode = weights is not None and options(mcfg)["forecast_mode"] == "rollout"
    if rollout_mode:
        out = model(b["x"], b["xmask"], b["u"], return_states=True)
    else:
        out = model(b["x"], b["xmask"], b["u"])
    L = data_loss(out, b, mcfg["quantiles"])
    lam = mcfg["lambdas"]
    if rollout_mode:
        L["unroll"] = unroll_loss(model, b, out, mcfg, weights.to(b["x"].device))
        L["data"] = L["data"] + L["unroll"]
    total = lam[0] * L["data"]
    if use_physics and phys is not None:
        L["mass"] = phys.mass(out, b)
        L["detach"] = phys.detach(out, b)
        total = total + lam[1] * L["mass"] + lam[2] * L["detach"]
    L["total"] = total
    return out, L


def _train_fixed_steps(kind, model, dl, opt, steps, mcfg, phys, use_physics, wts_t, log, monitor,
                       ckpt, ys, us, targets, videos) -> List[Dict]:
    """`steps` optimiser steps, cosine learning rate to 0 at the last step; weights of the last
    step saved to `ckpt`. History: mean training losses of every log_every steps, monitor rows."""
    import math
    every = int(mcfg.get("log_every", 50))
    mon_at = set(int(x) for x in (mcfg.get("monitor_steps") or []))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1.0 + math.cos(math.pi * min(s, steps) / steps)))
    history, agg, n_agg, step, t0 = [], {}, 0, 0, time.time()
    cuda = next(model.parameters()).is_cuda
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    sync = (lambda: torch.cuda.synchronize()) if cuda else (lambda: None)
    step_times, t_first, t_prev = [], None, None
    model.train()
    while step < steps:
        for b in dl:                                    # a new shuffle every pass
            if t_first is None:
                sync()
                t_first = t_prev = time.perf_counter()
            acc = int(mcfg.get("grad_accum") or 1)       # >1: same batch in `acc` micro-batches (GPU memory)
            opt.zero_grad()
            if acc > 1:
                n = len(next(iter(b.values())))
                parts = [{k: v[i::acc] for k, v in b.items()} for i in range(acc)]
                L = {}
                for pb in parts:
                    _, Lp = _step_losses(model, pb, mcfg, phys, use_physics, wts_t)
                    w = len(next(iter(pb.values()))) / n
                    (Lp["total"] * w).backward()
                    for k, v in Lp.items():
                        L[k] = L.get(k, 0.0) + float(v) * w
            else:
                _, L = _step_losses(model, b, mcfg, phys, use_physics, wts_t)
                L["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if mcfg.get("time_steps", True):
                sync()
                t_now = time.perf_counter()
                step_times.append(t_now - t_prev)          # includes the batch fetch of this step
                t_prev = t_now
            for k, v in L.items():
                agg[k] = agg.get(k, 0.0) + float(v)
            n_agg += 1
            if step % every == 0 or step == steps:
                row = {"step": step, "lr": opt.param_groups[0]["lr"],
                       **{f"train_{k}": v / n_agg for k, v in agg.items()}}
                history.append(row)
                log(f"[{kind}] step {step:4d} train {row['train_total']:.4f} lr {row['lr']:.2e} "
                    f"{time.time() - t0:.1f}s")
                agg, n_agg = {}, 0
            if step in mon_at and monitor is not None:
                m = monitor(model, step)
                model.train()
                history.append({"step": step, "monitor": m})
            if step >= steps:
                break
    sync()
    st = np.asarray(step_times[100:] if len(step_times) > 100 else step_times)
    model._train_stats = {
        "train_seconds": (time.perf_counter() - t_first) if t_first is not None else float("nan"),
        "s_per_step_median": float(np.median(st)) if len(st) else float("nan"),
        "peak_mem_MB": (torch.cuda.max_memory_allocated() / 2 ** 20) if cuda else float("nan"),
        "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
        "final_train_loss": next((r["train_total"] for r in reversed(history) if "train_total" in r), float("nan")),
        "steps": step}
    torch.save({"kind": kind, "state_dict": model.state_dict(), "mcfg": mcfg,
                "y_scaler": ys.state_dict(), "u_scaler": us.state_dict(),
                "cols": list(videos[0].cols), "target_cols": targets, "step": step}, ckpt)
    return history


def train_model(kind: str, videos: List[VideoSeries], mcfg: Dict, seed: int, out_dir,
                use_physics: Optional[bool] = None, log: Callable = print,
                max_epochs: Optional[int] = None, device: Optional[str] = None,
                scalers: Optional[tuple] = None, monitor: Optional[Callable] = None) -> Dict:
    """Train one model with one seed; early stopping on the validation data loss.
    model.fixed_steps = N (default off): instead, exactly N optimiser steps (batches drawn from
    reshuffled passes over the training windows), learning rate cosine-annealed from model.lr to
    0 at step N, NO early stopping and no checkpoint selection: the weights of step N are kept.
    The training loss is logged every model.log_every steps (default 50); `monitor(model, step)`
    is called at the steps of model.monitor_steps (its return value goes into the history; it
    must not be used to select anything).
    `device`: "cpu", "cuda", ... (default: cuda when available).
    `scalers` (y_scaler, u_scaler): prepared once on the training split (scripts/run_ablation.py);
    default: fitted here on the training frames.
    The model options of features.py (all off by default) are read from `mcfg`."""
    dev = pick_device(device)
    opts = options(mcfg)
    if opts["forecast_mode"] == "rollout" and kind != "ssm":
        raise ValueError("forecast_mode rollout needs the recurrent step() of the SSM (kind 'ssm')")
    if opts["sequence_mode"] == "cycle" and kind == "pinn":
        raise ValueError("sequence_mode cycle is not implemented for the PINN reference")
    torch.manual_seed(seed)
    np.random.seed(seed)
    use_physics = (kind in ("ssm", "pinn")) if use_physics is None else use_physics
    if use_physics:
        check_physics_inputs(videos)
    pend = float(np.mean(np.concatenate([v.pendant for v in videos])))
    if use_physics and pend == 0.0:
        log(f"[{kind}] WARNING: physics is on but no frame is marked pendant (segmenter table "
            "without `pool_line`: the gap is unknown) -> L_mass and L_detach are masked out everywhere")
    targets = forecast_targets(videos, mcfg)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ys, us = scalers if scalers is not None else fit_scalers(videos)
    ds = make_datasets(videos, ys, us, mcfg, target_cols=targets)
    if len(ds[TRAIN]) == 0:
        raise RuntimeError("no training windows (videos shorter than the history window?)")
    dsopts, wts, _ = dataset_options(videos, mcfg, targets)
    wts_t = torch.as_tensor(wts) if wts is not None else None
    if opts["sequence_mode"] == "cycle":
        bs, coll = opts["cycle_batch_size"], pad_collate
    else:
        bs, coll = mcfg["batch_size"], _collate
    dl = torch.utils.data.DataLoader(ds[TRAIN], batch_size=bs, shuffle=True,
                                     collate_fn=coll, drop_last=False)
    dlv = torch.utils.data.DataLoader(ds[VAL], batch_size=bs, collate_fn=coll)
    n_cols = len(videos[0].cols)
    model = build_model(kind, n_cols, 2 * videos[0].u.shape[1], mcfg).to(dev)   # value + flag
    cols = {c: i for i, c in enumerate(videos[0].cols)}
    phys = PhysicsLoss(ys.mean, ys.std, cols, mcfg["horizons_frames"], mcfg.get("kappa", 1.5),
                       mcfg.get("mass_only_when_pendant", True),
                       mcfg.get("detach_only_when_pendant", True),
                       mcfg.get("mass_min_horizon_frames", 30),
                       mcfg.get("detach_max_horizon_frames", 1)) if use_physics else None
    opt = torch.optim.AdamW(model.parameters(), lr=mcfg["lr"], weight_decay=mcfg.get("weight_decay", 0.01))
    epochs = max_epochs or mcfg["max_epochs"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, bad, history = np.inf, 0, []
    val_empty = len(ds[VAL]) == 0
    if val_empty and not int(mcfg.get("fixed_steps") or 0):
        log(f"[{kind}] WARNING: the validation split is EMPTY -> no early stopping on held-out "
            "data; the checkpoint is selected on the TRAINING data loss (val_empty = true in the "
            "result file). Do not read the selected epoch as validated.")
    ckpt = out_dir / f"{kind}_seed{seed}.pt"
    log(f"[{kind}] params={n_params(model):,} train windows={len(ds[TRAIN])} "
        f"val windows={len(ds[VAL])} device={dev} physics={use_physics} pendant frames={100 * pend:.1f} % "
        f"targets={targets}")
    fixed = int(mcfg.get("fixed_steps") or 0)
    if fixed:
        history = _train_fixed_steps(kind, model, dl, opt, fixed, mcfg, phys, use_physics, wts_t, log,
                                     monitor, ckpt, ys, us, targets, videos)
        epochs, best = 0, float("nan")                    # the epoch loop below is skipped
        if len(ds[VAL]):                                  # held-out loss of the last-step weights (reported, not used here)
            model._val_loss_last = float(evaluate_loss(model, dlv, mcfg, phys, use_physics, wts_t)["data"])
    for ep in range(epochs):
        model.train()
        t0, agg = time.time(), {}
        for b in dl:
            _, L = _step_losses(model, b, mcfg, phys, use_physics, wts_t)
            opt.zero_grad()
            L["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            for k, v in L.items():
                agg[k] = agg.get(k, 0.0) + float(v) / len(dl)
        sched.step()
        val = evaluate_loss(model, dlv, mcfg, phys, use_physics, wts_t) if len(ds[VAL]) else {"data": np.nan}
        history.append({"epoch": ep, **{f"train_{k}": v for k, v in agg.items()},
                        **{f"val_{k}": v for k, v in val.items()}})
        log(f"[{kind}] ep {ep:3d} train {agg['total']:.4f} (data {agg['data']:.4f}"
            + (f", mass {agg['mass']:.4f}, detach {agg['detach']:.4f}" if 'mass' in agg else "")
            + f") val data {val['data']:.4f}  {time.time() - t0:.1f}s")
        score = val["data"] if np.isfinite(val["data"]) else agg["data"]
        if score < best - 1e-5:
            best, bad = score, 0
            torch.save({"kind": kind, "state_dict": model.state_dict(), "mcfg": mcfg,
                        "y_scaler": ys.state_dict(), "u_scaler": us.state_dict(),
                        "cols": list(videos[0].cols), "target_cols": targets}, ckpt)
        else:
            bad += 1
            if bad >= mcfg.get("patience", 15):
                break
    state = torch.load(ckpt, map_location=dev)
    model.load_state_dict(state["state_dict"])
    result = {"kind": kind, "seed": seed, "best_val": best,
              "val_loss_last": getattr(model, "_val_loss_last", float("nan")),
              "train_stats": getattr(model, "_train_stats", None),
              "epochs": (fixed * 1.0 / max(len(dl), 1)) if fixed else len(history),
              "physics": bool(use_physics), "pendant_frac": pend, "target_cols": targets,
              "val_empty": bool(val_empty),
              "checkpoint_selected_on": ("last step (fixed_steps, no selection)" if fixed else
                                         "train data loss" if val_empty else "val data loss"),
              "fixed_steps": fixed, "batches_per_epoch": len(dl),
              "device": str(dev),
              "windows": {"train": len(ds[TRAIN]), "val": len(ds[VAL]), "test": len(ds[2])},
              "tables": {name: sorted({v.name for v in videos if (v.split == k).any()})
                         for name, k in (("train", 0), ("val", 1), ("test", 2))},
              "frames": {name: int(sum((v.split == k).sum() for v in videos))
                         for name, k in (("train", 0), ("val", 1), ("test", 2), ("purged", -1))},
              "history_frames": mcfg["history"], "horizons_frames": list(mcfg["horizons_frames"]),
              "options": {k: v for k, v in opts.items()
                          if isinstance(v, (int, float, str, bool, list, tuple, type(None)))},
              "params": n_params(model),
              "checkpoint": str(ckpt), "history": history}
    return {"model": model, "scalers": (ys, us), "datasets": ds, "result": result}


@torch.no_grad()
def evaluate_loss(model, dl, mcfg, phys, use_physics, weights=None) -> Dict[str, float]:
    model.eval()
    agg, n = {}, 0
    for b in dl:
        _, L = _step_losses(model, b, mcfg, phys, use_physics, weights)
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


def _inverse_cols(ys: Scaler, z: np.ndarray, cols_idx) -> np.ndarray:
    """Standardised values (..., len(cols_idx)) -> physical units of those columns."""
    return z * ys.std[cols_idx] + ys.mean[cols_idx]


@torch.no_grad()
def forecast_origins(model, v: VideoSeries, ys: Scaler, us: Scaler, mcfg: Dict,
                     horizons: Sequence[int], cols: Sequence[str], history: Optional[int] = None,
                     chunk: int = 128, recurrent: bool = False) -> np.ndarray:
    """Forecast made at EVERY frame t of one series with the frames 0 .. t only.

    Returns (n, len(horizons), len(cols), Q) in physical units: the quantiles of y(t + h) for
    the columns `cols`; NaN where t + h is past the end or the forecast cannot be made.
      sequence_mode window: the model sees the last `history` frames (fewer at the start)
      sequence_mode cycle, direct: step() from frame 0 (recurrent, every frame once)
      recurrent = True (window-trained SSM): step() from frame 0, i.e. the full history
      forecast_mode rollout: step() from frame 0; from every t the model runs on its own median
        (no quantiles: Q entries 0 and -1 are NaN). With causal k-frame inputs the fed-back value
        x_hat(t + h + s), s = (k - 1) // 2, is the forecast of y(t + h) (a causal k-mean at
        t + s equals the centred k-mean at t)."""
    o = options(mcfg)
    model.eval()
    dev = _device(model)
    n = len(v.y)
    ci = [v.cols.index(c) for c in cols]
    t_cols = forecast_targets([v], mcfg) if o["targets"] or o["shape_latent"] else None
    inp = list(t_cols) if (o["forecast_mode"] == "rollout" and t_cols) else None
    xz = model_inputs(v, ys, o, inp)
    x = torch.from_numpy(np.nan_to_num(xz).astype(np.float32)).to(dev)
    xm = torch.from_numpy(np.isfinite(xz).astype(np.float32)).to(dev)
    u = torch.from_numpy(control_features(v.u, us)).to(dev)
    Q = len(mcfg["quantiles"])
    out = np.full((n, len(horizons), len(cols), Q), np.nan)
    mh = model_horizons(mcfg)
    delta = o["target_mode"] == "delta"

    if o["forecast_mode"] == "rollout":
        s = smooth_shift(mcfg)
        steps = max(horizons) + s
        med = _rollout_medians(model, x, xm, u, steps, t_cols, v.cols)     # (n, steps, D) z
        for j, h in enumerate(horizons):
            k = h + s                                                     # x_hat(t + k)
            if k < 1:
                continue
            ok = np.arange(n) + h < n
            z = med[:, k - 1][:, ci]
            out[ok, j, :, Q // 2] = _inverse_cols(ys, z[ok], ci)
        return out

    if o["sequence_mode"] == "cycle" or recurrent:
        caches = model.init_cache(1, dev)
        qs = []
        for t in range(n):
            st, caches = model.step(x[t][None], xm[t][None], u[t][None], caches)
            qs.append(st["q"][0, 0].cpu().numpy())
        qz = np.stack(qs)                                               # (n, H, D, Q)
    else:
        L = history or mcfg["history"]
        qz = np.full((n, len(mh), len(v.cols), Q), np.nan, np.float32)
        first = min(n, L)
        qz[:first] = model(x[None, :first], xm[None, :first], u[None, :first])["q"][0].cpu().numpy()
        ends = np.arange(L, n)                                          # windows [t-L+1, t]
        for i in range(0, len(ends), chunk):
            e = ends[i:i + chunk]
            idx = torch.as_tensor(e[:, None] - L + 1 + np.arange(L)[None, :], device=dev)
            qz[e] = model(x[idx], xm[idx], u[idx])["q"][:, -1].cpu().numpy()
    base = getattr(v, "base", None)
    for j, h in enumerate(horizons):
        if h not in mh:
            raise ValueError(f"horizon {h} is not a head of the model ({mh})")
        z = qz[:, mh.index(h)][:, ci]                                   # (n, C, Q)
        if base is not None:                                            # residual mode: + base
            z = z + base[:, mh.index(h)][:, ci][..., None]
        if delta:
            z = z + xz[:, ci][..., None]                                # NaN where x(t) is missing
        ok = np.arange(n) + h < n
        out[ok, j] = _inverse_cols(ys, z[ok], np.asarray(ci)[:, None])
    return out


@torch.no_grad()
def _rollout_medians(model, x, xm, u, steps: int, in_cols, cols) -> np.ndarray:
    """(n, steps, D) standardised: x_hat(t + 1 .. t + steps) from every origin t, the model run
    on its own median. The recurrent state at t is the one of step() from frame 0."""
    n, dev = x.shape[0], x.device
    col = torch.as_tensor([1.0 if c in in_cols else 0.0 for c in cols], device=dev)
    caches = model.init_cache(1, dev)
    hist, meds = [], []
    for t in range(n):
        st, caches = model.step(x[t][None], xm[t][None], u[t][None], caches)
        meds.append(st["q"][0, 0, 0, :, st["q"].shape[-1] // 2])
        hist.append([(h.clone(), i.clone()) for h, i in caches])
    cache = [(torch.cat([hist[t][l][0] for t in range(n)]), torch.cat([hist[t][l][1] for t in range(n)]))
             for l in range(len(caches))]
    cur = x + torch.stack(meds) * col                                    # x_hat(t + 1)
    res = [cur]
    for k in range(1, steps):
        uu = u[torch.clamp(torch.arange(n, device=dev) + k, max=n - 1)]
        st, cache = model.step(cur, col.expand_as(cur), uu, cache)
        cur = cur + st["q"][:, 0, 0, :, st["q"].shape[-1] // 2] * col
        res.append(cur)
    return torch.stack(res, 1).cpu().numpy()


@torch.no_grad()
def free_rollout(model, v: VideoSeries, ys: Scaler, us: Scaler, mcfg: Dict, origin: int,
                 cols: Sequence[str]) -> np.ndarray:
    """rollout models: forecast of frames origin+1 .. n-1 from frame `origin` (frames 0 .. origin
    seen), the model run on its own median to the end of the cycle. (n, len(cols)) physical units,
    NaN up to `origin`."""
    o = options(mcfg)
    model.eval()
    dev = _device(model)
    n, s = len(v.y), smooth_shift(mcfg)
    t_cols = forecast_targets([v], mcfg)
    xz = model_inputs(v, ys, o, t_cols)
    x = torch.from_numpy(np.nan_to_num(xz).astype(np.float32)).to(dev)
    xm = torch.from_numpy(np.isfinite(xz).astype(np.float32)).to(dev)
    u = torch.from_numpy(control_features(v.u, us)).to(dev)
    col = torch.as_tensor([1.0 if c in t_cols else 0.0 for c in v.cols], device=dev)
    caches = model.init_cache(1, dev)
    for t in range(origin + 1):
        st, caches = model.step(x[t][None], xm[t][None], u[t][None], caches)
    mid = st["q"].shape[-1] // 2
    cur = x[origin][None] + st["q"][:, 0, 0, :, mid] * col
    traj = [cur]
    for k in range(1, n - 1 - origin + s):
        st, caches = model.step(cur, col[None], u[min(origin + k, n - 1)][None], caches)
        cur = cur + st["q"][:, 0, 0, :, mid] * col
        traj.append(cur)
    z = torch.cat(traj).cpu().numpy()                                     # x_hat(origin+1 ..)
    ci = [v.cols.index(c) for c in cols]
    out = np.full((n, len(cols)), np.nan)
    f = np.arange(origin + 1, n)                                          # frame f <- x_hat(f + s)
    out[f] = _inverse_cols(ys, z[f - origin - 1 + s][:, ci], ci)
    return out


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
