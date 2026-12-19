"""Experiment wave on the 12 cycles (config `experiments:`): many SSM variants, 28 GPU queues.

Every experiment uses the training rule of learning_curve.variants.<base_variant> (800 fixed
steps, cosine lr, last weights; ridge penalty by leaving one training cycle out) and the draws of
the learning curve at k = 9 (all 9 pool cycles train), unless its protocol says otherwise:

    protocol folds              the 4 folds of learning_curve.folds (3 test cycles each)
    protocol leave_one_current  test = every cycle of one current, train = the other cycles
    protocol random_blocks      every cycle cut into blocks of `block` frames, a random
                                `test_frac` of the blocks is test (seed = draw), the rest trains
                                (the random sample split of Liang et al. 2026; leaks by design)

Experiment keys (all optional):
    model:          overrides of the `model:` section (on top of the base variant's)
    ablation_step:  V1 .. V5: the `model:` overrides of that ablation step (and its bases)
    ridge_N:        history of the ridge (default learning_curve.ridge_N)
    mode: residual  the SSM learns y - ridge: forecast = ridge + SSM. On every training cycle the
                    ridge offset is OUT OF FOLD (ridge fitted on the other training cycles), on the
                    test cycles the ridge of all training cycles; where the ridge cannot forecast
                    (t < N - 1) the offset is the last value y(t).
    probe: [...]    inference-only diagnostics of the trained model (run_probes):
                    delta_channels  delta per layer x channel for every frame + A_log (probe_<tag>.npz)
                    memory          input-gradient sensitivity S(k), k = 0..149, h = 20
                    recurrent       recurrent step() forecasts (full history and reset at t-149)
    robust: true    also save detachment logits / time-to-transfer (aux_<tag>.npz) and, for every
                    sigma of `noise_test`, forecasts from noisy test inputs (*_n<sigma>.npz);
                    noise_by_cycle: true = independent noise seed per (cycle, draw)

    python scripts/run_experiments.py plan --out /kaggle/working/exp        # all jobs, 28 queues
    CUDA_VISIBLE_DEVICES=0 python scripts/run_experiments.py worker --queue 2 --out ...
Outputs (per job, in --out):
    predictions_<exp>_<fold>_<r>_<ssm|ridge|hold>.npz   flat raw predictions (learning_curve.flatten)
        + field is_test (bool per entry): the origin frame t is a test frame (all True except
          random_blocks, where test and training blocks share a cycle)
    runs/<exp>_<fold>_<r>/done.json | failed.json
"""
import argparse
import importlib
import json
import os
import time
import zlib
import traceback
from pathlib import Path

import _common  # noqa: F401
import numpy as np

from droplet.config import load_config
from droplet.stage3 import learning_curve as LC
from droplet.stage3.baselines import RidgeBank, hold_forecast
from droplet.stage3.dataset import TARGET_COLS, active_target_cols, model_inputs
from droplet.stage3.features import merge_model_cfg, model_horizons, shape_cols, shape_pcs_from_sdf

T3 = importlib.import_module("03_train")
RLC = importlib.import_module("run_learning_curve")


# ------------------------------------------------------------------------------- config
def exp_cfg(cfg):
    ex = dict(cfg["experiments"])
    lc = RLC.lc_cfg(cfg, ex["base_variant"])
    return ex, lc


def exp_model_cfg(cfg, lc, e):
    """`model:` + ablation step overrides + base variant (fixed steps) + experiment overrides."""
    if e.get("ablation_step"):
        step = importlib.import_module("run_ablation").step_cfg(cfg, e["ablation_step"])
    else:
        step = cfg["model"]
    return merge_model_cfg(step, lc.get("model") or {}, e.get("model") or {})


def folds_of(e, ex, lc, cond):
    p = e.get("protocol", "folds")
    if p == "folds":
        return [str(f) for f in sorted(lc["folds"])]
    if p == "leave_one_current":
        return [f"{c:g}" for c in sorted({float(x) for x in cond["current_A"]})]
    if p == "random_blocks":
        return ["all"]
    if p == "leave_one_cycle":                       # LOCO: 12 folds, fold = cycle name
        return sorted(cond.index.str.replace("pk12_", "", regex=False))
    if p == "leave_one_recording":                   # LORO: 4 folds, fold = recording 1..4
        return sorted({str(recording_of(s)) for s in cond.index})
    raise SystemExit(f"unknown protocol {p!r}")


RECORDINGS = {"A130": 1, "A180": 2, "H2": 3, "A230N": 4}


def recording_of(stem):
    """Recording of a cycle: 1 = A130_C0..C2, 2 = A180_C0..C3, 3 = H2_C1..C3 (second 180 A
    recording), 4 = A230N_C1..C2."""
    return RECORDINGS[str(stem).replace("pk12_", "").rsplit("_C", 1)[0]]


def job_list(cfg, ex, lc, cond):
    jobs = []
    for name, e in ex["list"].items():
        for f in folds_of(e, ex, lc, cond):
            for r in ex["draws"]:
                est = float(ex["est_minutes"].get(name, ex["est_minutes"]["default"]))
                jobs.append({"exp": name, "fold": f, "r": int(r), "est_min": est})
    return jobs


def tag(job):
    return f"{job['exp']}_{job['fold']}_{job['r']}"


def plan_queues(jobs, n):
    """Longest first, each to the queue with the least work."""
    jobs = sorted(jobs, key=lambda j: (-j["est_min"], j["exp"], j["fold"], j["r"]))
    queues, load = [[] for _ in range(n)], [0.0] * n
    for j in jobs:
        q = int(np.argmin(load))
        queues[q].append(j)
        load[q] += j["est_min"]
    return queues, load


def plan(cfg, args):
    ex, lc = exp_cfg(cfg)
    cond, _ = T3.load_real(cfg)
    jobs = job_list(cfg, ex, lc, cond)
    if args.only:                                    # a follow-up wave: only these experiments
        keep = set(args.only.split(","))
        assert keep <= set(ex["list"]), f"unknown experiments {keep - set(ex['list'])}"
        jobs = [j for j in jobs if j["exp"] in keep]
    queues, load = plan_queues(jobs, args.n_queues or int(ex["n_queues"]))
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    json.dump({"queues": queues, "est_minutes": load, "n_jobs": len(jobs)},
              open(root / "queues.json", "w"), indent=1)
    print(f"{len(jobs)} jobs in {len(queues)} queues; estimated minutes per queue: "
          f"min {min(load):.0f}, max {max(load):.0f}")
    for q, jl in enumerate(queues):
        print(f"queue {q:2d} ~{load[q]:5.0f} min: " + ", ".join(map(tag, jl)))


# ------------------------------------------------------------------------------- splits
def build_run(cfg, ex, lc, e, job, cond, tables):
    """(videos, train stems, test stems) of one job."""
    p = e.get("protocol", "folds")
    if p == "folds":
        split = LC.run_split(lc["folds"], int(job["fold"]), job["r"], int(e.get("k", ex["k"])),
                             bool(e.get("validation", False)))   # True: 1 training cycle held out (VAL)
    elif p == "leave_one_cycle":
        split = {s: (LC.TEST if s == "pk12_" + str(job["fold"]) else LC.TRAIN) for s in tables}
    elif p == "leave_one_recording":
        split = {s: (LC.TEST if recording_of(s) == int(job["fold"]) else LC.TRAIN) for s in tables}
    elif p == "leave_one_current":
        c = float(job["fold"])
        split = {s: (LC.TEST if float(cond.loc[s, "current_A"]) == c else LC.TRAIN) for s in tables}
    else:                                                            # random_blocks
        split = {s: LC.TRAIN for s in tables}
    stems = sorted(split)
    vids = T3.build_videos(cond.loc[stems], {s: tables[s] for s in stems}, cfg, split, quiet=True)
    if p == "random_blocks":
        rng = np.random.default_rng(int(job["r"]))
        B, frac = int(e.get("block", 50)), float(e.get("test_frac", 0.3))
        for v in vids:
            nb = int(np.ceil(len(v.y) / B))
            lab = np.where(rng.random(nb) < frac, LC.TEST, LC.TRAIN)
            v.split = np.repeat(lab, B)[:len(v.y)]
        test = stems                                                 # every cycle has test blocks
    else:
        test = sorted(s for s, v in split.items() if v == LC.TEST)
    train = sorted(v.name for v in vids if (v.split == LC.TRAIN).any())
    return vids, train, test


def add_shape_pcs(vids, train, k, npz):
    """K PCA coefficients of the aligned SDF, PCA fitted on the training cycles of this run."""
    z = np.load(npz, allow_pickle=False)
    names, cyc = [str(s) for s in z["names"]], z["cyc"]
    sdf = {"pk12_" + n: z["sdf_lr"][cyc == ci].astype(np.float32).reshape(int((cyc == ci).sum()), -1)
           for ci, n in enumerate(names)}
    pcs, _ = shape_pcs_from_sdf(sdf, train, k)
    cols = shape_cols(k)
    out = []
    for v in vids:
        if len(pcs[v.name]) != len(v.y):
            raise RuntimeError(f"{v.name}: {len(pcs[v.name])} SDF frames, {len(v.y)} table rows")
        out.append(v.with_columns(cols, pcs[v.name]))
    return out


# ------------------------------------------------------------------------------- residual
def ridge_base(vids, ys, bank_args, fit_full, mh):
    """Offsets (n, len(mh), D) standardised for every video: out-of-fold ridge on training
    cycles, the ridge of all training cycles elsewhere, y(t) where the ridge has no forecast."""
    N, H, Q, inputs, alphas = bank_args
    train = [v for v in vids if (v.split == LC.TRAIN).any()]
    names = {v.name for v in train}
    out = {}
    for v in vids:
        if v.name in names:
            others = [w for w in train if w.name != v.name]
            bank = RidgeBank(N, H, Q, inputs, {"smooth_frames": 1}, alphas).fit_cv(others, ys)
        else:
            bank = fit_full
        pr = bank.predict(v, ys)                                       # (n, len(H), len(Q)) raw
        xz = model_inputs(v, ys)
        base = np.repeat(np.nan_to_num(xz)[:, None, :], len(mh), 1)    # default: y(t)
        for j, h in enumerate(H):
            if h not in mh:
                continue
            for qi, q in enumerate(Q):
                c = v.cols.index(q)
                z = (pr[:, j, qi] - ys.mean[c]) / ys.std[c]
                ok = np.isfinite(z)
                base[ok, mh.index(h), c] = z[ok]
        out[v.name] = base.astype(np.float32)
    return out


# ------------------------------------------------------------------------------- step sizes
def step_sizes(model, v, ys, us, mcfg):
    """Selective step size delta of every SSM layer on one whole cycle: the mean over channels
    per frame (n, n_layers), with the transfer flags. delta depends on the frame and the short
    causal convolution only, not on the state, so one pass over the cycle gives the delta of
    every forecast window. Large delta = the state forgets its past faster."""
    import torch
    from droplet.stage3.dataset import control_features
    from droplet.stage3.features import options
    dev = next(model.parameters()).device
    xz = model_inputs(v, ys, options(mcfg))
    x = torch.from_numpy(np.nan_to_num(xz).astype(np.float32))[None].to(dev)
    xm = torch.from_numpy(np.isfinite(xz).astype(np.float32))[None].to(dev)
    u = torch.from_numpy(control_features(v.u, us))[None].to(dev)
    rec, undo = [], []
    for blk in model.blocks:
        mx = blk.mixer
        orig = mx._delta_BC
        def hook(xx, u_dt, _o=orig):
            d, B, C = _o(xx, u_dt)
            rec.append(d.mean(-1)[0].detach().float().cpu().numpy())
            return d, B, C
        mx._delta_BC = hook
        undo.append((mx, orig))
    model.eval()
    with torch.no_grad():
        model(x, xm, u, return_states=True)
    for mx, orig in undo:
        mx._delta_BC = orig
    return {"delta": np.stack(rec, 1), "transfer": np.asarray(v.transfer, np.float32)}


# ------------------------------------------------------------------------------- robust extras
def aux_outputs(model, v, ys, us, mcfg, L, chunk=128):
    """Detachment logits (n, model horizons) and time-to-transfer forecast (n,) at every origin
    t, window mode: the model sees frames t-L+1 .. t only (as forecast_origins)."""
    import torch
    from droplet.stage3.dataset import control_features
    from droplet.stage3.features import options
    dev = next(model.parameters()).device
    xz = model_inputs(v, ys, options(mcfg))
    x = torch.from_numpy(np.nan_to_num(xz).astype(np.float32)).to(dev)
    xm = torch.from_numpy(np.isfinite(xz).astype(np.float32)).to(dev)
    u = torch.from_numpy(control_features(v.u, us)).to(dev)
    n = len(v.y)
    det, ttt = None, np.full(n, np.nan, np.float32)
    model.eval()
    with torch.no_grad():
        first = min(n, L)
        o = model(x[None, :first], xm[None, :first], u[None, :first])
        det = np.full((n, o["det"].shape[-1]), np.nan, np.float32)
        det[:first], ttt[:first] = o["det"][0].cpu().numpy(), o["ttt"][0].cpu().numpy()
        ends = np.arange(L, n)
        for i in range(0, len(ends), chunk):
            e = ends[i:i + chunk]
            idx = torch.as_tensor(e[:, None] - L + 1 + np.arange(L)[None, :], device=dev)
            o = model(x[idx], xm[idx], u[idx])
            det[e], ttt[e] = o["det"][:, -1].cpu().numpy(), o["ttt"][:, -1].cpu().numpy()
    return det, ttt


def robust_extras(e, job, root, model, by, test, series, bank, ys, us, mcfg, H, Q, log):
    """experiment key `robust: true`:
    aux_<tag>.npz       per test cycle: det logits, ttt forecast (log1p frames), transfer flags
    predictions_<tag>_<ssm|ridge|hold>_n<sigma>.npz   forecasts from inputs with Gaussian noise
        of sigma x (training std) added to every descriptor of the test cycles (seed fixed per
        draw); the scored targets stay clean."""
    import dataclasses
    from droplet.stage3.features import model_horizons
    from droplet.stage3.train import forecast_origins
    L = int(mcfg["history"])
    try:
        aux = {}
        for s in test:
            det, ttt = aux_outputs(model, by[s], ys, us, mcfg, L)
            aux.update({f"{s}__det": det, f"{s}__ttt": ttt,
                        f"{s}__transfer": np.asarray(by[s].transfer, np.float32),
                        f"{s}__split": np.asarray(by[s].split)})
        np.savez_compressed(Path(root) / f"aux_{tag(job)}.npz", horizons=np.asarray(model_horizons(mcfg)), **aux)
    except Exception as err:
        log(f"aux outputs not recorded: {err!r}")
    for sig in e.get("noise_test", []):
        rng = np.random.default_rng(1000 + int(job["r"]))
        noisy = {}
        for s in test:
            v = by[s]
            if e.get("noise_by_cycle"):                      # own realisation per (cycle, draw), same for every sigma / model
                rng = np.random.default_rng([1000 + int(job["r"]), zlib.crc32(s.encode())])
            sd = np.asarray(ys.std, float)[:v.y.shape[1]]
            noisy[s] = dataclasses.replace(v, y=v.y + float(sig) * sd * rng.standard_normal(v.y.shape))
        preds = {"ssm": {s: forecast_origins(model, noisy[s], ys, us, mcfg, H, Q) for s in test},
                 "ridge": {s: bank.predict(noisy[s], ys) for s in test},
                 "hold": {s: hold_forecast(noisy[s], H, Q) for s in test}}
        for m, p in preds.items():
            a = LC.flatten(test, series, p, H, Q)
            is_test = np.array([by[c].split[t] == LC.TEST for c, t in zip(a["cycle"], a["frame"])])
            np.savez_compressed(Path(root) / f"predictions_{tag(job)}_{m}_n{sig}.npz", **a, is_test=is_test)
        log(f"test-time noise sigma={sig}: done")


# ------------------------------------------------------------------------------- probes
def run_probes(probes, job, root, model, by, test, ys, us, mcfg, H, Q, log):
    """Inference-only diagnostics of a trained model (experiment key `probe`). Writes
    probe_<tag>.npz / probe_<tag>.json; returns extra forecasts {name: {stem: array}}."""
    import torch
    from droplet.stage3.dataset import control_features
    from droplet.stage3.features import model_horizons, options
    from droplet.stage3.train import forecast_origins
    dev = next(model.parameters()).device
    mh, L = model_horizons(mcfg), int(mcfg["history"])
    nq = len(mcfg["quantiles"])
    is_ssm = hasattr(model, "blocks")
    arrays, info, extra = {}, {"probes": list(probes)}, {}
    model.eval()

    def tensors(v):
        xz = model_inputs(v, ys, options(mcfg))
        return (torch.from_numpy(np.nan_to_num(xz).astype(np.float32)).to(dev),
                torch.from_numpy(np.isfinite(xz).astype(np.float32)).to(dev),
                torch.from_numpy(control_features(v.u, us)).to(dev))

    if "delta_channels" in probes and is_ssm:
        t0 = time.time()
        for s in test:
            x, xm, u = tensors(by[s])
            rec, undo = [], []
            for blk in model.blocks:
                mx = blk.mixer
                orig = mx._delta_BC

                def hook(xx, u_dt, _o=orig):
                    d, B, C = _o(xx, u_dt)
                    rec.append(d[0].detach().float().cpu().numpy())
                    return d, B, C
                mx._delta_BC = hook
                undo.append((mx, orig))
            try:
                with torch.no_grad():
                    model(x[None], xm[None], u[None], return_states=True)
            finally:
                for mx, orig in undo:
                    mx._delta_BC = orig
            arrays[f"{s}__delta"] = np.stack(rec, 1).astype(np.float16)        # (n, layers, ED)
            arrays[f"{s}__transfer"] = np.asarray(by[s].transfer, np.float32)
        for i, blk in enumerate(model.blocks):
            arrays[f"A_log_{i}"] = blk.mixer.A_log.detach().float().cpu().numpy()   # (ED, N)
        info["delta_seconds"] = time.time() - t0

    if "memory" in probes and 20 in mh:
        t0 = time.time()
        hi = mh.index(20)
        tcols = [by[test[0]].cols.index(q) for q in Q]
        comps = ["total"] + (["ssm"] if getattr(model, "lin", None) is not None else [])
        sens = {c: [] for c in comps}
        for s in test:
            x, xm, u = tensors(by[s])
            for t in range(L - 1, len(x), 5):
                sl = slice(t - L + 1, t + 1)
                for c in comps:
                    lin = getattr(model, "lin", None)
                    if c == "ssm":
                        model.lin = None
                    try:
                        with torch.enable_grad():
                            xw = x[sl][None].clone().requires_grad_(True)
                            o = model(xw, xm[sl][None], u[sl][None])["q"][0, -1, hi][tcols, nq // 2]
                            g2 = torch.zeros(L, device=dev)
                            for j in range(len(tcols)):
                                g, = torch.autograd.grad(o[j], xw, retain_graph=j < len(tcols) - 1)
                                g2 += (g[0] ** 2).sum(-1)
                    finally:
                        if c == "ssm":
                            model.lin = lin
                    sens[c].append(torch.flip(g2.sqrt(), [0]).cpu().numpy())     # k = 0 is frame t
        for c, v in sens.items():
            arrays[f"memory_{c}"] = np.stack(v)                                 # (origins, L)
        if getattr(model, "lin", None) is not None:
            W = model.lin.W.detach().float().cpu().numpy()                      # (D, N, H)
            arrays["memory_linear"] = np.sqrt((W[tcols, :, hi] ** 2).sum(0))   # (N,)
        info["memory_seconds"] = time.time() - t0

    if "recurrent" in probes and is_ssm:
        t0 = time.time()
        extra["ssmrec"] = {s: forecast_origins(model, by[s], ys, us, mcfg, H, Q, recurrent=True) for s in test}
        info["recurrent_full_seconds"] = time.time() - t0
        diffs, n_chk = [], 0
        with torch.no_grad():
            for s in test:
                x, xm, u = tensors(by[s])
                for t in range(L - 1, len(x), 25):
                    c = model.init_cache(1, dev)
                    for k in range(t - L + 1, t + 1):
                        st, c = model.step(x[k][None], xm[k][None], u[k][None], c)
                    qr = st["q"][0, 0]
                    qw = model(x[None, t - L + 1:t + 1], xm[None, t - L + 1:t + 1], u[None, t - L + 1:t + 1])["q"][0, -1]
                    diffs.append(float((qr - qw).abs().max()))
                    n_chk += 1
        info.update({"recurrent_reset_maxabs_z": max(diffs) if diffs else None,
                     "recurrent_reset_meanabs_z": float(np.mean(diffs)) if diffs else None,
                     "recurrent_reset_origins": n_chk})
        log(f"recurrent (reset at t-{L - 1}) vs window: max |diff| {info['recurrent_reset_maxabs_z']} (z units)")
    if arrays:
        np.savez_compressed(Path(root) / f"probe_{tag(job)}.npz", **arrays)
    json.dump(info, open(Path(root) / f"probe_{tag(job)}.json", "w"), indent=1, default=str)
    return extra


# ------------------------------------------------------------------------------- one job
def run_job(cfg, ex, lc, job, d, root, log, npz):
    import torch
    from droplet.stage3.train import fit_scalers, forecast_origins, train_model
    e = ex["list"][job["exp"]]
    Q, H = lc["quantities"], lc["horizons"]
    cond, tables = T3.load_real(cfg)
    mcfg = exp_model_cfg(cfg, lc, e)
    vids, train, test = build_run(cfg, ex, lc, e, job, cond, tables)
    k_shape = int(mcfg.get("shape_latent") or 0)
    if k_shape:
        vids = add_shape_pcs(vids, train, k_shape, npz)
    ys, us = fit_scalers(vids)                                        # training frames only
    by = {v.name: v for v in vids}
    series = {s: by[s].y[:, [by[s].cols.index(q) for q in Q]] for s in test}

    t0 = time.time()
    N = int(e.get("ridge_N", lc["ridge_N"]))
    inputs = active_target_cols(vids, TARGET_COLS)
    alphas = RLC.ridge_alphas(lc)
    bank = RidgeBank(N, H, Q, inputs, {"smooth_frames": 1}, alphas).fit_cv(vids, ys)
    preds = {"ridge": {s: bank.predict(by[s], ys) for s in test},
             "hold": {s: hold_forecast(by[s], H, Q) for s in test}}
    if e.get("mode") == "residual":
        mh = model_horizons(mcfg)
        bases = ridge_base(vids, ys, (N, H, Q, inputs, alphas), bank, mh)
        for v in vids:
            v.base = bases[v.name]
    ridge_sec = time.time() - t0
    log(f"ridge N={N}: {ridge_sec:.0f} s" + (" (+ out-of-fold residual offsets)" if e.get("mode") == "residual" else ""))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t1 = time.time()
    r = train_model(e.get("kind", "ssm"), vids, mcfg, job["r"], d, use_physics=False, log=log,
                    device=dev, scalers=(ys, us))
    preds["ssm"] = {s: forecast_origins(r["model"], by[s], ys, us, mcfg, H, Q) for s in test}
    ssm_sec = time.time() - t1
    m = r["model"]
    if hasattr(m, "blocks") and getattr(m, "lin", None) is None and not mcfg.get("shape_latent"):
        try:                                         # diagnostics only: never fail the job
            np.savez_compressed(Path(root) / f"delta_{tag(job)}.npz",
                                **{f"{s}__{k}": a for s in test
                                   for k, a in step_sizes(m, by[s], ys, us, mcfg).items()})
        except Exception as err:
            log(f"step sizes not recorded: {err!r}")

    if e.get("robust") and mcfg.get("sequence_mode", "window") == "window" and e.get("mode") != "residual":
        robust_extras(e, job, root, m, by, test, series, bank, ys, us, mcfg, H, Q, log)
    if e.get("probe"):
        try:                                         # diagnostics only: never fail the job
            extra = run_probes(e["probe"], job, root, m, by, test, ys, us, mcfg, H, Q, log)
            preds.update(extra)
        except Exception as err:
            log(f"probes not recorded: {err!r}\n{traceback.format_exc()}")
    flat = {m: LC.flatten(test, series, p, H, Q) for m, p in preds.items()}
    assert all(LC.same_entries(a, flat["hold"]) for a in flat.values())
    split_of = {s: by[s].split for s in test}
    is_test = np.array([split_of[c][t] == LC.TEST for c, t in zip(flat["hold"]["cycle"], flat["hold"]["frame"])])
    for m, a in flat.items():
        np.savez_compressed(Path(root) / f"predictions_{tag(job)}_{m}.npz", **a, is_test=is_test)
    res = r["result"]
    json.dump(res["history"], open(d / "history.json", "w"), indent=1, default=str)
    return {"exp": job["exp"], "experiment": e, "train_cycles": train, "test_cycles": test,
            "model_cfg": {k: v for k, v in mcfg.items() if isinstance(v, (int, float, str, bool, list, type(None)))},
            "train_windows": res["windows"]["train"], "params": res["params"],
            "fixed_steps": res.get("fixed_steps", 0), "epochs": res["epochs"],
            "ridge_N": N, "ridge_edge": sorted(k for k, x in bank.info.items() if x["alpha_on_grid_edge"]),
            "test_entries": int(is_test.sum()), "device": res["device"], "seed": job["r"],
            "ridge_seconds": ridge_sec, "ssm_seconds": ssm_sec,
            "val_loss": res.get("val_loss_last"), "val_cycles": sorted(v.name for v in vids if (v.split == LC.VAL).any()),
            "train_stats": res.get("train_stats")}


def worker(cfg, args):
    import torch
    torch.set_num_threads(2)
    ex, lc = exp_cfg(cfg)
    root = Path(args.out)
    jobs = json.load(open(root / "queues.json"))["queues"][args.queue]
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"queue {args.queue}: {len(jobs)} jobs on {gpu}", flush=True)
    fails, t_all = [], time.time()
    for job in jobs:
        d = root / "runs" / tag(job)
        if (d / "done.json").exists():
            print(f"skip {tag(job)}", flush=True)
            continue
        d.mkdir(parents=True, exist_ok=True)
        print(f"=== {tag(job)}", flush=True)
        t0 = time.time()
        try:
            info = run_job(cfg, ex, lc, job, d, root, lambda *a: print(*a, flush=True), args.npz)
            json.dump({**job, **info, "queue": args.queue, "gpu": gpu, "seconds": time.time() - t0,
                       "finished": time.strftime("%Y-%m-%d %H:%M:%S")},
                      open(d / "done.json", "w"), indent=2, default=str)
            (d / "failed.json").unlink(missing_ok=True)
            print(f"=== {tag(job)} done in {(time.time() - t0) / 60:.1f} min", flush=True)
        except Exception as err:                     # one failed job never stops the queue
            rec = {**job, "queue": args.queue, "gpu": gpu, "seconds": time.time() - t0,
                   "error": repr(err), "traceback": traceback.format_exc()}
            json.dump(rec, open(d / "failed.json", "w"), indent=2, default=str)
            fails.append(rec)
            print(f"=== {tag(job)} FAILED: {err!r}\n{traceback.format_exc()}", flush=True)
    json.dump(fails, open(root / f"failed_q{args.queue}.json", "w"), indent=2, default=str)
    print(f"queue {args.queue} total {(time.time() - t_all) / 60:.1f} min, {len(fails)} failed", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["plan", "worker"])
    ap.add_argument("--config", default="configs/package12.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--queue", type=int, default=0)
    ap.add_argument("--only", default="", help="plan: comma-separated experiment names (default all)")
    ap.add_argument("--n-queues", type=int, default=0, help="plan: number of queues (default from the config)")
    ap.add_argument("--npz", default=os.environ.get("ALIGNED_NPZ"),
                    help="aligned.npz (shape PCA of the ablation steps V3 .. V5)")
    args = ap.parse_args()
    cfg = load_config(_common.ROOT / args.config)
    {"plan": plan, "worker": worker}[args.command](cfg, args)


if __name__ == "__main__":
    main()
