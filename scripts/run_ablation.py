"""Stage III ablation ladder V0 .. V5 on the 12 cycles of package12, on two GPUs.

    # 0. tables + shape PCA coefficients per split (PCA fitted on each split's training tables)
    python scripts/import_aligned_cycles.py aligned.npz --config configs/package12.yaml --shape-pcs 12
    # 1. CPU, once: scaler, hold and ridge of every split -> outputs_pk12/ablation/prep/<split>/
    python scripts/run_ablation.py prep
    # 2. job list (step x model x seed), longest first, each to the queue with less work so far
    python scripts/run_ablation.py plan --phase cycles
    # 3. one process per GPU (never DataParallel: the models are small)
    CUDA_VISIBLE_DEVICES=0 python scripts/run_ablation.py worker --phase cycles --queue 0
    CUDA_VISIBLE_DEVICES=1 python scripts/run_ablation.py worker --phase cycles --queue 1
    # 4. metrics.csv, summary.md, trajectories.png, timing.csv, failed.json, best_step.json
    python scripts/run_ablation.py collect
    # 5. the best SSM step, leave one current out (same worker / collect commands, --phase lolo)
    python scripts/run_ablation.py plan --phase lolo [--step V3]

Every run writes outputs_pk12/ablation/<step>/<model>/seed<k>/ (lolo: ablation/lolo/<fold>/...)
and done.json when it has finished; a worker skips the runs that have done.json, so an
interrupted session is resumed by starting the workers again. A run that raises writes
failed.json in its folder (and a line in failed_<phase>_q<queue>.json) and the queue goes on.

Scoring (collect). For every test cycle and every frame t of it (= the forecast origin, frames
0 .. t seen), every quantity q of ablation.quantities and horizon h of ablation.horizons:
    R2     = 1 - sum (y - y_hat)^2 / sum (y - mean y)^2   over the scored origins
    skill  = 1 - RMSE / RMSE_hold,   hold: y_hat(t + h) = y(t)
    coverage80 = share of y inside the 10 .. 90 % forecast quantiles
pooled over the test cycles ("all") and per cycle; target = the raw series ("raw") or its
symmetric 5-frame mean ("smooth"). History groups: frames seen t + 1 in 150+ (main comparison:
every model has 150 frames), 100-149 and 20-99; ridge uses N = 150, 100 and 20 frames there.
"""
import argparse
import importlib
import json
import os
import time
import traceback
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import pandas as pd

from droplet.config import load_config
from droplet.stage3.baselines import ALPHAS, RidgeBank, hold_forecast
from droplet.stage3.dataset import TARGET_COLS, Scaler, active_target_cols
from droplet.stage3.features import centered_smooth, merge_model_cfg, options, shape_cols
from droplet.validation.splits import TEST, TRAIN, VAL

T3 = importlib.import_module("03_train")
SHORT = {"area_mm2": "area", "xc_mm": "xc", "yc_mm": "yc", "aspect": "aspect"}
RIDGES = ("ridge_raw", "ridge_smooth", "ridge_smooth_pca")


# ------------------------------------------------------------------------------------ setup
def ablation_root(cfg):
    return _common.ROOT / cfg["paths"]["outputs"] / "ablation"


def step_cfg(cfg, step):
    """Model config of an ablation step: `model:` + the overrides of the step and its bases."""
    steps = cfg["ablation"]["steps"]
    chain, s = [], step
    while s is not None:
        if s not in steps:
            raise SystemExit(f"unknown ablation step {s}")
        chain.append(steps[s].get("model") or {})
        s = steps[s].get("base")
    return merge_model_cfg(cfg["model"], *reversed(chain))


def matching_ridge(cfg, step):
    """The ridge that gets the same inputs as the SSM of `step`."""
    o = options(step_cfg(cfg, step))
    if o["smooth_frames"] <= 1:
        return "ridge_raw"
    return "ridge_smooth_pca" if o["shape_latent"] else "ridge_smooth"


def smooth_k(cfg):
    return max(options(step_cfg(cfg, s))["smooth_frames"] for s in cfg["ablation"]["steps"])


def load_split(cfg, name):
    p = ablation_root(cfg) / "prep" / name / "split.json"
    if not p.exists():
        raise SystemExit(f"{p} missing: run `scripts/run_ablation.py prep` first")
    return {s: int(v) for s, v in json.load(open(p))["split"].items()}


def split_videos(cfg, cond, tables, split_name, split, k_shape):
    """VideoSeries of every table with the split labels, plus the K shape coefficients of that
    split (fitted on its training tables by import_aligned_cycles.py --shape-pcs)."""
    vids = T3.build_videos(cond, tables, cfg, split, quiet=True)
    if not k_shape:
        return vids
    d = _common.ROOT / cfg["paths"]["outputs"] / "shape" / split_name
    out = []
    for v in vids:
        f = d / f"{v.name}.csv"
        if not f.exists():
            raise SystemExit(f"{f} missing: run import_aligned_cycles.py --shape-pcs "
                             f"{cfg['ablation']['shape_pcs']}")
        pc = pd.read_csv(f)
        cols = shape_cols(k_shape)
        if len(pc) != len(v.y) or any(c not in pc for c in cols):
            raise SystemExit(f"{f}: needs {len(v.y)} rows and columns {cols}")
        out.append(v.with_columns(cols, pc[cols].to_numpy(float)))
    return out


def load_scalers(cfg, split_name, n_cols):
    d = json.load(open(ablation_root(cfg) / "prep" / split_name / "scalers.json"))
    ys = Scaler(np.asarray(d["y"]["mean"])[:n_cols], np.asarray(d["y"]["std"])[:n_cols])
    return ys, Scaler.from_state(d["u"])


# ------------------------------------------------------------------------------------- prep
def prep(cfg, args):
    ab = cfg["ablation"]
    cond, tables = T3.load_real(cfg)
    splits = T3.ablation_splits(cond, tables, cfg, ab.get("lolo_param"))
    K, Q, H, k = int(ab["shape_pcs"]), ab["quantities"], ab["horizons"], smooth_k(cfg)
    for name, split in splits.items():
        t0 = time.time()
        d = ablation_root(cfg) / "prep" / name
        d.mkdir(parents=True, exist_ok=True)
        shp = json.load(open(_common.ROOT / cfg["paths"]["outputs"] / "shape" / name / "split.json"))
        if sorted(shp["train"]) != sorted(s for s, v in split.items() if v == TRAIN):
            raise SystemExit(f"{name}: the shape PCA was fitted on other training tables "
                             f"({shp['train']}); re-run import_aligned_cycles.py --shape-pcs")
        vids = split_videos(cfg, cond, tables, name, split, K)
        from droplet.stage3.train import fit_scalers
        ys, us = fit_scalers(vids)                                    # training tables only
        json.dump({"y": ys.state_dict(), "u": us.state_dict(), "cols": vids[0].cols,
                   "fitted_on": sorted(v.name for v in vids if (v.split == TRAIN).all())},
                  open(d / "scalers.json", "w"), indent=2)
        json.dump({"split": split, "train": sorted(s for s, v in split.items() if v == TRAIN),
                   "val": sorted(s for s, v in split.items() if v == VAL),
                   "test": sorted(s for s, v in split.items() if v == TEST)},
                  open(d / "split.json", "w"), indent=2)
        inputs = active_target_cols(vids, TARGET_COLS)                 # measured descriptors
        configs = {"ridge_raw": ({"smooth_frames": 1}, inputs),
                   "ridge_smooth": ({"smooth_frames": k}, inputs),
                   "ridge_smooth_pca": ({"smooth_frames": k}, inputs + shape_cols(K))}
        preds, info = {}, {}
        for cname, (opts, inp) in configs.items():
            for g, spec in ab["history_groups"].items():
                N = int(spec["ridge_N"])
                key = f"{cname}/N{N}"
                if key in info:
                    continue
                bank = RidgeBank(N, H, Q, inp, opts, ab.get("ridge_alphas", ALPHAS)).fit(vids, ys)
                info[key] = bank.state()
                for v in vids:
                    preds[f"{key}/{v.name}"] = bank.predict(v, ys)
                edge = [kk for kk, x in bank.info.items() if x["alpha_on_grid_edge"]]
                print(f"[{name}] {key}: {len(inp)} input columns, penalty chosen on the validation "
                      f"table(s) {sorted(s for s, v in split.items() if v == VAL)}"
                      + (f"; on the edge of the grid for {edge}" if edge else ""), flush=True)
        np.savez_compressed(d / "ridge.npz", **preds)
        json.dump(info, open(d / "ridge_info.json", "w"), indent=2)
        np.savez_compressed(d / "hold.npz", **{v.name: hold_forecast(v, H, Q) for v in vids})
        print(f"[{name}] prep done in {time.time() - t0:.0f} s -> {d.relative_to(_common.ROOT)}",
              flush=True)


# ------------------------------------------------------------------------------------- jobs
def run_dir(cfg, job):
    a = ablation_root(cfg)
    tail = Path(job["step"]) / job["model"] / f"seed{job['seed']}"
    return a / tail if job["phase"] == "cycles" else a / "lolo" / job["split"] / tail


def job_list(cfg, phase, step=None):
    ab, seeds = cfg["ablation"], cfg["model"]["seeds"]
    if phase == "cycles":
        return [{"phase": "cycles", "split": "cycles", "step": s, "model": m, "seed": k}
                for s, spec in ab["steps"].items() for m in spec["models"] for k in seeds]
    if step is None:
        p = ablation_root(cfg) / "best_step.json"
        if not p.exists():
            raise SystemExit("no best_step.json: collect the cycles phase first, or pass --step")
        step = json.load(open(p))["step"]
    folds = sorted(p.name for p in (ablation_root(cfg) / "prep").glob("lolo_*"))
    if not folds:
        raise SystemExit("no lolo_* folders under ablation/prep: run prep first")
    return [{"phase": "lolo", "split": f, "step": step, "model": "ssm", "seed": k}
            for f in folds for k in seeds]


def plan(cfg, args):
    jobs = job_list(cfg, args.phase, args.step)
    est = cfg["ablation"].get("est_minutes", {})
    for j in jobs:
        j["est_min"] = float(est.get(f"{j['step']}/{j['model']}", 10.0))
    jobs.sort(key=lambda j: (-j["est_min"], j["step"], j["model"], j["seed"], j["split"]))
    queues, load = [[] for _ in range(args.queues)], [0.0] * args.queues
    for j in jobs:                                    # longest first, to the lighter queue
        q = int(np.argmin(load))
        queues[q].append(j)
        load[q] += j["est_min"]
    p = ablation_root(cfg) / f"queue_{args.phase}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"queues": queues, "est_minutes": load}, open(p, "w"), indent=2)
    for q, (jl, l) in enumerate(zip(queues, load)):
        print(f"queue {q}: {len(jl)} runs, ~{l:.0f} min estimated: "
              + ", ".join(f"{j['step']}/{j['model']}/s{j['seed']}"
                          + (f"@{j['split']}" if j['phase'] == 'lolo' else "") for j in jl))
    print(f"-> {p.relative_to(_common.ROOT)}")


def run_job(cfg, job, d, log):
    import torch
    from droplet.stage3.train import forecast_origins, free_rollout, train_model
    ab = cfg["ablation"]
    mcfg = step_cfg(cfg, job["step"])
    o = options(mcfg)
    cond, tables = T3.load_real(cfg)
    split = load_split(cfg, job["split"])
    vids = split_videos(cfg, cond, tables, job["split"], split, o["shape_latent"])
    ys, us = load_scalers(cfg, job["split"], len(vids[0].cols))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    r = train_model(job["model"], vids, mcfg, job["seed"], d, use_physics=False, log=log,
                    device=dev, scalers=(ys, us))
    model = r["model"]
    keep = [v for v in vids if split[v.name] in (TEST, VAL)]
    pred = {v.name: forecast_origins(model, v, ys, us, mcfg, ab["horizons"], ab["quantities"])
            for v in keep}
    np.savez_compressed(d / "pred.npz", **pred)
    if o["forecast_mode"] == "rollout":
        org = int(ab.get("trajectory_origin", 150)) - 1
        traj = {v.name: free_rollout(model, v, ys, us, mcfg, org, ab["quantities"])
                for v in keep if len(v.y) > org + 1}
        np.savez_compressed(d / "trajectory.npz", **traj)
    res = r["result"]
    return {"epochs": res["epochs"], "best_val": res["best_val"], "windows": res["windows"],
            "params": res["params"], "device": res["device"], "tables": res["tables"],
            "options": res["options"]}


def worker(cfg, args):
    import torch
    torch.set_num_threads(2)                     # Kaggle: 4 CPU cores for two processes
    qf = ablation_root(cfg) / f"queue_{args.phase}.json"
    jobs = json.load(open(qf))["queues"][args.queue]
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"queue {args.queue}: {len(jobs)} runs on {gpu} "
          f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})", flush=True)
    fail_log = ablation_root(cfg) / f"failed_{args.phase}_q{args.queue}.json"
    failures = json.load(open(fail_log)) if fail_log.exists() else []
    times, t_all = [], time.time()
    for job in jobs:
        d = run_dir(cfg, job)
        tag = f"{job['step']}/{job['model']}/seed{job['seed']}" + (
            f" @ {job['split']}" if job["phase"] == "lolo" else "")
        if (d / "done.json").exists():
            print(f"skip {tag}: done.json exists", flush=True)
            continue
        d.mkdir(parents=True, exist_ok=True)
        print(f"=== {tag} -> {d.relative_to(_common.ROOT)}", flush=True)
        t0 = time.time()
        try:
            info = run_job(cfg, job, d, lambda *a: print(*a, flush=True))
            sec = time.time() - t0
            json.dump({**job, **info, "queue": args.queue, "gpu": gpu, "seconds": sec,
                       "finished": time.strftime("%Y-%m-%d %H:%M:%S")},
                      open(d / "done.json", "w"), indent=2, default=str)
            (d / "failed.json").unlink(missing_ok=True)
            times.append((tag, sec))
            print(f"=== {tag} done in {sec / 60:.1f} min ({info['epochs']} epochs)", flush=True)
        except Exception as e:                    # one failed run never stops the queue
            sec = time.time() - t0
            rec = {**job, "queue": args.queue, "gpu": gpu, "seconds": sec, "error": repr(e),
                   "traceback": traceback.format_exc()}
            json.dump(rec, open(d / "failed.json", "w"), indent=2, default=str)
            failures.append(rec)
            json.dump(failures, open(fail_log, "w"), indent=2, default=str)
            times.append((tag + " FAILED", sec))
            print(f"=== {tag} FAILED after {sec:.0f} s: {e!r}\n{traceback.format_exc()}", flush=True)
    print(f"\nqueue {args.queue} ({gpu}): time per run", flush=True)
    for tag, sec in times:
        print(f"  {tag:40s} {sec / 60:7.1f} min")
    print(f"queue {args.queue} total: {(time.time() - t_all) / 60:.1f} min", flush=True)


# ---------------------------------------------------------------------------------- scoring
def _metrics(y, p, lo, hi, hold):
    ok = np.isfinite(y) & np.isfinite(p) & np.isfinite(hold)
    n = int(ok.sum())
    if n < 2:
        return dict(r2=np.nan, skill=np.nan, coverage80=np.nan, rmse=np.nan, rmse_hold=np.nan, n=n)
    y, p, hold, lo, hi = y[ok], p[ok], hold[ok], lo[ok], hi[ok]
    sst = float(np.sum((y - y.mean()) ** 2))
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    rh = float(np.sqrt(np.mean((y - hold) ** 2)))
    band = np.isfinite(lo) & np.isfinite(hi)
    return dict(r2=1 - float(np.sum((y - p) ** 2)) / sst if sst > 0 else np.nan,
                skill=1 - rmse / rh if rh > 0 else np.nan,
                coverage80=float(((lo <= y) & (y <= hi))[band].mean()) if band.any() else np.nan,
                rmse=rmse, rmse_hold=rh, n=n)


def score_forecast(cfg, vids_by_name, stems, pred, hold, extra):
    """Rows of metrics for one forecast {stem: (n, H, Q, 3) quantiles} on the test `stems`."""
    ab = cfg["ablation"]
    Q, H, k = ab["quantities"], ab["horizons"], smooth_k(cfg)
    rows = []
    for g, spec in ab["history_groups"].items():
        lo_, hi_ = int(spec["lo"]), spec.get("hi")
        for target in ("raw", "smooth"):
            for j, h in enumerate(H):
                for qi, q in enumerate(Q):
                    parts = {}
                    for s in stems:
                        v = vids_by_name[s]
                        n = len(v.y)
                        ci = v.cols.index(q)
                        ser = v.y[:, ci] if target == "raw" else centered_smooth(v.y[:, [ci]], k)[:, 0]
                        seen = np.arange(n) + 1
                        t = np.where((seen >= lo_) & ((hi_ is None) | (seen <= (hi_ or 0)))
                                     & (np.arange(n) + h < n))[0]
                        pq = pred[s][t, j, qi]
                        parts[s] = (ser[t + h], pq[:, pq.shape[-1] // 2], pq[:, 0], pq[:, -1],
                                    hold[s][t, j, qi])
                    for cyc in ["all"] + list(stems):
                        use = list(stems) if cyc == "all" else [cyc]
                        arrs = [np.concatenate([parts[s][i] for s in use]) for i in range(5)]
                        rows.append({**extra, "group": g, "target": target, "quantity": q,
                                     "horizon": h, "cycle": cyc, **_metrics(*arrs)})
    return rows


def _as_quantiles(a):
    """(n, H, Q) median-only forecast -> (n, H, Q, 3) with NaN bands."""
    out = np.full(a.shape + (3,), np.nan)
    out[..., 1] = a
    return out


def collect(cfg, args):
    A = ablation_root(cfg)
    ab = cfg["ablation"]
    cond, tables = T3.load_real(cfg)
    rows, traj_rows, timing = [], [], []
    splits = sorted(p.name for p in (A / "prep").iterdir() if (p / "split.json").exists())
    for sname in splits:
        split = load_split(cfg, sname)
        phase = "cycles" if sname == "cycles" else "lolo"
        test = sorted(s for s, v in split.items() if v == TEST)
        vids = {v.name: v for v in split_videos(cfg, cond, tables, sname, split, 0)}
        hold = dict(np.load(A / "prep" / sname / "hold.npz"))
        ridge = dict(np.load(A / "prep" / sname / "ridge.npz"))
        base = {"phase": phase, "split": sname, "step": "-", "seed": np.nan}
        rows += score_forecast(cfg, vids, test, {s: _as_quantiles(hold[s]) for s in test}, hold,
                               {**base, "model": "hold"})
        for rname in RIDGES:
            # the history group decides N: score every group with its own ridge
            for g, spec in ab["history_groups"].items():
                N = int(spec["ridge_N"])
                pr = {s: _as_quantiles(ridge[f"{rname}/N{N}/{s}"]) for s in test}
                sub = score_forecast(cfg, vids, test, pr, hold, {**base, "model": rname})
                rows += [r for r in sub if r["group"] == g]
        runs = sorted((A if phase == "cycles" else A / "lolo" / sname).glob("V*/*/seed*/done.json"))
        for f in runs:
            info = json.load(open(f))
            pred = dict(np.load(f.parent / "pred.npz"))
            rows += score_forecast(cfg, vids, test, pred, hold,
                                   {"phase": phase, "split": sname, "step": info["step"],
                                    "seed": info["seed"], "model": info["model"]})
            timing.append({"kind": "run", "phase": phase, "split": sname, "step": info["step"],
                           "model": info["model"], "seed": info["seed"], "queue": info["queue"],
                           "gpu": info["gpu"], "epochs": info["epochs"],
                           "minutes": info["seconds"] / 60})
            tf = f.parent / "trajectory.npz"
            if tf.exists():
                tr = dict(np.load(tf))
                for s, a in tr.items():
                    v = vids[s]
                    for qi, q in enumerate(ab["quantities"]):
                        ci = v.cols.index(q)
                        for target in ("raw", "smooth"):
                            y = v.y[:, ci] if target == "raw" else centered_smooth(v.y[:, [ci]], smooth_k(cfg))[:, 0]
                            ok = np.isfinite(a[:, qi]) & np.isfinite(y)
                            r = (np.corrcoef(a[ok, qi], y[ok])[0, 1] ** 2) if ok.sum() > 2 else np.nan
                            traj_rows.append({"phase": phase, "split": sname, "step": info["step"],
                                              "seed": info["seed"], "cycle": s, "quantity": q,
                                              "target": target, "frames": int(ok.sum()),
                                              "r2_corr": r})
    df = pd.DataFrame(rows)
    df.to_csv(A / "metrics.csv", index=False)
    tdf = pd.DataFrame(timing)
    if len(tdf):
        tot = tdf.groupby(["phase", "queue", "gpu"], as_index=False)["minutes"].sum()
        tot["kind"] = "total_per_gpu"
        tdf = pd.concat([tdf, tot], ignore_index=True)
    tdf.to_csv(A / "timing.csv", index=False)
    pd.DataFrame(traj_rows).to_csv(A / "trajectory_r2.csv", index=False)
    failed = []
    for p in sorted(A.glob("failed_*_q*.json")):
        failed += json.load(open(p))
    # a run that failed and later succeeded (done.json) is not a failure any more
    failed = [f for f in failed if not (run_dir(cfg, f) / "done.json").exists()]
    json.dump(failed, open(A / "failed.json", "w"), indent=2, default=str)
    best = pick_best(df)
    if best:
        json.dump(best, open(A / "best_step.json", "w"), indent=2)
    write_summary(cfg, df, pd.DataFrame(traj_rows), tdf, failed, best, A / "summary.md")
    if best:
        plot_trajectories(cfg, best["step"], A / "trajectories.png", cond, tables)
    print((A / "summary.md").read_text())


def pick_best(df):
    """Best SSM step: highest mean R2 over quantities x horizons (raw target, 150+ frames seen,
    pooled test cycles), mean over the seeds. Chosen on the TEST cycles of the cycles split."""
    m = df[(df.phase == "cycles") & (df.model == "ssm") & (df.group == "150+") & (df.target == "raw")
           & (df.cycle == "all")]
    if m.empty:
        return None
    by = m.groupby("step")["r2"].mean().sort_values(ascending=False)
    return {"step": by.index[0], "mean_r2": float(by.iloc[0]),
            "all_steps": {k: float(v) for k, v in by.items()},
            "criterion": "mean R2 over quantities x horizons, raw target, 150+ frames seen, "
                         "pooled test cycles, mean over seeds (cycles split, test cycles)"}


# ---------------------------------------------------------------------------------- summary
def _pm(x):
    x = pd.Series(x, dtype=float).dropna()
    if x.empty:
        return "n/a"
    return f"{x.mean():.3f}" if len(x) == 1 else f"{x.mean():.3f} ± {x.std(ddof=1):.3f}"


def _row_labels(cfg, phase):
    out = []
    steps = cfg["ablation"]["steps"]
    for m in ("ssm", "lstm"):
        for s, spec in steps.items():
            if m in spec["models"]:
                out.append((f"{m.upper()} {s}", s, m))
    return out


RIDGE_LABEL = {"ridge_raw": "ridge, raw input (= V0 input)",
               "ridge_smooth": "ridge, causal 5-frame input (= V1, V2)",
               "ridge_smooth_pca": "ridge, causal input + 12 PCA (= V3 .. V5)",
               "hold": "hold"}


def wide_table(cfg, d, metric, rows=None):
    """Rows = steps and references, columns = quantity x horizon, cells = mean ± SD (seeds)."""
    Q, H = cfg["ablation"]["quantities"], cfg["ablation"]["horizons"]
    cols = [(q, h) for q in Q for h in H]
    head = "| | " + " | ".join(f"{SHORT.get(q, q)} h{h}" for q, h in cols) + " |"
    lines = [head, "|" + "---|" * (len(cols) + 1)]
    labels = rows if rows is not None else _row_labels(cfg, None) + [
        (RIDGE_LABEL[r], "-", r) for r in RIDGES] + [("hold", "-", "hold")]
    for lab, s, m in labels:
        g = d[(d.step == s) & (d.model == m)]
        if g.empty:
            continue
        cells = [_pm(g[(g.quantity == q) & (g.horizon == h)][metric]) for q, h in cols]
        lines.append(f"| {lab} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def diff_table(cfg, d, metric):
    """SSM - matching ridge, per seed, then mean ± SD over the seeds."""
    Q, H = cfg["ablation"]["quantities"], cfg["ablation"]["horizons"]
    cols = [(q, h) for q in Q for h in H]
    lines = ["| SSM − ridge | ridge | " + " | ".join(f"{SHORT.get(q, q)} h{h}" for q, h in cols) + " |",
             "|" + "---|" * (len(cols) + 2)]
    for s in cfg["ablation"]["steps"]:
        g = d[(d.step == s) & (d.model == "ssm")]
        if g.empty:
            continue
        rn = matching_ridge(cfg, s)
        r = d[(d.model == rn)]
        cells = []
        for q, h in cols:
            ref = r[(r.quantity == q) & (r.horizon == h)][metric]
            x = g[(g.quantity == q) & (g.horizon == h)][metric]
            cells.append(_pm(x.to_numpy() - ref.iloc[0]) if len(ref) and len(x) else "n/a")
        lines.append(f"| SSM {s} | {rn} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_summary(cfg, df, traj, tdf, failed, best, path):
    ab = cfg["ablation"]
    out = ["# Stage III ablation — package12 (12 cycles, masks only)", ""]
    c = df[(df.phase == "cycles") & (df.cycle == "all")] if len(df) else df
    sp = json.load(open(ablation_root(cfg) / "prep" / "cycles" / "split.json"))
    out += [f"Withheld cycles: test {sp['test']}, validation {sp['val']}, "
            f"{len(sp['train'])} training tables. Seeds {cfg['model']['seeds']}; "
            "cells = mean ± SD over the seeds (one value = deterministic reference).",
            "Forecast origin t = every frame of a test cycle; the model has seen frames 0 .. t. "
            "R² = 1 − SSE/SST against the mean of the scored targets; "
            "skill = 1 − RMSE/RMSE_hold (hold: y(t+h) = y(t)); the three test cycles pooled.",
            "Steps: V0 = config as it is; V1 = delta targets + 4 targets + 5-frame smoothing + small "
            "model with dropout; V2 = + whole-cycle training; V3 = + 12 SDF PCA coefficients; "
            "V4 = + one-frame rollout; V5 = + oscillating (complex) SSM states.", ""]
    for target, title in (("raw", "raw target"), ("smooth", "target = symmetric 5-frame mean")):
        d = c[(c.group == "150+") & (c.target == target)]
        if d.empty:
            continue
        out += [f"## R², {title}, test steps with ≥ 150 frames seen (main comparison)", "",
                wide_table(cfg, d, "r2"), "",
                f"## Skill vs hold, {title}, ≥ 150 frames seen", "", wide_table(cfg, d, "skill"), "",
                f"### SSM − ridge (R², {title}, ≥ 150 frames); ridge with the same inputs as the step", "",
                diff_table(cfg, d, "r2"), "",
                f"### SSM − ridge (skill, {title}, ≥ 150 frames)", "", diff_table(cfg, d, "skill"), ""]
    for g in [g for g in ab["history_groups"] if g != "150+"]:
        d = c[(c.group == g) & (c.target == "raw")]
        if d.empty:
            continue
        N = ab["history_groups"][g]["ridge_N"]
        out += [f"## Shorter history: {g} frames seen (raw target; ridge with N = {N})", "",
                "R²", "", wide_table(cfg, d, "r2"), "", "Skill", "", wide_table(cfg, d, "skill"), "",
                "SSM − ridge (R²)", "", diff_table(cfg, d, "r2"), ""]
    d = c[(c.group == "150+") & (c.target == "raw")]
    if not d.empty:
        out += ["## 80 % interval coverage (raw target, ≥ 150 frames; rollout steps have no "
                "interval)", "", wide_table(cfg, d, "coverage80", _row_labels(cfg, None)), ""]
    pc = df[(df.phase == "cycles") & (df.cycle != "all") & (df.group == "150+") & (df.target == "raw")]
    if not pc.empty:
        out += ["## Per test cycle: R² (raw, ≥ 150 frames), mean over quantities × horizons", "",
                "| | " + " | ".join(sorted(pc.cycle.unique())) + " |",
                "|" + "---|" * (pc.cycle.nunique() + 1)]
        for lab, s, m in _row_labels(cfg, None) + [(RIDGE_LABEL[r], "-", r) for r in RIDGES] + [("hold", "-", "hold")]:
            g = pc[(pc.step == s) & (pc.model == m)]
            if g.empty:
                continue
            per = g.groupby(["cycle", "seed"], dropna=False)["r2"].mean().reset_index()
            out.append(f"| {lab} | " + " | ".join(_pm(per[per.cycle == cy]["r2"]) for cy in sorted(pc.cycle.unique())) + " |")
        out.append("")
    if len(traj):
        t = traj[traj.phase == "cycles"]
        if len(t):
            out += [f"## Rollout from frame {ab.get('trajectory_origin', 150)} to the end of the cycle: "
                    "R² = squared correlation over the whole trajectory", "",
                    "| step | target | cycle | " + " | ".join(SHORT.get(q, q) for q in ab["quantities"]) + " |",
                    "|" + "---|" * (3 + len(ab["quantities"]))]
            for (s, tg, cy), g in t.groupby(["step", "target", "cycle"]):
                out.append(f"| {s} | {tg} | {cy} | " + " | ".join(
                    _pm(g[g.quantity == q]["r2_corr"]) for q in ab["quantities"]) + " |")
            out.append("")
    if best:
        out += [f"Best SSM step (criterion: {best['criterion']}): **{best['step']}** "
                f"(mean R² {best['mean_r2']:.3f}; all steps "
                + ", ".join(f"{k} {v:.3f}" for k, v in best["all_steps"].items()) + ")", ""]
    lo = df[(df.phase == "lolo") & (df.cycle == "all") & (df.group == "150+") & (df.target == "raw")] if len(df) else df
    if len(lo) and (lo.model == "ssm").any():
        step = lo[lo.model == "ssm"].step.iloc[0]
        out += [f"## Leave one current out, SSM {step} (raw target, ≥ 150 frames)", ""]
        rows = [(f"SSM {step}", step, "ssm"), (RIDGE_LABEL[matching_ridge(cfg, step)], "-", matching_ridge(cfg, step)),
                ("hold", "-", "hold")]
        for fold, g in lo.groupby("split"):
            out += [f"### {fold}: R²", "", wide_table(cfg, g, "r2", rows), "",
                    f"### {fold}: skill", "", wide_table(cfg, g, "skill", rows), ""]
        # mean over the folds (each seed first averaged over the folds)
        mf = lo.groupby(["step", "model", "seed", "quantity", "horizon"], dropna=False)[["r2", "skill"]].mean().reset_index()
        out += ["### Mean over the folds: R²", "", wide_table(cfg, mf, "r2", rows), "",
                "### Mean over the folds: skill", "", wide_table(cfg, mf, "skill", rows), ""]
    if len(tdf):
        out += ["## Time", "", "| phase | queue | GPU | runs | minutes |", "|---|---|---|---|---|"]
        r = tdf[tdf.kind == "run"]
        for (ph, q, gname), g in r.groupby(["phase", "queue", "gpu"]):
            out.append(f"| {ph} | {q} | {gname} | {len(g)} | {g.minutes.sum():.1f} |")
        out.append("")
    out += ["## Failed runs", "", ("none" if not failed else "\n".join(
        f"- {f['step']}/{f['model']}/seed{f['seed']} @ {f['split']}: {f['error']}" for f in failed)), ""]
    Path(path).write_text("\n".join(out))


def plot_trajectories(cfg, step, path, cond, tables):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ab = cfg["ablation"]
    Q, H, k = ab["quantities"], ab["horizons"], smooth_k(cfg)
    d = ablation_root(cfg) / step / "ssm" / "seed0"
    if not (d / "pred.npz").exists():
        return
    split = load_split(cfg, "cycles")
    test = sorted(s for s, v in split.items() if v == TEST)
    vids = {v.name: v for v in split_videos(cfg, cond, tables, "cycles", split, 0)}
    pred = dict(np.load(d / "pred.npz"))
    traj = dict(np.load(d / "trajectory.npz")) if (d / "trajectory.npz").exists() else {}
    hj = H.index(20) if 20 in H else len(H) - 1
    h = H[hj]
    fig, axes = plt.subplots(len(Q), len(test), figsize=(5.2 * len(test), 2.4 * len(Q)), squeeze=False)
    for c, s in enumerate(test):
        v = vids[s]
        n = len(v.y)
        for r, q in enumerate(Q):
            ax = axes[r, c]
            ci = v.cols.index(q)
            ax.plot(v.y[:, ci], color="black", lw=1, label="measured")
            ax.plot(centered_smooth(v.y[:, [ci]], k)[:, 0], color="0.6", lw=1, label=f"{k}-frame mean")
            t = np.arange(n - h)
            pq = pred[s][t, hj, r]
            ax.plot(t + h, pq[:, 1], color="tab:blue", lw=1, label=f"forecast {h} frames ahead")
            if np.isfinite(pq[:, 0]).any():
                ax.fill_between(t + h, pq[:, 0], pq[:, -1], color="tab:blue", alpha=0.2, lw=0)
            if s in traj:
                ax.plot(traj[s][:, r], color="tab:orange", lw=1.2,
                        label=f"rollout from frame {ab.get('trajectory_origin', 150)}")
            ax.axvline(ab.get("trajectory_origin", 150), color="0.8", lw=0.8, ls="--")
            if r == 0:
                ax.set_title(s)
            if c == 0:
                ax.set_ylabel(SHORT.get(q, q) + (" (px²)" if q == "area_mm2" else " (px)" if q != "aspect" else ""))
            if r == len(Q) - 1:
                ax.set_xlabel("frame of the cycle")
    axes[0, 0].legend(fontsize=7, loc="best")
    fig.suptitle(f"SSM {step}, seed 0 (best step by mean R²): measured vs forecast", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"-> {path}")


# ------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["prep", "plan", "worker", "collect"])
    ap.add_argument("--config", default="configs/package12.yaml")
    ap.add_argument("--phase", choices=["cycles", "lolo"], default="cycles")
    ap.add_argument("--step", help="plan --phase lolo: the SSM step (default: best_step.json)")
    ap.add_argument("--queues", type=int, default=2)
    ap.add_argument("--queue", type=int, default=0, help="worker: which queue (= which GPU)")
    args = ap.parse_args()
    cfg = load_config(_common.ROOT / args.config)
    if "ablation" not in cfg:
        raise SystemExit(f"{args.config} has no `ablation:` section")
    {"prep": prep, "plan": plan, "worker": worker, "collect": collect}[args.command](cfg, args)


if __name__ == "__main__":
    main()
