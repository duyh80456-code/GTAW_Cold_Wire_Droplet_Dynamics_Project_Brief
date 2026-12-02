"""Learning curve of SSM V0 against ridge and hold: one shard of the runs, on two GPUs.

    # tables of the 12 cycles (no shape PCA needed)
    python scripts/import_aligned_cycles.py aligned.npz --config configs/package12.yaml
    # job list of the shard (fold x k x draw), longest first, each to the queue with less work
    python scripts/run_learning_curve.py plan --shard 0 --out /kaggle/working/shard0
    # one process per GPU (never DataParallel)
    CUDA_VISIBLE_DEVICES=0 python scripts/run_learning_curve.py worker --shard 0 --queue 0 --out ...
    CUDA_VISIBLE_DEVICES=1 python scripts/run_learning_curve.py worker --shard 0 --queue 1 --out ...
    # afterwards, on the CPU, with the outputs of both shards
    python scripts/merge_learning_curve.py shard0/ shard1/

Folds, sizes k, draws and shards: `learning_curve:` of the config; subsets: droplet/stage3/
learning_curve.py. A run (fold, k, r) fits the scaler and the ridge (CPU) on its k - 1 training
cycles, chooses the ridge penalty on its validation cycle, trains SSM V0 (the `model:` section
as it is, seed r, no physics) and writes into --out:
    predictions_<fold>_<k>_<r>_<ssm|ridge|hold>.npz   raw predictions on the 3 test cycles
    runs/f<fold>_k<k>_r<r>/done.json                  tables, frames, windows, epochs, minutes
A run with done.json is skipped (resume = start the workers again); a run that raises writes
runs/.../failed.json and a line in failed_q<queue>.json, and the queue goes on.
No score is computed here: scripts/merge_learning_curve.py pools the 4 folds.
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

from droplet.config import load_config
from droplet.stage3 import learning_curve as LC
from droplet.stage3.baselines import ALPHAS, RidgeBank, hold_forecast
from droplet.stage3.dataset import TARGET_COLS, active_target_cols

T3 = importlib.import_module("03_train")


def lc_cfg(cfg, variant=None):
    """`learning_curve:` of the config, with the overrides of `variants.<variant>`."""
    lc = {k: v for k, v in cfg["learning_curve"].items() if k != "variants"}
    if variant:
        vs = cfg["learning_curve"].get("variants") or {}
        if variant not in vs:
            raise SystemExit(f"learning_curve.variants has no {variant!r} (has {sorted(vs)})")
        lc.update(vs[variant])
    lc["variant"] = variant
    lc.setdefault("validation", True)
    lc.setdefault("ridge_selection", "validation_cycle")
    lc["folds"] = {int(f): list(v) for f, v in lc["folds"].items()}
    lc["shards"] = {int(s): [int(f) for f in v] for s, v in lc["shards"].items()}
    missing = [h for h in lc["horizons"] if h not in cfg["model"]["horizons_frames"]]
    if missing:
        raise SystemExit(f"horizons {missing} are not heads of the model (model.horizons_frames)")
    return lc


def out_dir(cfg, args, lc):
    if args.out:
        return Path(args.out)
    return _common.ROOT / cfg["paths"]["outputs"] / lc.get("outputs", "learning_curve") / f"shard{args.shard}"


def model_cfg(cfg, lc):
    """The `model:` section with the overrides of the variant (SSM V0 = the section as it is)."""
    return {**cfg["model"], **(lc.get("model") or {})}


def ridge_alphas(lc):
    if lc.get("ridge_alphas_log10"):
        lo, hi, st = lc["ridge_alphas_log10"]
        return tuple(10.0 ** np.arange(float(lo), float(hi) + 1e-9, float(st)))
    return tuple(lc.get("ridge_alphas", ALPHAS))


def tag(job):
    return f"{job['fold']}_{job['k']}_{job['r']}"


def run_dir(root, job):
    return Path(root) / "runs" / f"f{job['fold']}_k{job['k']}_r{job['r']}"


def job_list(lc, shard):
    return [{"fold": f, "k": int(k), "r": int(r)}
            for f in lc["shards"][shard] for k in lc["ks"] for r in lc["draws"]]


def plan_queues(jobs, est_k9, n_queues=2, pool_size=9, per_run=None):
    """Longest first (estimate = est_k9 * k / pool_size, or `per_run` minutes for every run),
    each to the queue with less work."""
    for j in jobs:
        j["est_min"] = float(per_run) if per_run else float(est_k9) * j["k"] / pool_size
    jobs = sorted(jobs, key=lambda j: (-j["est_min"], j["fold"], j["r"]))
    queues, load = [[] for _ in range(n_queues)], [0.0] * n_queues
    for j in jobs:
        q = int(np.argmin(load))
        queues[q].append(j)
        load[q] += j["est_min"]
    return queues, load


def plan(cfg, args):
    lc = lc_cfg(cfg, args.variant)
    root = out_dir(cfg, args, lc)
    root.mkdir(parents=True, exist_ok=True)
    pool = len(LC.pool_of(lc["folds"], lc["shards"][args.shard][0]))
    queues, load = plan_queues(job_list(lc, args.shard), lc["est_minutes_k9"], args.queues, pool,
                               lc.get("est_minutes_per_run"))
    json.dump({"shard": args.shard, "variant": args.variant, "queues": queues, "est_minutes": load},
              open(root / "queues.json", "w"), indent=2)
    for q, (jl, l) in enumerate(zip(queues, load)):
        print(f"queue {q}: {len(jl)} runs, ~{l:.0f} min estimated: " + ", ".join(map(tag, jl)))
    print(f"-> {root / 'queues.json'}")


def run_job(cfg, lc, job, d, root, log):
    import torch
    from droplet.stage3.train import fit_scalers, forecast_origins, train_model
    Q, H = lc["quantities"], lc["horizons"]
    cond, tables = T3.load_real(cfg)
    mcfg = model_cfg(cfg, lc)
    split = LC.run_split(lc["folds"], job["fold"], job["r"], job["k"], bool(lc["validation"]))
    absent = [s for s in split if s not in tables]
    if absent:
        raise RuntimeError(f"tables missing: {absent}")
    sub_tables = {s: tables[s] for s in sorted(split)}              # pool cycles outside: absent
    vids = T3.build_videos(cond.loc[list(sub_tables)], sub_tables, cfg, split, quiet=True)
    test = list(lc["folds"][job["fold"]])
    by = {v.name: v for v in vids}
    train = sorted(s for s, v in split.items() if v == LC.TRAIN)
    vals = [s for s, v in split.items() if v == LC.VAL]
    val = vals[0] if vals else None
    ys, us = fit_scalers(vids)                                      # training cycles only
    series = {s: by[s].y[:, [by[s].cols.index(q) for q in Q]] for s in test}

    # references on the CPU: hold and ridge (N frames, penalty chosen on the validation cycle)
    t0 = time.time()
    inputs = active_target_cols(vids, TARGET_COLS)
    bank = RidgeBank(int(lc["ridge_N"]), H, Q, inputs, {"smooth_frames": 1}, ridge_alphas(lc))
    if lc["ridge_selection"] == "leave_one_cycle_out":
        bank.fit_cv(vids, ys)                   # every training cycle; penalty by leaving one out
    else:
        bank.fit(vids, ys)                      # penalty on the validation cycle
    preds = {"ridge": {s: bank.predict(by[s], ys) for s in test},
             "hold": {s: hold_forecast(by[s], H, Q) for s in test}}
    ridge_sec = time.time() - t0
    edge = sorted(k for k, x in bank.info.items() if x["alpha_on_grid_edge"])
    log(f"ridge N={lc['ridge_N']} on {len(inputs)} inputs in {ridge_sec:.0f} s"
        + (f"; penalty on the grid edge for {edge}" if edge else ""))

    # SSM V0
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t1 = time.time()
    monitored = []

    def monitor(model, step):
        """Raw predictions on the test cycles at this step (for the record only)."""
        t2 = time.time()
        p = {s: forecast_origins(model, by[s], ys, us, mcfg, H, Q) for s in test}
        np.savez_compressed(Path(root) / f"predictions_{tag(job)}_ssm_step{step}.npz",
                            **LC.flatten(test, series, p, H, Q))
        monitored.append(step)
        return {"seconds": time.time() - t2}

    r = train_model("ssm", vids, mcfg, job["r"], d, use_physics=False, log=log,
                    device=dev, scalers=(ys, us), monitor=monitor)
    preds["ssm"] = {s: forecast_origins(r["model"], by[s], ys, us, mcfg, H, Q) for s in test}
    ssm_sec = time.time() - t1

    flat = {m: LC.flatten(test, series, p, H, Q) for m, p in preds.items()}
    assert LC.same_entries(flat["ssm"], flat["hold"]) and LC.same_entries(flat["ridge"], flat["hold"])
    for m, a in flat.items():
        np.savez_compressed(Path(root) / f"predictions_{tag(job)}_{m}.npz", **a)
    res = r["result"]
    current = {s: float(cond.loc[s, "current_A"]) for s in split}
    subset = train + ([val] if val else [])
    json.dump(res["history"], open(d / "history.json", "w"), indent=1, default=str)
    return {"train_cycles": train, "val_cycle": val or "none", "test_cycles": test,
            "subset": subset, "current_mix": LC.current_mix(subset, current),
            "current_mix_train": LC.current_mix(train, current),
            "train_frames": res["frames"]["train"], "val_frames": res["frames"]["val"],
            "train_windows": res["windows"]["train"], "val_windows": res["windows"]["val"],
            "epochs": res["epochs"], "best_val": res["best_val"], "params": res["params"],
            "fixed_steps": res.get("fixed_steps", 0), "batches_per_epoch": res.get("batches_per_epoch"),
            "checkpoint_selected_on": res["checkpoint_selected_on"], "monitor_steps": monitored,
            "variant": lc["variant"], "ridge_selection": lc["ridge_selection"],
            "ridge_alphas": [min(bank.alphas), max(bank.alphas), len(bank.alphas)],
            "ridge_edge": sorted(k for k, x in bank.info.items() if x["alpha_on_grid_edge"]),
            "device": res["device"], "seed": job["r"], "draw_seed": LC.draw_seed(job["fold"], job["r"]),
            "scaler_fitted_on": train, "ridge_info": bank.state()["info"],
            "ridge_seconds": ridge_sec, "ssm_seconds": ssm_sec}


def worker(cfg, args):
    import torch
    torch.set_num_threads(2)                     # Kaggle: 4 CPU cores for two processes
    lc = lc_cfg(cfg, args.variant)
    root = out_dir(cfg, args, lc)
    jobs = json.load(open(root / "queues.json"))["queues"][args.queue]
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"shard {args.shard} queue {args.queue}: {len(jobs)} runs on {gpu} "
          f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})", flush=True)
    fail_log = root / f"failed_q{args.queue}.json"
    failures = json.load(open(fail_log)) if fail_log.exists() else []
    times, t_all = [], time.time()
    for job in jobs:
        d = run_dir(root, job)
        name = f"fold {job['fold']} k {job['k']} r {job['r']}"
        if (d / "done.json").exists():
            print(f"skip {name}: done.json exists", flush=True)
            continue
        d.mkdir(parents=True, exist_ok=True)
        print(f"=== {name} -> {d}", flush=True)
        t0 = time.time()
        try:
            info = run_job(cfg, lc, job, d, root, lambda *a: print(*a, flush=True))
            sec = time.time() - t0
            json.dump({**job, **info, "shard": args.shard, "queue": args.queue, "gpu": gpu,
                       "seconds": sec, "finished": time.strftime("%Y-%m-%d %H:%M:%S")},
                      open(d / "done.json", "w"), indent=2, default=str)
            (d / "failed.json").unlink(missing_ok=True)
            times.append((name, sec))
            print(f"=== {name} done in {sec / 60:.1f} min ({info['epochs']:.1f} epochs)", flush=True)
        except Exception as e:                    # one failed run never stops the queue
            sec = time.time() - t0
            rec = {**job, "shard": args.shard, "queue": args.queue, "gpu": gpu, "seconds": sec,
                   "error": repr(e), "traceback": traceback.format_exc()}
            json.dump(rec, open(d / "failed.json", "w"), indent=2, default=str)
            failures.append(rec)
            json.dump(failures, open(fail_log, "w"), indent=2, default=str)
            times.append((name + " FAILED", sec))
            print(f"=== {name} FAILED after {sec:.0f} s: {e!r}\n{traceback.format_exc()}", flush=True)
    print(f"\nqueue {args.queue} ({gpu}): time per run", flush=True)
    for name, sec in times:
        print(f"  {name:28s} {sec / 60:7.1f} min")
    print(f"queue {args.queue} total: {(time.time() - t_all) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["plan", "worker"])
    ap.add_argument("--config", default="configs/package12.yaml")
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--out", help="output folder of the shard (default outputs_pk12/learning_curve/shard<S>)")
    ap.add_argument("--queues", type=int, default=2)
    ap.add_argument("--queue", type=int, default=0, help="worker: which queue (= which GPU)")
    ap.add_argument("--variant", help="learning_curve.variants.<name> (default: the first run)")
    args = ap.parse_args()
    cfg = load_config(_common.ROOT / args.config)
    if "learning_curve" not in cfg:
        raise SystemExit(f"{args.config} has no `learning_curve:` section")
    {"plan": plan, "worker": worker}[args.command](cfg, args)


if __name__ == "__main__":
    main()
