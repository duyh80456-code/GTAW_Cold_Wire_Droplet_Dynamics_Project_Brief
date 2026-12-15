"""Forecast speed of the experiment models (deployment question: can it keep up with 1500 fps?).

For every model the time to produce ONE forecast (all horizons and quantiles) when a new frame
arrives, batch 1, as an online system would run:
  ssm window  forward() on the last `history` frames (how the models were trained and scored)
  ssm step    recurrent step(): one frame, constant cost (v0 / hist50 only; not with linear_branch)
  ridge       one matrix-vector product with the fitted coefficients of all horizons x quantities
  hold        nothing to compute (not timed)
plus the batched throughput over a whole cycle (offline scoring, frames per second).
Weights are random: the cost does not depend on their values. The shapes (descriptors, controls,
horizons, quantiles, history) are those of the real data and config.

    python scripts/bench_speed.py --out OUT [--device cuda|cpu] [--threads N]
"""
import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common  # noqa: E402,F401
from droplet.config import load_config  # noqa: E402
from droplet.stage3.dataset import TARGET_COLS, active_target_cols  # noqa: E402

RE = importlib.import_module("run_experiments")
T3 = importlib.import_module("03_train")
FPS = 1500.0
EXPS = ["v0", "linbranch", "hist50", "lin_hist50"]


def timeit(fn, sync, n_warm=20, n=300):
    for _ in range(n_warm):
        fn()
    sync()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append(time.perf_counter() - t0)
    ts = np.array(ts) * 1e3
    return {"median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95)), "n": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/package12.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    import torch
    from droplet.stage3.model import build_model, n_params
    from droplet.stage3.train import fit_scalers, forecast_origins
    from droplet.stage3.features import model_horizons
    from droplet.stage3.baselines import RidgeBank
    if args.threads:
        torch.set_num_threads(args.threads)
    dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)
    hw = torch.cuda.get_device_name(0) if dev.type == "cuda" else f"cpu x{torch.get_num_threads()}"
    print("device", hw, flush=True)

    cfg = load_config(Path(_common.ROOT) / args.config)
    ex, lc = RE.exp_cfg(cfg)
    cond, tables = T3.load_real(cfg)
    stems = sorted(tables)
    vids = T3.build_videos(cond.loc[stems], tables, cfg, {s: RE.LC.TRAIN for s in stems}, quiet=True)
    ys, us = fit_scalers(vids)
    v = max(vids, key=lambda w: len(w.y))                      # longest cycle for throughput
    n_cols, n_ctrl = len(v.cols), 2 * v.u.shape[1]
    Q, H = lc["quantities"], lc["horizons"]
    inputs = active_target_cols(vids, TARGET_COLS)
    rows = []
    for name in EXPS:
        e = ex["list"][name]
        mcfg = RE.exp_model_cfg(cfg, lc, e)
        L = int(mcfg["history"])
        torch.manual_seed(0)
        m = build_model("ssm", n_cols, n_ctrl, mcfg).to(dev).eval()
        x = torch.randn(1, L, n_cols, device=dev)
        xm = torch.ones_like(x)
        u = torch.randn(1, L, n_ctrl, device=dev)
        r = {"exp": name, "device": hw, "history": L, "params": n_params(m)}
        with torch.no_grad():
            r["ssm_window"] = timeit(lambda: m(x, xm, u), sync)
            if m.lin is None:
                cache = m.init_cache(1, dev)
                x1, m1, u1 = x[:, 0], xm[:, 0], u[:, 0]
                r["ssm_step"] = timeit(lambda: m.step(x1, m1, u1, cache), sync)
            t0 = time.perf_counter()
            forecast_origins(m, v, ys, us, mcfg, H, Q)
            sync()
            r["ssm_batched_frames_per_s"] = len(v.y) / (time.perf_counter() - t0)
        # ridge: the fitted bank (real coefficients) for the batched cost, a matvec of the
        # same size for the online cost
        N = int(e.get("ridge_N", lc["ridge_N"]))
        bank = RidgeBank(N, H, Q, inputs, {"smooth_frames": 1}, RE.RLC.ridge_alphas(lc)).fit(vids, ys)
        t0 = time.perf_counter()
        bank.predict(v, ys)
        r["ridge_batched_frames_per_s"] = len(v.y) / (time.perf_counter() - t0)
        W = np.random.default_rng(0).standard_normal((N * len(inputs) + 1, len(H) * len(Q)))
        z = np.random.default_rng(1).standard_normal(N * len(inputs) + 1)
        r["ridge_online"] = timeit(lambda: z @ W, lambda: None)
        r["ridge_N"], r["ridge_inputs"] = N, len(inputs)
        r["frame_budget_ms"] = 1e3 / FPS
        rows.append(r)
        print(json.dumps(r), flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = "gpu" if dev.type == "cuda" else f"cpu{torch.get_num_threads()}"
    json.dump(rows, open(out / f"speed_{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
