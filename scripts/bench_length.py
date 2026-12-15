"""Cost of one forecast vs sequence length (C2) and speed options (C4), batch 1.

For L in --lengths: SSM window forward (v0 and linbranch), Transformer window forward, ridge
matvec with L lags of the measured descriptors; plus the SSM recurrent step (independent of L).
Speed options: (a) small SSM d_model 64, 2 layers; (b) recurrent state update every frame and
the heads only every 5th frame (amortised cost); (c) torch.compile of the window forward and
of the step (skipped with a note if compile fails).
Median / p95 over 300 calls after 20 warm-up calls; peak GPU memory per call
(torch.cuda.max_memory_allocated after reset). Weights are random (cost does not depend on them).

    python scripts/bench_length.py --out OUT [--device cuda|cpu] [--threads N]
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

RE = importlib.import_module("run_experiments")
T3 = importlib.import_module("03_train")
BS = importlib.import_module("bench_speed")
LENGTHS = [25, 50, 100, 150, 300, 600, 1200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/package12.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()
    import torch
    from droplet.stage3.model import build_model, n_params
    from droplet.stage3.train import fit_scalers
    if args.threads:
        torch.set_num_threads(args.threads)
    dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    gpu = dev.type == "cuda"
    sync = (lambda: torch.cuda.synchronize()) if gpu else (lambda: None)
    hw = torch.cuda.get_device_name(0) if gpu else f"cpu x{torch.get_num_threads()}"
    print("device", hw, flush=True)
    cfg = load_config(Path(_common.ROOT) / args.config)
    ex, lc = RE.exp_cfg(cfg)
    cond, tables = T3.load_real(cfg)
    stems = sorted(tables)
    vids = T3.build_videos(cond.loc[stems], tables, cfg, {s: RE.LC.TRAIN for s in stems}, quiet=True)
    fit_scalers(vids)
    n_cols, n_ctrl = len(vids[0].cols), 2 * vids[0].u.shape[1]
    nH, nQ = len(lc["horizons"]), len(lc["quantities"])
    rows = []

    def timed(fn, **meta):
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        r = BS.timeit(fn, sync, n=args.n)
        r["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20 if gpu else None
        r.update(device=hw, **meta)
        rows.append(r)
        print(json.dumps(r), flush=True)
        return r

    def model(kind, extra):
        mcfg = {**RE.exp_model_cfg(cfg, lc, {"kind": kind}), **extra}
        torch.manual_seed(0)
        return build_model(kind, n_cols, n_ctrl, mcfg).to(dev).eval(), mcfg

    specs = [("ssm_v0", "ssm", {}), ("ssm_linbranch", "ssm", {"linear_branch": 100}),
             ("transformer", "transformer", {}),
             ("ssm_small_d64_l2", "ssm", {"d_model": 64, "n_layers": 2, "linear_branch": 100})]
    with torch.no_grad():
        for name, kind, extra in specs:
            m, _ = model(kind, extra)
            P = n_params(m)
            for L in LENGTHS:
                if name == "ssm_small_d64_l2" and L != 150:
                    continue
                x = torch.randn(1, L, n_cols, device=dev)
                xm, u = torch.ones_like(x), torch.randn(1, L, n_ctrl, device=dev)
                try:
                    timed(lambda: m(x, xm, u), model=name, mode="window", L=L, params=P)
                except RuntimeError as err:               # out of memory at long L
                    rows.append({"model": name, "mode": "window", "L": L, "error": repr(err)[:200], "device": hw})
                    if gpu:
                        torch.cuda.empty_cache()
            if kind == "ssm":
                c = m.init_cache(1, dev)
                x1, m1, u1 = torch.randn(1, n_cols, device=dev), torch.ones(1, n_cols, device=dev), torch.randn(1, n_ctrl, device=dev)
                timed(lambda: m.step(x1, m1, u1, c), model=name, mode="step", L=None, params=P)
                # (b) state update every frame, heads only every 5th frame
                h = m.inp(torch.cat([x1, m1, u1], -1))

                def blocks_only():
                    hh = h
                    for blk, cc in zip(m.blocks, c[:len(m.blocks)]):
                        hh, _ = blk.step(hh, u1, cc)
                    return hh
                hb = blocks_only()
                rb = timed(blocks_only, model=name, mode="step_state_only", L=None, params=P)
                rh = timed(lambda: m.heads(m.norm(hb)[:, None]), model=name, mode="heads_only", L=None, params=P)
                rows.append({"model": name, "mode": "step_forecast_every_5th_amortised", "device": hw,
                             "median_ms": rb["median_ms"] + rh["median_ms"] / 5, "params": P,
                             "note": "state update every frame + heads every 5th frame (sum of medians)"})
            # (c) torch.compile
            if name in ("ssm_v0", "ssm_linbranch"):
                try:
                    mc = torch.compile(m)
                    x = torch.randn(1, 150, n_cols, device=dev)
                    xm, u = torch.ones_like(x), torch.randn(1, 150, n_ctrl, device=dev)
                    mc(x, xm, u)
                    timed(lambda: mc(x, xm, u), model=name, mode="window_compiled", L=150, params=P)
                except Exception as err:
                    rows.append({"model": name, "mode": "window_compiled", "L": 150, "device": hw,
                                 "error": repr(err)[:300]})
    for L in LENGTHS:                                       # ridge: matvec with L lags of 7 descriptors
        W = np.random.default_rng(0).standard_normal((7 * L + 1, nH * nQ))
        z = np.random.default_rng(1).standard_normal(7 * L + 1)
        r = BS.timeit(lambda: z @ W, lambda: None, n=args.n)
        r.update(model="ridge", mode="matvec", L=L, device="cpu numpy", params=W.size, peak_mem_mb=W.nbytes / 2 ** 20)
        rows.append(r)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t = "gpu" if gpu else f"cpu{torch.get_num_threads()}"
    json.dump(rows, open(out / f"length_{t}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
