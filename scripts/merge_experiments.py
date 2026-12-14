"""Merge the experiment wave (scripts/run_experiments.py) from the downloaded slot folders.

    python scripts/merge_experiments.py dl/slot0 dl/slot1 ... --out outputs_pk12/experiments

Scores (pooled over the test entries of all folds of an experiment, per draw, then the mean over
quantities x horizons and draws), on origins with seen >= 150 that are test frames:
    acc   = 1 - RMSE / (max y - min y)       Liang et al. 2026 ("short-term accuracy")
    corr  = Pearson correlation of y, y_hat  White et al. 2026
    r2    = 1 - SSE / SST
Models: ssm, ridge, hold and blend = (ssm + ridge) / 2 (equal weights, fixed beforehand).
Entry sets: "own" = every entry where the model has a forecast; "common" = entries where ssm,
ridge and hold all have one (differs for the history experiments: ridge N needs t >= N - 1).
Also: 10-90 % interval coverage and mean quantile (pinball) loss of the SSM; error by position in
the cycle (tenths of the cycle length) for short and long cycles.
"""
import argparse
import glob
import json
import re
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import pandas as pd

from droplet.config import load_config

PAT = re.compile(r"predictions_(?P<exp>.+)_(?P<fold>[^_]+)_(?P<r>\d)_(?P<model>ssm|ridge|hold)\.npz$")


def load(dirs):
    files = {}
    for d in dirs:
        for f in glob.glob(str(Path(d) / "**" / "predictions_*.npz"), recursive=True):
            m = PAT.search(Path(f).name)
            if m:
                files[(m["exp"], m["fold"], int(m["r"]), m["model"])] = f
    return files


def frame(files, exp, fold, r, long_set, min_seen):
    d = {m: dict(np.load(files[(exp, fold, r, m)])) for m in ("ssm", "ridge", "hold")}
    h = d["hold"]
    df = pd.DataFrame({k: h[k] for k in ("cycle", "frame", "seen", "horizon", "quantity", "y_true")})
    df["is_test"] = h.get("is_test", np.ones(len(df), bool))
    for m in d:
        df[m] = d[m]["y_pred"]
    df["ssm_lo"], df["ssm_hi"] = d["ssm"]["y_lo"], d["ssm"]["y_hi"]
    df["blend"] = 0.5 * (df["ssm"] + df["ridge"])
    n = df.groupby("cycle")["frame"].transform("max") + 1
    df["pos"] = np.minimum((df["frame"] / n * 10).astype(int), 9)
    df["group"] = np.where(df["cycle"].isin(long_set), "long", "short")
    df = df[(df["seen"] >= min_seen) & df["is_test"] & np.isfinite(df["y_true"])]
    df["exp"], df["fold"], df["r"] = exp, fold, r
    return df


def metrics(y, p):
    ok = np.isfinite(p)
    y, p = y[ok], p[ok]
    if len(y) < 3:
        return np.nan, np.nan, np.nan, 0
    e = np.sqrt(np.mean((y - p) ** 2))
    rng = y.max() - y.min()
    corr = np.corrcoef(y, p)[0, 1] if p.std() > 0 and y.std() > 0 else np.nan
    sst = np.sum((y - y.mean()) ** 2)
    return 1 - e / rng if rng > 0 else np.nan, corr, 1 - np.sum((y - p) ** 2) / sst if sst > 0 else np.nan, len(y)


def score(all_df):
    rows = []
    models = ["ssm", "ridge", "hold", "blend"]
    parts = [((e, r, "all"), g) for (e, r), g in all_df.groupby(["exp", "r"])]
    parts += [((e, r, grp), g) for (e, r, grp), g in all_df.groupby(["exp", "r", "group"])]
    for (exp, r, grp), g0 in parts:
        common = np.isfinite(g0[models]).all(1)
        for (q, h), g in g0.groupby(["quantity", "horizon"]):
            cm = common.loc[g.index]
            for m in models:
                for eset, gg in (("own", g), ("common", g[cm])):
                    a, c, r2, n = metrics(gg["y_true"].to_numpy(), gg[m].to_numpy())
                    rows.append(dict(exp=exp, r=r, group=grp, quantity=q, horizon=h, model=m,
                                     entries=eset, acc=a, corr=c, r2=r2, n=n))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--config", default="configs/package12.yaml")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config(_common.ROOT / args.config)
    lc = cfg["learning_curve"]
    long_set = set(lc["length_groups"]["long"])
    out = Path(args.out or _common.ROOT / cfg["paths"]["outputs"] / "experiments")
    out.mkdir(parents=True, exist_ok=True)
    files = load(args.dirs)
    keys = sorted({k[:3] for k in files if all((k[0], k[1], k[2], m) in files for m in ("ssm", "ridge", "hold"))})
    print(f"{len(keys)} complete jobs")
    df = pd.concat([frame(files, *k, long_set, int(lc["min_seen"])) for k in keys], ignore_index=True)
    s = score(df)
    s.to_csv(out / "metrics_cells.csv", index=False)
    main_tab = (s[s.entries == "own"].groupby(["group", "exp", "model"])[["acc", "corr", "r2"]]
                .mean().unstack("model"))
    main_tab.round(4).to_csv(out / "table_main.csv")
    hz = (s[(s.entries == "own") & (s.group == "all")].groupby(["exp", "horizon", "model"])[["acc", "corr", "r2"]]
          .mean().unstack("model"))
    hz.round(4).to_csv(out / "table_by_horizon.csv")
    com = (s[(s.entries == "common") & (s.group == "all")].groupby(["exp", "model"])[["acc", "corr", "r2"]]
           .mean().unstack("model"))
    com.round(4).to_csv(out / "table_common_entries.csv")

    # SSM intervals: coverage of the 10-90 % band and mean pinball loss (3 quantiles)
    iv = df[np.isfinite(df["ssm_lo"]) & np.isfinite(df["ssm_hi"])].copy()
    y, lo, md, hi = iv["y_true"], iv["ssm_lo"], iv["ssm"], iv["ssm_hi"]
    iv["cover"] = ((y >= lo) & (y <= hi)).astype(float)
    pin = lambda q, p: np.maximum(q * (y - p), (q - 1) * (y - p))
    iv["pinball"] = (pin(0.1, lo) + pin(0.5, md) + pin(0.9, hi)) / 3
    cov = iv.groupby(["exp", "horizon"])[["cover"]].mean().unstack("horizon")
    cov.round(3).to_csv(out / "table_interval_coverage.csv")

    # error by position in the cycle (v0 only): relative RMSE per tenth, short vs long
    pos = []
    for (exp, grp, p), g in df[df.exp.isin(["v0", "residual"])].groupby(["exp", "group", "pos"]):
        for m in ("ssm", "ridge", "hold", "blend"):
            ok = np.isfinite(g[m])
            e = (g["y_true"] - g[m])[ok]
            pos.append(dict(exp=exp, group=grp, pos=p, model=m, rmse_rel=float(np.sqrt(np.mean(e ** 2)) /
                                                                              (g["y_true"].std() or np.nan)), n=int(ok.sum())))
    pd.DataFrame(pos).to_csv(out / "table_error_by_position.csv", index=False)

    with open(out / "summary.md", "w") as f:
        f.write("# Experiment wave (scores of the original papers + R2)\n\n")
        f.write(f"complete jobs: {len(keys)}\n\n## Mean over quantities x horizons and draws (own entries)\n\n")
        f.write(main_tab.round(3).to_markdown() + "\n\n## By horizon (all cycles)\n\n")
        f.write(hz.round(3).to_markdown() + "\n\n## Common entries (ssm, ridge, hold all finite)\n\n")
        f.write(com.round(3).to_markdown() + "\n\n## SSM 10-90 % coverage by horizon\n\n")
        f.write(cov.round(3).to_markdown() + "\n")
    print(open(out / "summary.md").read())


if __name__ == "__main__":
    main()
