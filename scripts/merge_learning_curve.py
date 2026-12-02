"""Pool the two shards of the learning curve and score them (CPU, after both notebooks).

    kaggle kernels output <user>/<slug-shard0> -p dl/shard0      (same for shard 1)
    python scripts/merge_learning_curve.py dl/shard0 dl/shard1 [--out outputs_pk12/learning_curve]

Each argument is a folder that holds (at any depth) the predictions_<fold>_<k>_<r>_<model>.npz
and runs/f<fold>_k<k>_r<r>/done.json written by scripts/run_learning_curve.py. For every size k
and draw r the forecasts of the 4 folds (= the 12 test cycles) are pooled and scored per
quantity and horizon on the origins with >= learning_curve.min_seen frames seen (raw target):
    R2 = 1 - SSE / SST,   skill = 1 - RMSE / RMSE_hold
Then mean ± SD over the 3 draws. Writes into --out:
    metrics.csv   one row per (fold or "all", k, r, model, test cycle or "all", quantity, horizon)
    summary.md    tables 1 - 3, the gains k 7 -> 9 and 3 -> 9, runs, failures
    learning_curve.png, timing.csv, failed.json
The result does not depend on the order of the folders (entries are sorted before pooling).
"""
import argparse
import json
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import pandas as pd

from droplet.config import load_config
from droplet.stage3 import learning_curve as LC

MODELS = ("ssm", "ridge", "hold")
SHORT = {"area_mm2": "area", "xc_mm": "xc", "yc_mm": "yc", "aspect": "aspect"}


def find_runs(dirs):
    """{(fold, k, r): done.json dict + 'pred': {model: path}} and the failures without done.json."""
    runs, failed, seen_at = {}, [], {}
    for d in dirs:
        for f in sorted(Path(d).rglob("runs/f*_k*_r*/done.json")):
            info = json.load(open(f))
            key = (int(info["fold"]), int(info["k"]), int(info["r"]))
            if key in runs:
                raise SystemExit(f"run {key} in two places: {seen_at[key]} and {f}")
            pred = {}
            for m in MODELS:
                hits = sorted(Path(d).rglob(f"predictions_{key[0]}_{key[1]}_{key[2]}_{m}.npz"))
                if len(hits) != 1:
                    raise SystemExit(f"run {key}: {len(hits)} files for model {m} under {d}")
                pred[m] = hits[0]
            # predictions at the monitored steps (fixed-step training; for the record only)
            for h in sorted(Path(d).rglob(f"predictions_{key[0]}_{key[1]}_{key[2]}_ssm_step*.npz")):
                pred[h.stem.split("_")[-1].replace("step", "ssm_step")] = h
            runs[key], seen_at[key] = {**info, "pred": pred}, f
        for f in sorted(Path(d).rglob("runs/f*_k*_r*/failed.json")):
            if not (f.parent / "done.json").exists():
                failed.append(json.load(open(f)))
    return runs, failed


def load_pred(path, min_seen):
    a = dict(np.load(path))
    keep = a["seen"] >= min_seen
    return {k: v[keep] for k, v in a.items()}


def length_groups(lc):
    """{group: [test cycles]} of learning_curve.length_groups; checked to be disjoint."""
    g = {k: list(v) for k, v in (lc.get("length_groups") or {}).items()}
    every = [s for v in g.values() for s in v]
    if len(every) != len(set(every)):
        raise SystemExit("learning_curve.length_groups: a cycle is in two groups")
    return g


def merge(dirs, lc):
    """(metrics DataFrame, runs DataFrame, failures) from the shard folders.
    Column `group`: "all" = the pooled score of every test cycle (and the per-cycle rows);
    a name of learning_curve.length_groups = pooled over the test cycles of that group."""
    Q, H, ms = lc["quantities"], lc["horizons"], int(lc["min_seen"])
    groups = length_groups(lc)
    group_of = {s: g for g, v in groups.items() for s in v}
    runs, failed = find_runs(dirs)
    every_test = sorted({s for info in runs.values() for s in info["test_cycles"]})
    missing = [s for s in every_test if groups and s not in group_of]
    if missing:
        raise SystemExit(f"test cycles in no length group: {missing}")
    rows, run_rows = [], []
    for key in sorted(runs):
        info = runs[key]
        run_rows.append({"fold": key[0], "k": key[1], "r": key[2], "seed": info["seed"],
                         "draw_seed": info["draw_seed"], "val_cycle": info["val_cycle"],
                         "train_cycles": ";".join(info["train_cycles"]),
                         "current_mix": info["current_mix"], "test_cycles": ";".join(info["test_cycles"]),
                         "train_frames": info["train_frames"], "train_windows": info["train_windows"],
                         "val_windows": info["val_windows"], "epochs": info["epochs"],
                         "shard": info["shard"], "queue": info["queue"], "gpu": info["gpu"],
                         "minutes": info["seconds"] / 60, "ssm_minutes": info["ssm_seconds"] / 60,
                         "ridge_seconds": info["ridge_seconds"],
                         "fixed_steps": info.get("fixed_steps", 0),
                         "ridge_edge": len(info.get("ridge_edge") or []),
                         "ridge_edge_cells": ";".join(info.get("ridge_edge") or [])})
    rdf = pd.DataFrame(run_rows)
    cache = {}

    def pred(key, m):
        if (key, m) not in cache:
            cache[(key, m)] = load_pred(runs[key]["pred"][m], ms)
        return cache[(key, m)]

    sizes = sorted({k for _, k, _ in runs})
    draws = sorted({r for _, _, r in runs})
    for k in sizes:
        for r in draws:
            keys = sorted(key for key in runs if key[1] == k and key[2] == r)
            if not keys:
                continue
            sub = rdf[(rdf.k == k) & (rdf.r == r)].sort_values("fold")
            pooled_info = {
                "train_cycles": " | ".join(f"f{f}: {t}" for f, t in zip(sub.fold, sub.train_cycles)),
                "val_cycle": " | ".join(f"f{f}: {v}" for f, v in zip(sub.fold, sub.val_cycle)),
                "current_mix": " | ".join(f"f{f}: {c}" for f, c in zip(sub.fold, sub.current_mix)),
                "train_frames": int(sub.train_frames.sum()), "train_windows": int(sub.train_windows.sum()),
                "n_folds": len(keys)}
            hold = LC.sort_entries(LC.concat([pred(key, "hold") for key in keys]))
            step_models = sorted({m for key in keys for m in runs[key]["pred"] if m.startswith("ssm_step")},
                                 key=lambda m: int(m[8:]))
            step_models = [m for m in step_models if all(m in runs[key]["pred"] for key in keys)]
            for m in list(MODELS) + step_models:
                p = LC.sort_entries(LC.concat([pred(key, m) for key in keys]))
                if not LC.same_entries(p, hold):
                    raise SystemExit(f"k {k} r {r} {m}: entries differ from hold")
                for gname, members in [("all", None)] + list(groups.items()):
                    in_g = np.ones(len(p["cycle"]), bool) if members is None else np.isin(p["cycle"], members)
                    for q in Q:
                        for h in H:
                            sel = in_g & (p["quantity"] == q) & (p["horizon"] == h)
                            rows.append({"fold": "all", "k": k, "r": r, **pooled_info, "model": m,
                                         "group": gname, "cycle": "all", "quantity": q, "horizon": h,
                                         **LC.r2_skill(p["y_true"][sel], p["y_pred"][sel], hold["y_pred"][sel])})
            for key in keys:                       # per test cycle
                info = runs[key]
                ph = pred(key, "hold")
                for m in MODELS:
                    p = pred(key, m)
                    for cy in sorted(set(p["cycle"])):
                        for q in Q:
                            for h in H:
                                sel = (p["cycle"] == cy) & (p["quantity"] == q) & (p["horizon"] == h)
                                rows.append({"fold": key[0], "k": k, "r": r,
                                             "train_cycles": ";".join(info["train_cycles"]),
                                             "val_cycle": info["val_cycle"], "current_mix": info["current_mix"],
                                             "train_frames": info["train_frames"],
                                             "train_windows": info["train_windows"], "n_folds": 1,
                                             "model": m, "group": "all", "length_group": group_of.get(cy, ""),
                                             "cycle": cy, "quantity": q, "horizon": h,
                                             **LC.r2_skill(p["y_true"][sel], p["y_pred"][sel], ph["y_pred"][sel])})
    return pd.DataFrame(rows), rdf, failed


# ---------------------------------------------------------------------------------- summary
def _pm(x):
    x = pd.Series(x, dtype=float).dropna()
    if x.empty:
        return "n/a"
    return f"{x.mean():.3f}" if len(x) == 1 else f"{x.mean():.3f} ± {x.std(ddof=1):.3f}"


def pooled(df, group="all"):
    """Pooled rows of one group ("all" = every test cycle)."""
    return df[(df.fold == "all") & (df.cycle == "all") & (df.group == group)]


def cell_mean(df, metric="r2", group="all"):
    """Mean over quantities x horizons, per (model, k, r) of the pooled rows of `group`."""
    a = pooled(df, group)
    return a.groupby(["model", "k", "r"])[metric].mean().reset_index()


def paired(cm, m1, m2, metric="r2"):
    """Per draw m1 - m2 (same k, r)."""
    a = cm[cm.model == m1].set_index(["k", "r"])[metric]
    b = cm[cm.model == m2].set_index(["k", "r"])[metric]
    return (a - b).dropna().reset_index()


def gain(cm, m, k_from, k_to, metric="r2"):
    a = cm[(cm.model == m) & (cm.k == k_to)].set_index("r")[metric]
    b = cm[(cm.model == m) & (cm.k == k_from)].set_index("r")[metric]
    return (a - b).dropna()


def group_tables(df, lc, ks):
    """Tables 4 and 5: pooled scores per length group of the test cycles."""
    groups = length_groups(lc)
    if not groups or not (df.group != "all").any():
        return []
    Q, H = lc["quantities"], lc["horizons"]
    names = ["all"] + list(groups)
    out = ["## Length groups of the test cycles", "",
           "Pooled over the test cycles of each group (same scoring as above). "
           + "; ".join(f"**{g}** ({len(v)}): {', '.join(s.replace('pk12_', '') for s in v)}"
                       for g, v in groups.items()) + ".", "",
           "Scored points per group (origins with ≥ %d frames seen, per quantity):" % lc["min_seen"], "",
           "| group | " + " | ".join(f"h{h}" for h in H) + " |", "|---|" + "---|" * len(H)]
    for g in names:
        a = pooled(df, g)
        a = a[(a.model == "hold") & (a.quantity == Q[0])]
        out.append(f"| {g} | " + " | ".join(
            str(int(a[a.horizon == h].n.max())) if (a.horizon == h).any() else "n/a" for h in H) + " |")
    out += ["", "## Table 4: R² averaged over the 16 cells, per length group", "",
            "| model | group | " + " | ".join(f"k = {k}" for k in ks) + " |", "|---|---|" + "---|" * len(ks)]
    cms = {g: cell_mean(df, "r2", g) for g in names}
    for m, lab in (("ssm", "SSM"), ("ridge", "ridge"), ("hold", "hold")):
        for g in names:
            c = cms[g]
            out.append(f"| {lab} | {g} | " + " | ".join(_pm(c[(c.model == m) & (c.k == k)].r2) for k in ks) + " |")
    for g in names:
        d = paired(cms[g], "ssm", "ridge")
        out.append(f"| SSM − ridge | {g} | " + " | ".join(_pm(d[d.k == k].r2) for k in ks) + " |")
    out += ["", "Skill, averaged over the 16 cells:", "",
            "| model | group | " + " | ".join(f"k = {k}" for k in ks) + " |", "|---|---|" + "---|" * len(ks)]
    css = {g: cell_mean(df, "skill", g) for g in names}
    for m, lab in (("ssm", "SSM"), ("ridge", "ridge")):
        for g in names:
            c = css[g]
            out.append(f"| {lab} | {g} | " + " | ".join(_pm(c[(c.model == m) & (c.k == k)].skill) for k in ks) + " |")
    for g in names:
        d = paired(css[g], "ssm", "ridge", "skill")
        out.append(f"| SSM − ridge | {g} | " + " | ".join(_pm(d[d.k == k].skill) for k in ks) + " |")
    kmax = max(ks)
    out += ["", f"## Table 5: R² per quantity, k = {kmax}, per length group", "",
            "| horizon | group | model | " + " | ".join(SHORT.get(q, q) for q in Q) + " |",
            "|---|---|---|" + "---|" * len(Q)]
    for h in (10, 20):
        if h not in H:
            continue
        for g in groups:
            a = pooled(df, g)
            a = a[(a.k == kmax) & (a.horizon == h)]
            for m, lab in (("ssm", "SSM"), ("ridge", "ridge"), ("hold", "hold")):
                out.append(f"| {h} | {g} | {lab} | " + " | ".join(
                    _pm(a[(a.model == m) & (a.quantity == q)].r2) for q in Q) + " |")
    out.append("")
    return out


def plot_by_length(df, lc, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = list(length_groups(lc))
    fig, axes = plt.subplots(1, len(groups), figsize=(5.5 * len(groups), 4.2), sharey=True, squeeze=False)
    for ax, g in zip(axes[0], groups):
        cm = cell_mean(df, "r2", g)
        for m, c, lab in (("ssm", "tab:blue", "SSM V0"), ("ridge", "tab:orange", "ridge")):
            s = cm[cm.model == m].groupby("k")["r2"]
            mu, sd = s.mean(), s.std(ddof=1).fillna(0)
            ax.plot(mu.index, mu.values, "o-", color=c, label=lab)
            ax.fill_between(mu.index, mu - sd, mu + sd, color=c, alpha=0.2, lw=0)
        hv = cm[cm.model == "hold"].r2.mean()
        ax.axhline(hv, color="0.4", ls="--", lw=1, label=f"hold ({hv:.2f})")
        n = len(length_groups(lc)[g])
        ax.set_title(f"{g} test cycles ({n}), ≥ {lc['min_seen']} frames seen", fontsize=9)
        ax.set_xlabel(k_label(lc))
        ax.set_xticks(sorted(cm.k.unique()))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0, 0].set_ylabel("R², mean of 16 cells (± SD over draws)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def k_label(lc):
    return ("k (cycles drawn; k − 1 train + 1 validation)" if lc.get("validation", True)
            else "k (cycles drawn, all train)")


def training_text(lc):
    if lc.get("validation", True):
        return ("k cycles = k − 1 training cycles + 1 validation cycle (early stopping, ridge penalty). ")
    m = lc.get("model") or {}
    return (f"All k drawn cycles train (no validation cycle). SSM: exactly {m.get('fixed_steps')} "
            f"optimiser steps for every k (batch {m.get('batch_size')}, lr {m.get('lr')} cosine to 0 at the "
            "last step), weights of the last step, no early stopping, no checkpoint selection. "
            "Ridge: fitted on the k cycles, penalty chosen by leaving out one training cycle at a time "
            f"(grid 10^{lc['ridge_alphas_log10'][0]:g} .. 10^{lc['ridge_alphas_log10'][1]:g}). ")


def step_table(df, ks):
    """Table 6: SSM R² (16-cell mean) at the monitored steps, per k and group."""
    sm = sorted({m for m in df.model.unique() if m.startswith("ssm_step")}, key=lambda m: int(m[8:]))
    if not sm:
        return []
    groups = [g for g in ("all", "long", "short") if (df.group == g).any()]
    out = ["## Table 6: SSM R² (mean of the 16 cells) at the monitored training steps", "",
           "Predictions saved during training at these steps; for the record only (nothing was "
           "selected on them). The last step = the final model.", "",
           "| group | k | " + " | ".join(f"step {m[8:]}" for m in sm) + " |", "|---|---|" + "---|" * len(sm)]
    for g in groups:
        cms = {m: cell_mean(df, "r2", g) for m in sm}
        for k in ks:
            out.append(f"| {g} | {k} | " + " | ".join(
                _pm(cms[m][(cms[m].model == m) & (cms[m].k == k)].r2) for m in sm) + " |")
    out.append("")
    return out


def compare_table(df, old, ks, label_old):
    """Table 7: this run vs an earlier one (16-cell mean R² per k and group)."""
    groups = [g for g in ("all", "long", "short") if (df.group == g).any() and (old.group == g).any()]
    out = [f"## Table 7: this run vs {label_old} (R², mean of the 16 cells; ± over draws)", "",
           "Δ = this run − earlier run, paired by fold, k and draw r (same subsets and test cycles).", "",
           "| model | group | " + " | ".join(f"k = {k}: before → now (Δ)" for k in ks) + " |",
           "|---|---|" + "---|" * len(ks)]
    for m, lab in (("ssm", "SSM"), ("ridge", "ridge")):
        for g in groups:
            a, b = cell_mean(old, "r2", g), cell_mean(df, "r2", g)
            cells = []
            for k in ks:
                x = a[(a.model == m) & (a.k == k)].set_index("r").r2
                y = b[(b.model == m) & (b.k == k)].set_index("r").r2
                cells.append(f"{_pm(x)} → {_pm(y)} ({_pm((y - x).dropna())})")
            out.append(f"| {lab} | {g} | " + " | ".join(cells) + " |")
    out.append("")
    return out


def write_summary(df, rdf, failed, lc, path, expected, old=None, label_old="the earlier run"):
    Q, H = lc["quantities"], lc["horizons"]
    ks = sorted(df.k.unique()) if len(df) else []
    title = "SSM V0" + (" (fixed steps)" if (lc.get("model") or {}).get("fixed_steps") else "")
    out = [f"# Learning curve — {title} vs ridge vs hold (package12, 12 test cycles)", "",
           f"4 folds × k ∈ {lc['ks']} × draws {lc['draws']}; each fold keeps 3 test cycles, the "
           "other 9 are its pool. For each (k, r) the forecasts of the 4 folds are pooled (12 test "
           f"cycles), raw target, origins with ≥ {lc['min_seen']} frames seen. "
           "R² = 1 − SSE/SST; skill = 1 − RMSE/RMSE_hold. Cells: mean ± SD over the draws r. "
           + training_text(lc) + f"Ridge: N = {lc['ridge_N']} frames, delta target, one model per quantity × horizon.",
           "", f"Runs found: {len(rdf)} of {expected}."
           + ("" if len(rdf) == expected else " **Pooled scores of incomplete (k, r) use fewer folds: see n_folds in metrics.csv.**"), ""]
    if len(df):
        cm = cell_mean(df, "r2")
        cs = cell_mean(df, "skill")
        d_r2 = paired(cm, "ssm", "ridge")
        d_sk = paired(cs, "ssm", "ridge", "skill")
        out += ["## Table 1: R² averaged over the 16 cells (4 quantities × horizons "
                + "/".join(map(str, H)) + ")", "",
                "| k | SSM | ridge | hold | SSM − ridge | skill SSM | skill ridge | SSM − ridge (skill) |",
                "|---|---|---|---|---|---|---|---|"]
        for k in ks:
            out.append(f"| {k} | {_pm(cm[(cm.model == 'ssm') & (cm.k == k)].r2)} | "
                       f"{_pm(cm[(cm.model == 'ridge') & (cm.k == k)].r2)} | "
                       f"{_pm(cm[(cm.model == 'hold') & (cm.k == k)].r2)} | "
                       f"{_pm(d_r2[d_r2.k == k].r2)} | {_pm(cs[(cs.model == 'ssm') & (cs.k == k)].skill)} | "
                       f"{_pm(cs[(cs.model == 'ridge') & (cs.k == k)].skill)} | {_pm(d_sk[d_sk.k == k].skill)} |")
        out.append("")
        gl = []
        for m, lab in (("ssm", "SSM"), ("ridge", "ridge")):
            a, b = gain(cm, m, 7, 9), gain(cm, m, 3, 9)
            gl.append(f"{lab}: k 7 → 9 {_pm(a)}, k 3 → 9 {_pm(b)}")
        out += ["Gain in the 16-cell mean R² (paired by draw r, mean ± SD over r): " + "; ".join(gl) + ".", ""]
        a = pooled(df)
        for h in (10, 20):
            if h not in H:
                continue
            out += [f"## Table 2: R² per quantity, horizon {h} frames", "",
                    "| k | " + " | ".join(f"{m} {SHORT.get(q, q)}" for q in Q for m in ("SSM", "ridge")) + " |",
                    "|" + "---|" * (1 + 2 * len(Q))]
            for k in ks:
                cells = []
                for q in Q:
                    for m in ("ssm", "ridge"):
                        cells.append(_pm(a[(a.model == m) & (a.k == k) & (a.quantity == q) & (a.horizon == h)].r2))
                out.append(f"| {k} | " + " | ".join(cells) + " |")
            hl = [f"{SHORT.get(q, q)} {_pm(a[(a.model == 'hold') & (a.quantity == q) & (a.horizon == h)].r2)}" for q in Q]
            out += ["", f"hold, horizon {h}: " + ", ".join(hl), ""]
        pc = df[(df.fold != "all") & (df.model == "ssm")]
        if len(pc):
            per = pc.groupby(["cycle", "fold", "k", "r"])["r2"].mean().reset_index()
            out += ["## Table 3: R² per test cycle, SSM (mean over the 16 cells; ± over draws)", "",
                    "| test cycle | fold | " + " | ".join(f"k = {k}" for k in ks) + " |",
                    "|---|---|" + "---|" * len(ks)]
            for (cy, f), g in per.groupby(["cycle", "fold"]):
                out.append(f"| {cy} | {f} | " + " | ".join(_pm(g[g.k == k].r2) for k in ks) + " |")
            out.append("")
            pr = df[(df.fold != "all") & (df.model == "ridge")].groupby(["cycle", "fold", "k", "r"])["r2"].mean().reset_index()
            out += ["Same for ridge:", "", "| test cycle | fold | " + " | ".join(f"k = {k}" for k in ks) + " |",
                    "|---|---|" + "---|" * len(ks)]
            for (cy, f), g in pr.groupby(["cycle", "fold"]):
                out.append(f"| {cy} | {f} | " + " | ".join(_pm(g[g.k == k].r2) for k in ks) + " |")
            out.append("")
        out += group_tables(df, lc, ks)
        out += step_table(df, ks)
        if old is not None and len(old):
            out += compare_table(df, old, ks, label_old)
    if len(rdf):
        ne = int((rdf.ridge_edge > 0).sum())
        cells = sorted({c for x in rdf.ridge_edge_cells for c in str(x).split(";") if c})
        out += [f"Ridge penalty on the edge of the grid: {ne} of {len(rdf)} runs"
                + (f" (cells: {', '.join(cells)}; {int(rdf.ridge_edge.sum())} run × cell in all)" if ne else "")
                + ".", ""]
        out += ["## Runs", "", "| fold | k | r | validation | training cycles | currents (A: cycles, subset) "
                "| train frames | train windows | epochs | minutes |", "|---|---|---|---|---|---|---|---|---|---|"]
        for _, x in rdf.sort_values(["fold", "r", "k"]).iterrows():
            out.append(f"| {x.fold} | {x.k} | {x.r} | {x.val_cycle} | {x.train_cycles.replace('pk12_', '')} "
                       f"| {x.current_mix} | {x.train_frames} | {x.train_windows} | {float(x.epochs):.4g} | {x.minutes:.1f} |")
        out += ["", "## Time", "", "| shard | queue | GPU | runs | minutes |", "|---|---|---|---|---|"]
        for (s, q, g), x in rdf.groupby(["shard", "queue", "gpu"]):
            out.append(f"| {s} | {q} | {g} | {len(x)} | {x.minutes.sum():.1f} |")
        out.append("")
    out += ["## Failed runs", "", "none" if not failed else "\n".join(
        f"- fold {f['fold']} k {f['k']} r {f['r']} (shard {f.get('shard')}): {f['error']}" for f in failed), ""]
    Path(path).write_text("\n".join(out))


def plot(df, lc, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = cell_mean(df)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for m, c, lab in (("ssm", "tab:blue", "SSM V0"), ("ridge", "tab:orange", "ridge")):
        g = cm[cm.model == m].groupby("k")["r2"]
        mu, sd = g.mean(), g.std(ddof=1).fillna(0)
        a1.plot(mu.index, mu.values, "o-", color=c, label=lab)
        a1.fill_between(mu.index, mu - sd, mu + sd, color=c, alpha=0.2, lw=0)
    hv = cm[cm.model == "hold"].r2.mean()
    a1.axhline(hv, color="0.4", ls="--", lw=1, label=f"hold ({hv:.2f})")
    a1.set_xlabel(k_label(lc))
    a1.set_ylabel("R², mean of 16 cells")
    a1.set_title("12 test cycles pooled, ≥ %d frames seen" % lc["min_seen"], fontsize=9)
    a1.set_xticks(sorted(cm.k.unique()))
    a1.legend(fontsize=8)
    a = pooled(df)
    a = a[(a.model == "ssm") & (a.horizon == 20)]
    for q, c in zip(lc["quantities"], ("tab:blue", "tab:green", "tab:red", "tab:purple")):
        g = a[a.quantity == q].groupby("k")["r2"]
        mu, sd = g.mean(), g.std(ddof=1).fillna(0)
        a2.plot(mu.index, mu.values, "o-", color=c, label=SHORT.get(q, q))
        a2.fill_between(mu.index, mu - sd, mu + sd, color=c, alpha=0.15, lw=0)
    a2.set_xlabel("k")
    a2.set_ylabel("R², horizon 20 frames")
    a2.set_title("SSM V0, horizon 20 frames", fontsize=9)
    a2.set_xticks(sorted(cm.k.unique()))
    a2.legend(fontsize=8)
    for ax in (a1, a2):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def timing_table(rdf):
    if rdf.empty:
        return rdf
    t = rdf[["shard", "queue", "gpu", "fold", "k", "r", "epochs", "train_windows", "minutes",
             "ssm_minutes", "ridge_seconds"]].copy()
    t.insert(0, "kind", "run")
    tot = t.groupby(["shard", "queue", "gpu"], as_index=False)["minutes"].sum()
    tot["kind"] = "total_per_gpu"
    return pd.concat([t, tot], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="output folders of the shards")
    ap.add_argument("--config", default="configs/package12.yaml")
    ap.add_argument("--out", help="default <paths.outputs>/<learning_curve.outputs of the variant>")
    ap.add_argument("--variant", help="learning_curve.variants.<name> (default: the first run)")
    ap.add_argument("--compare", help="metrics.csv of an earlier run, for table 7")
    args = ap.parse_args()
    cfg = load_config(_common.ROOT / args.config)
    import run_learning_curve
    lc = run_learning_curve.lc_cfg(cfg, args.variant)
    out = Path(args.out) if args.out else _common.ROOT / cfg["paths"]["outputs"] / lc.get("outputs", "learning_curve")
    out.mkdir(parents=True, exist_ok=True)
    df, rdf, failed = merge(args.dirs, lc)
    expected = len(lc["folds"]) * len(lc["ks"]) * len(lc["draws"])
    df.to_csv(out / "metrics.csv", index=False)
    timing_table(rdf).to_csv(out / "timing.csv", index=False)
    json.dump(failed, open(out / "failed.json", "w"), indent=2, default=str)
    old = None
    if args.compare:
        old = pd.read_csv(args.compare, low_memory=False)
        old = old[old.fold == "all"].assign(fold="all")
    write_summary(df, rdf, failed, lc, out / "summary.md", expected, old,
                  f"the earlier run ({Path(args.compare).parent.name})" if args.compare else "")
    if len(df):
        plot(df, lc, out / "learning_curve.png")
        if length_groups(lc):
            plot_by_length(df, lc, out / "learning_curve_by_length.png")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
