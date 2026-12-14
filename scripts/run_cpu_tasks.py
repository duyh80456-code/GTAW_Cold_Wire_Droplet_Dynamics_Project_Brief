"""CPU tasks of the experiment wave (Kaggle notebook without accelerator).

a1  mass balance under the calibration of the Cranfield campaign (assumption, not measured on
    the package: the bundle has no wire in its masks). Every pk12 table is in pixels of the
    original frames; with 0.0179 mm/px across and 0.0253 mm/px along the image vertical
    (45-degree view) and 1500 fps, the nominal volume of revolution (px^3, vertical axis) is
    V_mm3 = V_px3 * 0.0179^2 * 0.0253. Its growth rate while the droplet hangs (between two
    transfers, before the bridge) is compared with the wire supply pi d^2 / 4 * v_w for
    v_w = 25 mm/s (1.5 m/min) and 1.5 mm/s, d = 1.2 mm.
c4  linear baseline in the latent space of the package authors: PCA of the low-resolution SDF
    (s1_pca.py: SVD of the flattened SDF), K = 10, fitted on the 11 other cycles for every
    left-out cycle; ridge on N = 150 frames of history of the 10 latents per horizon (penalty by
    leaving one of the 11 training cycles out), hold = last latent. Scores at h = 1, 10, 20, 40:
    skill_An = 1 - RMSE(all latents) / RMSE_hold(all latents), the metrics of the two papers
    (accuracy = 1 - RMSE / range, Pearson correlation; per latent, averaged) and R2.

    python scripts/run_cpu_tasks.py a1 --out /kaggle/working/cpu
    python scripts/run_cpu_tasks.py c4 --npz .../aligned.npz --out /kaggle/working/cpu
"""
import argparse
import importlib
import json
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import pandas as pd

from droplet.config import load_config
from droplet.stage3.baselines import ALPHAS

T3 = importlib.import_module("03_train")
MM_X, MM_Y, FPS, D_WIRE = 0.0179, 0.0253, 1500.0, 1.2


def a1(cfg, args):
    cond, tables = T3.load_real(cfg)
    supply = {v: np.pi * D_WIRE ** 2 / 4 * v for v in (25.0, 1.5)}       # mm^3/s
    rows = []
    for s, df in sorted(tables.items()):
        V = df["volume_mm3"].to_numpy(float) * MM_X ** 2 * MM_Y            # px^3 -> mm^3 (assumed)
        tr = np.where(df["transfer"].to_numpy() > 0)[0]
        edges = [0, *tr.tolist(), len(df)]
        for a, b in zip(edges[:-1], edges[1:]):
            seg = np.arange(a, b)
            seg = seg[np.isfinite(V[seg]) & (V[seg] > 0)]
            if len(seg) < 20:
                continue
            peak = seg[np.argmax(V[seg])]                                  # growth: start .. peak
            g = seg[seg <= peak]
            if len(g) < 10:
                continue
            t = g / FPS
            slope = float(np.polyfit(t, V[g], 1)[0])
            rows.append({"cycle": s, "current_A": float(cond.loc[s, "current_A"]),
                         "frames": int(len(df)), "seg_start": int(a), "seg_end": int(b),
                         "growth_frames": int(len(g)), "growth_s": float(len(g) / FPS),
                         "V_start_mm3": float(V[g[0]]), "V_peak_mm3": float(V[peak]),
                         "dVdt_mm3_s": slope,
                         "ratio_to_supply_25mm_s": slope / supply[25.0],
                         "ratio_to_supply_1.5mm_s": slope / supply[1.5]})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "a1_mass_balance.csv", index=False)
    summ = {"assumption": f"{MM_X} mm/px across, {MM_Y} mm/px vertical, {FPS} fps, wire {D_WIRE} mm",
            "supply_mm3_s": supply, "segments": len(df),
            "dVdt_median": float(df["dVdt_mm3_s"].median()) if len(df) else None,
            "ratio_25_median": float(df["ratio_to_supply_25mm_s"].median()) if len(df) else None,
            "ratio_25_iqr": [float(df["ratio_to_supply_25mm_s"].quantile(q)) for q in (0.25, 0.75)] if len(df) else None,
            "ratio_1.5_median": float(df["ratio_to_supply_1.5mm_s"].median()) if len(df) else None}
    json.dump(summ, open(out / "a1_summary.json", "w"), indent=2)
    print(df.round(3).to_string())
    print(json.dumps(summ, indent=2))


def _lags(z, N):
    """(n - N + 1, (N - 1) * K) lag differences z(t - k) - z(t), origins t = N - 1 .. n - 1."""
    t = np.arange(N - 1, len(z))
    k = np.arange(1, N)
    return t, (z[t[:, None] - k[None]] - z[t][:, None]).reshape(len(t), -1)


def c4(cfg, args):
    z = np.load(args.npz, allow_pickle=False)
    names, cyc = [str(s) for s in z["names"]], z["cyc"]
    X = z["sdf_lr"].reshape(len(cyc), -1).astype(np.float32)
    K, N, H = 10, 150, [1, 10, 20, 40]
    rows, perlat = [], []
    for ci, name in enumerate(names):
        tr = cyc != ci
        mu = X[tr].mean(0)
        _, _, Vt = np.linalg.svd(X[tr] - mu, full_matrices=False)
        Z = (X - mu) @ Vt[:K].T                                            # (frames, K) latents
        others = [c for c in range(len(names)) if c != ci and (cyc == c).sum() > N + max(H)]
        for h in H:
            parts = []
            for c in others:
                zc = Z[cyc == c]
                t, F = _lags(zc, N)
                ok = t + h < len(zc)
                parts.append((F[ok], zc[t[ok] + h] - zc[t[ok]]))
            # penalty by leaving one training cycle out (pooled SSE), then fit on all
            sse = np.zeros(len(ALPHAS))
            for j in range(len(parts)):
                Xa = np.concatenate([p[0] for i, p in enumerate(parts) if i != j])
                Ya = np.concatenate([p[1] for i, p in enumerate(parts) if i != j])
                mx, my = Xa.mean(0), Ya.mean(0)
                w, V = np.linalg.eigh((Xa - mx).T @ (Xa - mx))
                w = np.clip(w, 0, None)
                VtB = V.T @ ((Xa - mx).T @ (Ya - my))
                P = (parts[j][0] - mx) @ V
                for ai, a in enumerate(ALPHAS):
                    sse[ai] += ((P @ (VtB / (w + a)[:, None]) + my - parts[j][1]) ** 2).sum()
            a = ALPHAS[int(np.argmin(sse))]
            Xa = np.concatenate([p[0] for p in parts])
            Ya = np.concatenate([p[1] for p in parts])
            mx, my = Xa.mean(0), Ya.mean(0)
            Wt = np.linalg.solve((Xa - mx).T @ (Xa - mx) + a * np.eye(Xa.shape[1]), (Xa - mx).T @ (Ya - my))
            zc = Z[cyc == ci]
            if len(zc) <= N + h:
                continue
            t, F = _lags(zc, N)
            ok = t + h < len(zc)
            t, F = t[ok], F[ok]
            y = zc[t + h]
            pr = zc[t] + (F - mx) @ Wt + my
            ho = zc[t]
            rm, rh = np.sqrt(np.mean((y - pr) ** 2)), np.sqrt(np.mean((y - ho) ** 2))
            for name_m, p in (("ridge", pr), ("hold", ho)):
                e = np.sqrt(np.mean((y - p) ** 2, 0))
                rng = y.max(0) - y.min(0)
                corr = [np.corrcoef(y[:, k], p[:, k])[0, 1] if p[:, k].std() > 0 else np.nan for k in range(K)]
                r2 = 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
                perlat.append({"cycle": name, "h": h, "model": name_m,
                               "acc": float(np.mean(1 - e / rng)), "corr": float(np.nanmean(corr)),
                               "r2": float(np.mean(r2)), "n": int(len(t))})
            rows.append({"cycle": name, "h": h, "n": int(len(t)), "alpha": float(a),
                         "rmse_ridge": float(rm), "rmse_hold": float(rh), "skill_An": float(1 - rm / rh)})
        print(name, "done", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df, dl = pd.DataFrame(rows), pd.DataFrame(perlat)
    df.to_csv(out / "c4_ridge_latent_skill.csv", index=False)
    dl.to_csv(out / "c4_ridge_latent_metrics.csv", index=False)
    print(df.groupby("h")[["skill_An"]].agg(["mean", "median"]).round(3).to_string())
    print(dl.groupby(["h", "model"])[["acc", "corr", "r2"]].mean().round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["a1", "c4"])
    ap.add_argument("--config", default="configs/package12.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--npz")
    args = ap.parse_args()
    cfg = load_config(_common.ROOT / args.config)
    {"a1": a1, "c4": c4}[args.task](cfg, args)


if __name__ == "__main__":
    main()
