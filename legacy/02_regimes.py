"""LEGACY -- not part of the pipeline since 2026-11-23 (scope: droplet state + droplet behaviour
forecast only). Window statistics, rule-suggested regimes, GP classifier and regime map, kept
for reference. Window / hop are in FRAMES (defaults 60 / 30 as when it was written).

    python legacy/02_regimes.py [--fit] [--baseline]
"""
import argparse
import json

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from droplet.config import capture_fps, load_config
from droplet.io import CONTROL_COLUMNS, load_conditions, stage_root
from droplet.materials import get_material
from legacy.stage2.gp import RegimeGP, regime_map
from legacy.stage2.rules import suggest_all
from legacy.stage2.windows import window_stats
from sklearn.metrics import f1_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--fit", action="store_true", help="fit the GP on the reviewed `regime` labels")
    ap.add_argument("--baseline", action="store_true",
                    help="use the classical reference tables in outputs/baseline_classical/")
    args = ap.parse_args()
    cfg = load_config(args.config)
    R = {"window": 60, "hop": 30, "uncertain_below": 0.6, **(cfg.get("regimes") or {})}
    root = ROOT / cfg["paths"]["outputs"]
    if args.baseline:
        root = stage_root(root, "classical")
        print("NOTE: classical baseline tables -- regime labels from them are not results")
    cond = load_conditions(ROOT / cfg["paths"]["conditions"])
    out = root / "regimes"
    out.mkdir(parents=True, exist_ok=True)
    allw = []
    for f in sorted((root / "descriptors").glob("*.csv")):
        s = f.stem
        df = pd.read_csv(f)
        c = cond.loc[s] if s in cond.index else pd.Series(dtype=float)
        mat = get_material(c.get("material") if isinstance(c.get("material"), str) else cfg["material"])
        dw = c.get("wire_diameter_mm")
        dw = float(dw) if pd.notna(dw) else None
        wp = out / f"{s}_windows.csv"
        if args.fit and wp.exists():
            win = pd.read_csv(wp)              # keep the operator-reviewed labels
        else:
            win = suggest_all(window_stats(df, capture_fps(cfg), R["window"], R["hop"], dw, mat), dw)
            win.to_csv(wp, index=False)
        win["stem"] = s
        for k in CONTROL_COLUMNS:
            win[k] = c.get(k, np.nan)
        allw.append(win)
        print(s, win["regime_suggested"].value_counts().to_dict())
    if not allw:
        raise SystemExit(f"no descriptor tables in {root / 'descriptors'}; run 01_extract.py "
                         "with a learned segmenter (--method unet) first, or pass --baseline")
    W = pd.concat(allw, ignore_index=True)
    W = W[W["regime"] != "unlabelled"]
    if not args.fit:
        return
    if W["regime"].nunique() < 2:
        raise SystemExit("need >= 2 regime classes to fit the GP")
    # leave-one-video-out evaluation, then a final fit on everything
    preds = []
    for s in W["stem"].unique():
        tr, te = W[W["stem"] != s], W[W["stem"] == s]
        if tr["regime"].nunique() < 2:
            continue
        gp = RegimeGP(uncertain_below=R["uncertain_below"]).fit(tr, tr["regime"])
        preds.append(gp.predict(te).assign(true=te["regime"].values))
    res = {}
    if preds:
        P = pd.concat(preds)
        res["lovo_macro_f1"] = float(f1_score(P["true"], P["regime_pred"], average="macro", zero_division=0))
        res["uncertain_frac"] = float(P["uncertain"].mean())
    gp = RegimeGP(uncertain_below=R["uncertain_below"]).fit(W, W["regime"])
    res["ard_length_scales"] = gp.length_scales().to_dict()
    regime_map(W, gp.predict(W)).to_csv(out / "regime_map.csv")
    json.dump(res, open(out / "gp_report.json", "w"), indent=2, default=float)
    print(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
