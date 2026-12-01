"""Stage III: train/evaluate Physics-SSM and the LSTM / PINN references.

    # withheld-cycle protocol on the real descriptor tables in outputs/descriptors
    python scripts/03_train.py --protocol cycles --models ssm lstm pinn
    # cross-condition, leave one level of a parameter out
    python scripts/03_train.py --protocol lolo --param wire_feed_mm_s
    # tables with ONE cycle each (configs/package12.yaml): the split is by table
    python scripts/03_train.py --config configs/package12.yaml --protocol cycles --no-physics \
        [--test-stems A B --val-stems C]
    # pipeline check on SYNTHETIC data (no experimental data needed)
    python scripts/03_train.py --synthetic --small --epochs 5 --seeds 0

History, horizons, purge ... are real seconds in the config, converted with video.capture_fps.
--small only shrinks the network; it never shortens the history or the horizons.
"""
import argparse
import json

import _common  # noqa: F401
import numpy as np
import pandas as pd

from droplet.config import capture_fps, load_config, resolve_time
from droplet.io import BASELINE_METHODS, LABEL_METHOD, load_conditions, read_descriptor_meta
from droplet.materials import get_material
from droplet.stage3.dataset import VideoSeries
from droplet.stage3.train import save_json, score, train_model
from droplet.validation.splits import (TEST, TRAIN, VAL, cycle_split, leave_one_level_out,
                                       one_cycle_per_table, table_split, video_holdout)

SMALL = dict(d_model=32, n_layers=2, d_state=8, batch_size=16, lr=3e-3)   # network size only
# The simulator has its own clock (60 frames/s, cycles of ~0.35 s), so the synthetic check uses
# its own durations; they are converted to frames exactly like the real ones.
SYNTHETIC_TIME = dict(history_s=3.0, horizons_s=[0.5, 1.0, 2.0], supervised_s=1.0,
                      window_hop_s=0.25, mass_min_horizon_s=0.5)


def load_real(cfg):
    root = _common.ROOT / cfg["paths"]["outputs"]
    cond = load_conditions(_common.ROOT / cfg["paths"]["conditions"])
    tables, scale, method = {}, {}, {}
    for f in sorted((root / "descriptors").glob("*.csv")):
        meta = read_descriptor_meta(f)
        if meta.get("method") in BASELINE_METHODS:
            raise SystemExit(f"{f} comes from the classical baseline segmentation; its "
                             "descriptors are not valid training data. Re-extract with "
                             "scripts/01_extract.py --method unet.")
        scale[f.stem] = float(meta.get("mm_per_px", np.nan))
        method[f.stem] = meta.get("method")
        tables[f.stem] = pd.read_csv(f)
    missing = [s for s in tables if s not in cond.index]
    if not tables:
        raise SystemExit(f"no descriptor tables in {root / 'descriptors'} (classical baseline "
                         "tables under outputs/baseline_classical/ are deliberately not used)")
    if missing:
        raise SystemExit(f"videos missing from the conditions table: {missing}")
    cond = cond.loc[list(tables)].copy()
    cond["mm_per_px"] = pd.Series(scale)      # NaN = table in pixels -> physics is refused
    cond["method"] = pd.Series(method)
    return cond, tables


def load_synthetic(cfg, n_frames):
    from droplet.synthetic import SYNTHETIC_FPS, synthetic_grid
    cfg["video"]["capture_fps"] = SYNTHETIC_FPS
    cfg["model"].update(SYNTHETIC_TIME)
    cfg["splits"]["purge_s"] = None
    resolve_time(cfg)
    mat = get_material("steel_er70s6")
    cond, tables = synthetic_grid(mat, n_frames)
    cond["material"] = "steel_er70s6"
    cond["mm_per_px"] = 1.0                   # the simulator writes mm directly
    return cond, tables


def describe_tables(split):
    names = {TRAIN: "train", VAL: "val", TEST: "test"}
    return "; ".join(f"{names[k]} ({sum(v == k for v in split.values())}): "
                     f"{[s for s, v in split.items() if v == k]}" for k in (TRAIN, VAL, TEST))


def whole_table_split(cond, tables, cfg, test_stems=None, val_stems=None):
    """{stem: split} for the withheld-cycle protocol, or None when the tables are split inside.

    Tables that each hold a single cycle are split by TABLE: test / val are --test-stems /
    --val-stems, else splits.test_stems / splits.val_stems of the config, else one recording per
    condition (video_holdout). Every other table trains as a whole; nothing is cut in a cycle."""
    sp = cfg["splits"]
    test = test_stems if test_stems is not None else sp.get("test_stems")
    val = val_stems if val_stems is not None else sp.get("val_stems")
    by_table = one_cycle_per_table(tables)
    if test or val:
        try:
            split = table_split(list(tables), test or [], val or [])
        except ValueError as e:
            raise SystemExit(f"--test-stems / --val-stems: {e}")
        if not by_table:      # tables with several cycles: only the named ones are whole tables
            return {s: v for s, v in split.items() if v != TRAIN}
        return split
    if not by_table:
        return None
    key = [c for c in cfg["model"]["control_inputs"] if c in cond and cond[c].notna().any()]
    split = {s: TRAIN for s in tables}
    split.update(video_holdout(cond, key) if key else {})
    if TEST not in split.values():
        raise SystemExit("every table holds one cycle, so the split is by table, but no test "
                         "table could be chosen: name them with --test-stems (and --val-stems)")
    return split


def lolo_table_split(tables, train, test, cfg):
    """Leave-one-level-out on one-cycle tables: validation = whole tables of the training levels
    (splits.val_stems that are in training, else the last training table)."""
    val = [s for s in (cfg["splits"].get("val_stems") or []) if s in train] or sorted(train)[-1:]
    if len(train) < 2:
        val = []
    return {s: TEST if s in test else VAL if s in val else TRAIN for s in tables}


def ablation_splits(cond, tables, cfg, lolo_param=None):
    """Whole-table splits of the ablation (one cycle per table): {name: {stem: split}}.
        cycles                       the withheld cycles of splits.test_stems / val_stems
        lolo_<param>=<level>         leave one level of `lolo_param` out (lolo_table_split)"""
    out = {"cycles": whole_table_split(cond, tables, cfg)}
    if out["cycles"] is None:
        raise SystemExit("the ablation needs tables of one cycle each (split by table)")
    if lolo_param:
        for p, lv, tr, te in leave_one_level_out(cond, [lolo_param]):
            out[f"lolo_{p}={lv:g}"] = lolo_table_split(tables, tr, te, cfg)
    return out


def build_videos(cond, tables, cfg, video_split=None, quiet=False):
    mcfg, sp = cfg["model"], cfg["splits"]
    vids = []
    for s, df in tables.items():
        c = cond.loc[s]
        mat = get_material(c["material"] if isinstance(c.get("material"), str) else cfg["material"])
        if video_split is not None and s in video_split:
            split = np.full(len(df), video_split[s])
        else:
            split = cycle_split(df["cycle"].to_numpy(), sp["fractions"], sp["mode"],
                                sp["purge_frames"])
        phys = {"vw_mm_s": c.get("wire_feed_mm_s", np.nan), "dw_mm": c.get("wire_diameter_mm", np.nan),
                "rho": mat.rho, "sigma": mat.sigma, "fps": capture_fps(cfg),
                "mm_per_px": c.get("mm_per_px", np.nan)}
        vids.append(VideoSeries.from_frames(
            s, df, c.to_dict(), mcfg["control_inputs"], split, phys,
            pendant_if_gap_unknown=mcfg.get("pendant_if_gap_unknown", False),
            pendant_from_mask=c.get("method") == LABEL_METHOD))
        v = vids[-1]
        ctrl = {k: (None if np.isnan(x) else x) for k, x in zip(mcfg["control_inputs"], v.u[0])}
        if not quiet:
            print(f"{s}: {len(df)} frames = {len(df) / capture_fps(cfg):.3f} s, "
                  f"{int(v.transfer.sum())} transfers, pendant {100 * v.pendant.mean():.1f} %, "
                  f"split train/val/test/purged = {[int((v.split == k).sum()) for k in (0, 1, 2, -1)]}, "
                  f"controls (None = masked) {ctrl}")
    return vids


PHYSICS_MODELS = ("ssm", "pinn")          # models trained with L_mass / L_detach by default
PHYSICS_FIELDS = {
    "mm_per_px": "descriptor table is in PIXELS (no wire_diameter_mm when it was extracted)",
    "wire_diameter_mm": "missing in data/conditions.csv",
    "wire_feed_mm_s": "missing in data/conditions.csv",
}


def missing_physics_inputs(cond):
    """{video: [field, ...]} for everything the physics losses need and do not have."""
    out = {}
    for s, row in cond.iterrows():
        miss = [k for k in PHYSICS_FIELDS if not np.isfinite(pd.to_numeric(row.get(k), errors="coerce"))]
        if miss:
            out[s] = miss
    return out


def require_physics_inputs(cond, models):
    """Stop (never switch physics off silently) when it cannot be evaluated."""
    miss = missing_physics_inputs(cond)
    if not miss:
        return
    lines = [f"  {s}: {k} -- {PHYSICS_FIELDS[k]}" for s, ks in miss.items() for k in ks]
    raise SystemExit(
        f"Cannot train {[m for m in models if m in PHYSICS_MODELS]} with the physics losses:\n"
        + "\n".join(lines)
        + "\nFill in data/conditions.csv and re-extract the descriptors, or re-run this command "
          "with --no-physics (data loss only).")


def run(kinds, vids, cfg, seeds, out_dir, tag, epochs, use_physics=None, device=None, cycle_rows=None):
    rows = []
    for kind in kinds:
        for seed in seeds:
            r = train_model(kind, vids, cfg["model"], seed, out_dir / tag, max_epochs=epochs,
                            use_physics=use_physics, device=device)
            m = score(r["model"], r["datasets"][TEST], r["scalers"][0], cfg["model"])
            if not m:
                print(f"WARNING [{kind}] {tag}: the test split has no frames (too few transfer "
                      "cycles for the split fractions) -> no test metrics for this run")
            save_json({"result": r["result"], "test": m}, out_dir / tag / f"{kind}_seed{seed}.json")
            rows.append({"tag": tag, "model": kind, "seed": seed, **{
                k: v for k, v in m.items() if isinstance(v, (int, float))},
                "windows_train": r["result"]["windows"]["train"],
                "windows_val": r["result"]["windows"]["val"],
                "windows_test": r["result"]["windows"]["test"],
                "tte_median": m.get("transfer_time", {}).get("median_frames"),
                "tte_n_events": m.get("transfer_time", {}).get("n_events"),
                "val_empty": r["result"]["val_empty"]})
            print(json.dumps(rows[-1], default=float))
            if cycle_rows is not None:
                cycle_rows += [{"tag": tag, "model": kind, "seed": seed, **c} for c in m.get("per_cycle", [])]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--protocol", choices=["cycles", "lolo"], default="cycles")
    ap.add_argument("--param", nargs="+", default=["wire_feed_mm_s", "current_A", "wire_height_mm"])
    ap.add_argument("--models", nargs="+", default=["ssm", "lstm", "pinn"])
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--small", action="store_true", help="small model for CPU smoke runs")
    ap.add_argument("--frames", type=int, default=2000, help="frames per synthetic video")
    ap.add_argument("--no-physics", action="store_true",
                    help="data loss only for every model (required while the descriptors are "
                         "uncalibrated, i.e. still in pixels)")
    ap.add_argument("--device", default="auto", help="cpu | cuda | auto (cuda when available)")
    ap.add_argument("--test-stems", nargs="+", help="tables held out whole for test")
    ap.add_argument("--val-stems", nargs="+", help="tables held out whole for validation")
    args = ap.parse_args()
    physics = False if args.no_physics else None   # None -> on for ssm/pinn, off for lstm
    cfg = load_config(args.config)
    if args.small:
        cfg["model"].update(SMALL)
    seeds = args.seeds if args.seeds is not None else cfg["model"]["seeds"]
    cond, tables = load_synthetic(cfg, args.frames) if args.synthetic else load_real(cfg)
    m = cfg["model"]
    print(f"time base {capture_fps(cfg):g} frames/s: history {m['history']} frames, horizons "
          f"{m['horizons_frames']}, supervised {m['supervised_steps']}, window hop {m['window_hop']}, "
          f"purge {cfg['splits']['purge_frames']}, mass horizons >= {m['mass_min_horizon_frames']}")
    if not args.no_physics and any(m in PHYSICS_MODELS for m in args.models):
        require_physics_inputs(cond, args.models)
    out = _common.ROOT / cfg["paths"]["outputs"] / ("stage3_synthetic" if args.synthetic else "stage3")
    rows, cycle_rows = [], []
    by_table = one_cycle_per_table(tables)
    if args.protocol == "cycles":
        split = whole_table_split(cond, tables, cfg, args.test_stems, args.val_stems)
        if split is None:       # tables with several cycles: one recording per condition held out
            key = [c for c in cfg["model"]["control_inputs"] if c in cond]
            split = {s: v for s, v in video_holdout(cond, key).items() if v != TRAIN}
        elif by_table:
            print("one cycle per table -> split by TABLE. " + describe_tables(split))
        vids = build_videos(cond, tables, cfg, split)
        rows += run(args.models, vids, cfg, seeds, out, "cycles", args.epochs, physics, args.device, cycle_rows)
    else:
        for p, lv, tr, te in leave_one_level_out(cond, args.param):
            if by_table:        # validation = whole tables of the training levels
                split = lolo_table_split(tables, tr, te, cfg)
                print(f"lolo {p}={lv:g}, one cycle per table -> split by TABLE. " + describe_tables(split))
                vids = build_videos(cond, tables, cfg, split)
            else:
                split = {**{s: TRAIN for s in tr}, **{s: TEST for s in te}}
                vids = build_videos(cond, tables, cfg, split)
                # validation for early stopping: cycle split inside the training videos
                for v in vids:
                    if v.name in tr:
                        cs = cycle_split(v.cycle, (0.85, 0.15, 0.0), "contiguous", cfg["splits"]["purge_frames"])
                        v.split = cs
            rows += run(args.models, vids, cfg, seeds, out, f"lolo_{p}={lv:g}", args.epochs, physics,
                        args.device, cycle_rows)
    df = pd.DataFrame(rows)
    df.to_csv(out / f"summary_{args.protocol}.csv", index=False)
    pd.DataFrame(cycle_rows).to_csv(out / f"per_cycle_{args.protocol}.csv", index=False)
    num = df.select_dtypes("number").columns.drop("seed", errors="ignore")
    if len(num) == 0:
        print("no test metrics to summarise")
        return
    print(df.groupby(["tag", "model"])[list(num)].agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()
