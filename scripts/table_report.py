"""Sanity report of one descriptor table: transfers, time base, calibration, mass balance.

    python scripts/table_report.py ["No 26 1500 mms 35mms"]      # default: every table

For every table in outputs/descriptors it prints
  * the transfers with the area ratio  median(5 valid frames after) / median(5 valid frames before)
  * the transfer frequency in real time (video.capture_fps)
  * mm_per_px
  * the measured growth rate dV/dt between consecutive transfers (least-squares slope of
    volume_mm3 over the valid frames) against the wire feed  v_w * pi * d_w^2 / 4
  * the fraction of pendant frames
It only reads; it never changes a table or data/conditions.csv.
"""
import argparse
import json

import _common  # noqa: F401
import numpy as np
import pandas as pd

from droplet.config import capture_fps, load_config
from droplet.io import LABEL_METHOD, load_conditions, read_descriptor_meta


def area_ratio(area, t, k=5, reach=75):
    """median of the first k valid areas from t on / median of the last k valid areas before t."""
    before = area[max(t - reach, 0):t]
    after = area[t:t + reach]
    before, after = before[np.isfinite(before)][-k:], after[np.isfinite(after)][:k]
    if not len(before) or not len(after):
        return np.nan
    return float(np.median(after) / np.median(before))


def growth_rates(df, fps, settle=10):
    """[(first frame, last frame, slope in volume units / s, valid frames)] between transfers."""
    ev = np.where(df["transfer"].to_numpy() > 0)[0]
    v = df["volume_mm3"].to_numpy(float)
    out = []
    for a, b in zip(ev[:-1], ev[1:]):
        i = np.arange(a + settle, b)                 # skip the frames right after the detachment
        ok = np.isfinite(v[i])
        if ok.sum() < 20:
            continue
        out.append((int(i[0]), int(i[-1]), float(np.polyfit(i[ok] / fps, v[i][ok], 1)[0]), int(ok.sum())))
    return out


def report(csv, cfg, cond):
    s, fps = csv.stem, capture_fps(cfg)
    df, meta = pd.read_csv(csv), read_descriptor_meta(csv)
    n = len(df)
    area = df["area_mm2"].to_numpy(float)
    scale = float(meta.get("mm_per_px", np.nan))
    unit = "mm" if np.isfinite(scale) else "px"
    ev = np.where(df["transfer"].to_numpy() > 0)[0]
    evi = meta.get("events", {})
    # ratios computed at import time on every frame with a mask (the table is NaN on review frames)
    stored = dict(zip(evi.get("transfer_frames", []), evi.get("area_after_over_before", [])))
    ok = df["valid"].to_numpy() > 0
    res = {"video": s, "method": meta.get("method"), "frames": n, "duration_s": n / fps,
           "mm_per_px": scale, "units": unit, "valid_frac": float((df["valid"] > 0).mean()),
           "transfers": [{"frame": int(t), "t_s": round(t / fps, 4),
                          "area_after_over_before": stored.get(int(t), round(area_ratio(area, t), 3)),
                          "in_review_stretch": int(t) in evi.get("transfers_in_review_frames", []),
                          f"q_transfer_{unit}3": round(float(df["q_transfer_mm3"].iloc[t]), 3)} for t in ev],
           "transfers_in_review": evi.get("transfers_in_review"),
           "transfer_rate_hz": len(ev) / (n / fps),
           f"largest_droplet_{unit}": {
               "d_eq": round(float(df.loc[ok, "d_eq_mm"].max()), 3),
               "d_eq_p99": round(float(df.loc[ok, "d_eq_mm"].quantile(0.99)), 3),
               "frame": int(df.loc[ok, "d_eq_mm"].idxmax()),
               f"area_{unit}2": round(float(df.loc[ok, "area_mm2"].max()), 3),
               f"volume_{unit}3": round(float(df.loc[ok, "volume_mm3"].max()), 3)},
           "interval_s": [round(float(d) / fps, 4) for d in np.diff(ev)]}
    if meta.get("method") == LABEL_METHOD:
        pend = (df["valid"].to_numpy() > 0) & (np.nan_to_num(area) > 0)
        res["pendant_rule"] = "valid mask with area > 0"
    else:
        pend = (df["valid"].to_numpy() > 0) & (df["gap_mm"].to_numpy(float) > 0)
        res["pendant_rule"] = "gap_mm > 0"
    res["pendant_frac"] = float(pend.mean())
    c = cond.loc[s] if s in cond.index else {}
    vw = pd.to_numeric(c.get("wire_feed_mm_s", np.nan), errors="coerce")
    dw = pd.to_numeric(c.get("wire_diameter_mm", np.nan), errors="coerce")
    feed = float(vw * np.pi * dw ** 2 / 4) if np.isfinite(vw) and np.isfinite(dw) else np.nan
    res["feed_mm3_s"] = feed
    rates = growth_rates(df, fps)
    res["growth_between_transfers"] = [
        {"frames": [a, b], "valid_frames": k, f"dV_dt_{unit}3_s": round(r, 2),
         "ratio_to_feed": round(r / feed, 3) if unit == "mm" and np.isfinite(feed) else None}
        for a, b, r, k in rates]
    ratios = [g["ratio_to_feed"] for g in res["growth_between_transfers"] if g["ratio_to_feed"] is not None]
    res["mass_ratio_median"] = float(np.median(ratios)) if ratios else None
    print(json.dumps(res, indent=2, default=float))
    if res["mass_ratio_median"] is None:
        why = [k for k, v in (("mm_per_px (table in pixels)", scale), ("wire_feed_mm_s", vw),
                              ("wire_diameter_mm", dw)) if not np.isfinite(v)]
        print(f"-> {s}: mass-balance ratio not available"
              + (f", missing: {why}" if why else ": fewer than two transfers with 20 valid frames between them"))
    elif not 0.2 <= res["mass_ratio_median"] <= 5:
        print(f"-> {s}: measured dV/dt is {res['mass_ratio_median']:.2f} x the wire feed (more than a "
              "factor 5 off). Check wire_feed_mm_s / wire_diameter_mm, capture_fps and the calibration; "
              "L_mass will fight the data until this is understood.")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stems", nargs="*")
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cond = load_conditions(_common.ROOT / cfg["paths"]["conditions"])
    root = _common.ROOT / cfg["paths"]["outputs"] / "descriptors"
    files = [root / f"{s}.csv" for s in args.stems] or sorted(root.glob("*.csv"))
    for f in files:
        report(f, cfg, cond)


if __name__ == "__main__":
    main()
