"""SYNTHETIC descriptor series for pipeline tests only -- not experimental data.

A lumped pendant-droplet model: volume grows at the wire feed rate vw * pi d_w^2 / 4, transfers
when it reaches a condition-dependent critical volume (or touches the pool), leaving a residual
droplet; the centroid oscillates at a capillary frequency and decays after each transfer. It
produces the same columns as Stage I so Stage II/III code can be exercised end-to-end and the
physics losses can be checked against a known ground truth.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from .materials import Material
from .stage1.events import cycle_ids, transferred_volume


def simulate(cond: Dict[str, float], material: Material, n_frames: int = 2000, fps: float = 60.0,
             seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    I, H = cond["current_A"], cond["wire_height_mm"]
    vw, dw = cond["wire_feed_mm_s"], cond["wire_diameter_mm"]
    feed = vw * np.pi * dw ** 2 / 4                       # mm^3/s
    # critical volume: larger with wire height, smaller with current (arc force) -- illustrative
    Vc0 = 25.0 * (1 + 0.15 * (H - 2.0)) * (1 - 0.002 * (I - 150))
    V = 0.3 * Vc0
    Vc = Vc0 * rng.normal(1, 0.08)
    t_last = 0
    rows = []
    for k in range(n_frames):
        V += feed / fps * rng.normal(1, 0.05)
        d = (6 * V / np.pi) ** (1 / 3)
        gap = H - d
        transfer = 0
        if V >= Vc or gap <= 0 and rng.random() < 0.3:
            transfer, V, Vc, t_last = 1, 0.2 * Vc0 * rng.normal(1, 0.1), Vc0 * rng.normal(1, 0.08), k
            d = (6 * V / np.pi) ** (1 / 3)
            gap = H - d
        f_n = np.sqrt(material.sigma / (material.rho * V * 1e-9)) / (2 * np.pi) / 10  # Hz, scaled
        amp = 0.15 * d * np.exp(-(k - t_last) / (0.3 * fps))
        xc = 3.0 + amp * np.sin(2 * np.pi * f_n * (k - t_last) / fps)
        meas = rng.normal(1, 0.03)
        area = np.pi * d ** 2 / 4 * meas
        rows.append({
            "frame": k, "t_s": k / fps, "area_mm2": area, "d_eq_mm": np.sqrt(4 * area / np.pi),
            "xc_mm": xc, "yc_mm": 3.0 + d / 2, "aspect": 1 + 0.3 * V / Vc0 + rng.normal(0, 0.02),
            "neck_mm": max(0.85 * dw * (1 - 0.4 * V / Vc0), 0.05), "gap_mm": max(gap, 0.0),
            "volume_mm3": V * meas ** 1.5, "transfer": transfer,
            "plume": 90 + 0.2 * I + rng.normal(0, 1.5), "confidence": 0.9,
            "glare": 250.0 if transfer else 120 + rng.normal(0, 3),
            "spatter_blobs": int(rng.random() < 0.01), "valid": 1,
        })
    df = pd.DataFrame(rows)
    df["cycle"] = cycle_ids(df["transfer"].to_numpy())
    df["q_transfer_mm3"] = transferred_volume(df["volume_mm3"].to_numpy(), df["transfer"].to_numpy())
    return df


SYNTHETIC_FPS = 60.0   # the simulator's own time base (cycles of ~0.35 s); unrelated to the videos


def synthetic_grid(material: Material, n_frames: int = 2000, seed: int = 0):
    conds = []
    i = 0
    for I in (140, 170, 200):
        for vw in (20.0, 25.0, 30.0):
            i += 1
            conds.append({"stem": f"SYN{i:02d}", "current_A": I, "wire_height_mm": 3.0,
                          "wire_feed_mm_s": vw, "travel_speed_mm_s": 5.0, "wire_diameter_mm": 1.2})
    cdf = pd.DataFrame(conds).set_index("stem")
    tables = {s: simulate(r.to_dict(), material, n_frames, seed=seed + k)
              for k, (s, r) in enumerate(cdf.iterrows())}
    return cdf, tables
