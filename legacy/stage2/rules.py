"""Semi-automatic regime labels (Section 6.2). The rule label is only a *suggestion* that an
operator reviews (column `regime_suggested`; the reviewed label goes to `regime`)."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

REGIMES = ["stable_bridging", "globular", "irregular", "stubbing", "burn_back", "spatter"]
UNSTABLE = {"irregular", "stubbing", "burn_back", "spatter"}

DEFAULT_THRESHOLDS = {
    "bridge_frac": 0.9,
    "cv_regular": 0.25,
    "globular_size": 1.5,       # area at transfer / wire cross-section area
    "stub_dadt_rel": 0.05,      # |dA/dt| / mean A per second considered "not growing"
    "stub_size": 1.0,           # mean area / wire cross-section area: no molten droplet
    "spatter_frac": 0.05,       # >= 3 frames of a 60-frame window with spatter blobs
    "burnback_gap_trend": 0.0,  # mm/s; gap increasing
    "burnback_max_hz": 1.0,     # "low frequency"
}


def suggest_regime(w: pd.Series, wire_area_mm2: Optional[float], th: Dict = None) -> str:
    th = {**DEFAULT_THRESHOLDS, **(th or {})}
    has_transfer = w["f_transfer_hz"] > 0
    bridge = w.get("bridge_frac", np.nan)
    wa = wire_area_mm2 or np.nan

    if np.isfinite(w["spatter_frac"]) and w["spatter_frac"] >= th["spatter_frac"]:
        return "spatter"
    if np.isfinite(bridge) and bridge > th["bridge_frac"]:
        not_growing = abs(w["dA_dt"]) <= th["stub_dadt_rel"] * max(w["area_mean"], 1e-9)
        small = w["area_mean"] <= th["stub_size"] * wa if np.isfinite(wa) else False
        if not_growing and small:
            return "stubbing"
        if not has_transfer:
            return "stable_bridging"
    if (np.isfinite(w.get("gap_trend", np.nan)) and w["gap_trend"] > th["burnback_gap_trend"]
            and 0 < w["f_transfer_hz"] <= th["burnback_max_hz"] and np.isfinite(bridge) and bridge < 0.5):
        return "burn_back"
    if has_transfer:
        cv = w["interval_cv"]
        big = (w["area_at_transfer"] > th["globular_size"] * wa) if np.isfinite(wa) else True
        if np.isfinite(cv) and cv < th["cv_regular"] and big:
            return "globular"
        return "irregular"
    # no transfer and no bridge information: cannot be decided by the rules
    return "unlabelled"


def suggest_all(win: pd.DataFrame, wire_diameter_mm: Optional[float], th: Dict = None) -> pd.DataFrame:
    wa = np.pi * wire_diameter_mm ** 2 / 4 if wire_diameter_mm else None
    win = win.copy()
    win["regime_suggested"] = [suggest_regime(r, wa, th) for _, r in win.iterrows()]
    if "regime" not in win:
        win["regime"] = win["regime_suggested"]
    return win
