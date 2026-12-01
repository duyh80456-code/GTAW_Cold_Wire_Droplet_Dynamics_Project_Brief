"""Tests of the legacy Stage II code (not collected by default: pytest.ini testpaths = tests).

    python -m pytest legacy/tests
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from droplet.materials import get_material  # noqa: E402
from droplet.synthetic import synthetic_grid  # noqa: E402
from legacy.stage2.rules import suggest_all  # noqa: E402
from legacy.stage2.windows import frame_labels_from_windows, window_stats  # noqa: E402

MAT = get_material("steel_er70s6")


def test_rule_labels_cover_every_frame():
    _, tables = synthetic_grid(MAT, n_frames=600)
    df = next(iter(tables.values()))
    win = suggest_all(window_stats(df, 60.0, wire_diameter_mm=1.2, material=MAT), 1.2)
    assert len(frame_labels_from_windows(win, len(df))) == len(df)


def test_window_stats_ignore_invalid_frames_without_warnings():
    import warnings
    _, tables = synthetic_grid(MAT, n_frames=600)
    df = next(iter(tables.values())).copy()
    ref = window_stats(df, 60.0, wire_diameter_mm=1.2, material=MAT)
    geo = ["area_mm2", "d_eq_mm", "xc_mm", "yc_mm", "aspect", "neck_mm", "gap_mm", "volume_mm3"]
    junk = df.copy()
    junk.loc[200:209, "valid"] = 0
    junk.loc[200:209, geo] = 1e6             # numbers on invalid frames must be ignored
    nan = df.copy()
    nan.loc[200:209, "valid"] = 0
    nan.loc[200:209, geo] = np.nan
    nan.loc[240:329, "valid"] = 0            # whole windows without a usable frame
    nan.loc[240:329, geo] = np.nan
    nan["gap_mm"] = np.nan                   # no pool line
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        wj = window_stats(junk, 60.0, wire_diameter_mm=1.2, material=MAT)
        wn = window_stats(nan, 60.0, wire_diameter_mm=1.2, material=MAT)
        suggest_all(wn, 1.2)
    assert wj["area_mean"].max() < 1e3 and wj["area_p95"].max() < 1e3
    hit = (wj["start"] <= 209) & (wj["end"] > 200)
    assert (wj.loc[hit, "valid_frac"] < 1).all()
    pd_cols = ["area_mean", "osc_amp", "neck_ratio", "dA_dt"]
    assert np.allclose(wj.loc[~hit, pd_cols], ref.loc[~hit, pd_cols], equal_nan=True)
    empty = wn["valid_frac"] == 0
    assert empty.any() and wn.loc[empty, ["area_mean", "neck_ratio", "plume_level",
                                          "bridge_frac"]].isna().all().all()
    # the last valid frame (239) is too old for transfers in the window starting at 270
    assert wn.loc[wn["start"] == 270, "f_transfer_hz"].item() > 0
    assert wn.loc[wn["start"] == 270, "area_at_transfer"].isna().all()
