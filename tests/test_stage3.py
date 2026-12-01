import numpy as np
import pandas as pd
import pytest
import torch

from droplet.materials import get_material
from droplet.stage3.dataset import (STATE_COLS, TARGET_COLS, Scaler, VideoSeries, WindowDataset,
                                    active_target_cols, control_features, time_to_next)
from droplet.stage3.losses import PhysicsLoss
from droplet.stage3.model import build_model, n_params
from droplet.stage3.train import rollout, score, train_model
from droplet.synthetic import synthetic_grid
from droplet.validation.splits import cycle_split, leave_one_level_out

MAT = get_material("steel_er70s6")
MCFG = dict(history=120, horizons_frames=[0, 1, 30, 60], quantiles=[0.1, 0.5, 0.9],
            supervised_steps=40, window_hop=20, d_model=32, n_layers=2, d_state=8,
            lambdas=[1.0, 0.8, 0.5], kappa=1.5, lr=3e-3, batch_size=16, max_epochs=3, patience=5)


def test_time_to_next_and_censoring():
    f = np.array([0, 0, 1, 0, 0, 0, 1, 0])
    t, c = time_to_next(f)
    assert t.tolist()[:7] == [2, 1, 4, 3, 2, 1, 1] and c.tolist()[-1] and not c[0]


def test_cycle_split_is_contiguous_and_purged():
    cyc = np.repeat(np.arange(20), 50)
    s = cycle_split(cyc, purge_frames=30)
    assert s[0] == 0 and s[-1] == 2 and (s == -1).sum() == 60
    # no frame of a later split appears before an earlier one
    lab = s[s >= 0]
    assert np.all(np.diff(lab) >= 0)


def test_full_model_matches_brief_size():
    m = build_model("ssm", 12, 8, dict(horizons_frames=[0, 1, 30, 60, 120],
                                       quantiles=[0.1, 0.5, 0.9]))
    assert 0.4e6 < n_params(m) < 0.8e6        # brief: ~0.6 M parameters
    out = m(torch.zeros(2, 180, 12), torch.ones(2, 180, 12), torch.zeros(2, 180, 8))
    assert out["q"].shape == (2, 180, 5, 12, 3)
    assert set(out) == {"q", "ttt", "det"}       # no p(unstable) head (out of scope)
    q = out["q"]
    assert torch.all(q[..., 0] <= q[..., 1]) and torch.all(q[..., 1] <= q[..., 2])


def test_control_input_changes_the_dynamics():
    torch.manual_seed(0)
    m = build_model("ssm", 12, 4, dict(horizons_frames=[0, 1], quantiles=[0.1, 0.5, 0.9],
                                       d_model=32, n_layers=1))
    for blk in m.blocks:
        torch.nn.init.normal_(blk.mixer.u_dt.weight, std=1.0)
    x = torch.randn(1, 50, 12)
    a = m(x, torch.ones_like(x), torch.zeros(1, 50, 4))["q"]
    b = m(x, torch.ones_like(x), torch.ones(1, 50, 4))["q"]
    assert not torch.allclose(a, b)


@pytest.fixture(scope="module")
def synthetic_videos():
    cdf, tables = synthetic_grid(MAT, n_frames=900)
    vids = []
    for s, df in tables.items():
        c = cdf.loc[s]
        vids.append(VideoSeries.from_frames(
            s, df, c.to_dict(), ["current_A", "wire_height_mm", "wire_feed_mm_s", "travel_speed_mm_s"],
            cycle_split(df["cycle"].to_numpy(), purge_frames=60),
            {"vw_mm_s": c.wire_feed_mm_s, "dw_mm": c.wire_diameter_mm, "rho": MAT.rho,
             "sigma": MAT.sigma, "fps": 60.0, "mm_per_px": 1.0}))
    return cdf, vids


def _batch(vids, n=8):
    from droplet.stage3.train import fit_scalers, make_datasets, _collate
    ys, us = fit_scalers(vids)
    ds = make_datasets(vids, ys, us, MCFG, splits=(0,))[0]
    cols = {c: i for i, c in enumerate(STATE_COLS)}
    return _collate([ds[i] for i in range(n)]), PhysicsLoss(ys.mean, ys.std, cols, MCFG["horizons_frames"])


def _fake_out(b, seed=0):
    """Random 'predictions' around the truth, as leaf tensors so gradients can be inspected."""
    g = torch.Generator().manual_seed(seed)
    q = (b["fut"].unsqueeze(-1).repeat(1, 1, 1, 1, 3)
         + 0.5 * torch.randn(b["fut"].shape + (3,), generator=g)).requires_grad_()
    det = torch.randn(b["det"].shape, generator=g).requires_grad_()
    return {"q": q, "det": det}


def test_mass_loss_uses_the_volume_descriptor(synthetic_videos):
    """One volume definition: volume_mm3 (solid of revolution), not pi d_eq^3 / 6."""
    b, phys = _batch(synthetic_videos[1])
    out = _fake_out(b)
    base = phys.mass(out, b)
    q2 = out["q"].detach().clone()
    q2[..., STATE_COLS.index("d_eq_mm"), :] += 3.0
    assert phys.mass({"q": q2}, b) == base
    q3 = out["q"].detach().clone()
    q3[..., 1:, STATE_COLS.index("volume_mm3"), :] += 3.0
    assert phys.mass({"q": q3}, b) != base


def test_physics_losses_leave_the_nowcast_alone(synthetic_videos):
    """The nowcast state is an anchor (stop-gradient): physics must not be satisfiable by
    distorting it. Regression test for nowcast nRMSE 0.2 -> 1.7 with the hinge switched on."""
    b, phys = _batch(synthetic_videos[1])
    out = _fake_out(b)
    phys.mass(out, b).backward()
    assert out["q"].grad[:, :, 0].abs().sum() == 0          # horizon 0 untouched
    assert out["q"].grad[:, :, 2:].abs().sum() > 0          # forecasts h >= 30 constrained
    out = _fake_out(b)
    phys.detach(out, b).backward()
    assert out["det"].grad.abs().sum() > 0                  # the hinge acts on p ...
    assert out["q"].grad is None or out["q"].grad.abs().sum() == 0   # ... not on the state


def test_detach_hinge_only_constrains_imminent_detachment(synthetic_videos):
    """Force balance at tau says nothing about p(detach within 0.5-2 s)."""
    b, phys = _batch(synthetic_videos[1])
    out = _fake_out(b)
    phys.detach(out, b).backward()
    g = out["det"].grad.abs().sum((0, 1))                   # per horizon [0, 1, 30, 60]
    assert g[1] > 0 and g[0] == 0 and g[2] == 0 and g[3] == 0


def test_physics_is_refused_on_uncalibrated_descriptors(synthetic_videos, tmp_path):
    import copy
    vids = copy.deepcopy(synthetic_videos[1])
    vids[0].phys["mm_per_px"] = float("nan")                # table still in pixels
    with pytest.raises(ValueError, match="mm_per_px"):
        train_model("ssm", vids, MCFG, seed=0, out_dir=tmp_path, log=lambda *a: None)
    vids[0].phys.pop("mm_per_px")                           # not recorded at all
    with pytest.raises(ValueError, match="mm_per_px"):
        train_model("pinn", vids, MCFG, seed=0, out_dir=tmp_path, log=lambda *a: None)


def test_unknown_gap_is_not_pendant_by_default(synthetic_videos):
    cdf, _ = synthetic_videos
    _, tables = synthetic_grid(MAT, n_frames=200)
    df = next(iter(tables.values())).copy()
    df["gap_mm"] = np.nan                                   # no pool line
    args = ("v", df, {}, ["current_A"], np.zeros(len(df), int), {})
    assert not VideoSeries.from_frames(*args).pendant.any()
    assert VideoSeries.from_frames(*args, pendant_if_gap_unknown=True).pendant.all()


def test_invalid_frames_are_missing_inputs_and_never_targets():
    """valid = 0 (review / no mask): xmask = 0 at the input, fut_mask = 0 wherever it is the target."""
    from droplet.stage3.dataset import MASK_DERIVED
    _, tables = synthetic_grid(MAT, n_frames=400)
    df = next(iter(tables.values())).copy()
    bad = np.zeros(len(df), bool)
    bad[150:170] = bad[300] = True
    df.loc[bad, "valid"] = 0                 # the table still holds numbers for these frames
    v = VideoSeries.from_frames("v", df, {}, ["current_A"], np.zeros(len(df), int), {})
    md = [STATE_COLS.index(c) for c in MASK_DERIVED]
    assert np.isnan(v.y[bad][:, md]).all() and np.isfinite(v.y[~bad][:, md]).all()
    assert not v.pendant[bad].any()
    ident = Scaler(np.zeros(len(STATE_COLS)), np.ones(len(STATE_COLS)))
    ds = WindowDataset([v], 0, ident, Scaler(np.zeros(1), np.ones(1)), history=120,
                       horizons=[0, 1, 30], supervised_steps=40, hop=20)
    p = ds.pre[0]
    assert (p["xmask"][bad][:, md] == 0).all() and (p["x"][bad][:, md] == 0).all()
    assert (p["xmask"][~bad][:, md] == 1).all()
    for j, h in enumerate([0, 1, 30]):
        tgt = np.where(bad)[0] - h           # steps whose h-ahead target is an invalid frame
        assert (p["fut_mask"][tgt[tgt >= 0], j] == 0).all()
    assert p["fut_mask"][~bad, 0][:, md[:8]].all()


def test_only_the_physical_state_is_a_forecast_target(synthetic_videos):
    b, _ = _batch(synthetic_videos[1])
    on = b["fut_mask"].sum((0, 1, 2)) > 0
    assert [c for c, k in zip(STATE_COLS, on) if k] == TARGET_COLS
    assert "glare" not in TARGET_COLS and "transfer" not in TARGET_COLS


def test_rollout_control_window_at_and_past_the_end():
    """u for the window predicting frame t is u[t-history : t]; past the recording, hold the last."""
    n, hist, D = 30, 10, len(STATE_COLS)
    seen = []

    class Echo(torch.nn.Module):
        def forward(self, x, xmask, u):
            assert u.shape[-1] == 2 and bool((u[..., 1] == 1).all())     # value + available flag
            seen.append((u[0, :, 0].numpy().copy(), xmask[0, -1].numpy().copy()))
            return {"q": torch.ones(1, x.shape[1], 2, D, 3)}

    v = VideoSeries("v", np.random.default_rng(0).normal(size=(n, D)),
                    np.arange(n, dtype=float)[:, None], np.zeros(n, int), np.zeros(n),
                    np.ones(n, bool), np.zeros(n, int), np.zeros(n, int))
    ident = Scaler(np.zeros(D), np.ones(D))
    out = rollout(Echo(), v, n - 1, 4, ident, Scaler(np.zeros(1), np.ones(1)), hist)
    assert out.shape == (4, D)
    assert seen[0][0].tolist() == list(range(19, 29))        # t = 29
    assert seen[1][0].tolist() == list(range(20, 30))        # t = 30 == len(u): full real window
    assert seen[2][0].tolist() == list(range(21, 30)) + [29]  # t = 31: real history + hold
    tgt = np.array([c in TARGET_COLS for c in STATE_COLS])
    assert seen[0][1].all()                                  # real frames: every column present
    assert (seen[1][1] == tgt).all()                         # fed-back frame: nuisance masked
    assert np.isnan(out[:, ~tgt]).all() and (out[:, tgt] == 1).all()


def test_mass_loss_is_near_zero_on_ground_truth(synthetic_videos):
    """Feeding the true future volumes as 'predictions' must satisfy the mass balance."""
    b, phys = _batch(synthetic_videos[1])
    q = b["fut"].unsqueeze(-1).repeat(1, 1, 1, 1, 3)
    truth = phys.mass({"q": q}, b)
    noisy = phys.mass({"q": q + 0.5 * torch.randn_like(q)}, b)
    assert truth < 0.05 and noisy > 5 * truth


@pytest.mark.parametrize("kind", ["ssm", "lstm", "pinn"])
def test_training_runs_and_scores(synthetic_videos, tmp_path, kind):
    _, vids = synthetic_videos
    r = train_model(kind, vids, MCFG, seed=0, out_dir=tmp_path, log=lambda *a: None)
    assert np.isfinite(r["result"]["best_val"])
    s = score(r["model"], r["datasets"][2], r["scalers"][0], MCFG)
    assert np.isfinite(s["nrmse_h30"]) and s["n_frames"] > 0


@pytest.mark.parametrize("physics", [False, True])
def test_copy_input_nowcast(synthetic_videos, tmp_path, physics):
    """h = 0 only has to reproduce the current input, so its error must end up far below the
    one-step error and below 'predict the mean' (nRMSE 1) -- with and without physics. A value
    near or above 1 means the optimisation is broken (it was 1.7 when the hinge leaked into the
    nowcast), not that the task is hard."""
    _, vids = synthetic_videos
    r = train_model("ssm", vids, {**MCFG, "max_epochs": 6}, seed=0, out_dir=tmp_path,
                    use_physics=physics, log=lambda *a: None)
    s = score(r["model"], r["datasets"][2], r["scalers"][0], MCFG)
    assert s["nrmse_h0"] < 0.5 and s["nrmse_h0"] < 0.8 * s["nrmse_h1"]


def test_leave_one_level_out(synthetic_videos):
    cdf, _ = synthetic_videos
    folds = list(leave_one_level_out(cdf, ["current_A", "wire_feed_mm_s"]))
    assert len(folds) == 6 and all(set(tr).isdisjoint(te) for _, _, tr, te in folds)


def test_recurrent_step_matches_parallel_scan():
    torch.manual_seed(0)
    m = build_model("ssm", 12, 4, dict(horizons_frames=[0, 1], quantiles=[0.1, 0.5, 0.9],
                                       d_model=32, n_layers=2)).eval()
    for blk in m.blocks:
        torch.nn.init.normal_(blk.mixer.u_dt.weight, std=0.5)
    x, xm, u = torch.randn(2, 40, 12), torch.ones(2, 40, 12), torch.randn(2, 40, 4)
    with torch.no_grad():
        full = m(x, xm, u)["q"]
        caches, steps = m.init_cache(2), []
        for t in range(40):
            o, caches = m.step(x[:, t], xm[:, t], u[:, t], caches)
            steps.append(o["q"])
    assert torch.allclose(torch.cat(steps, 1), full, atol=1e-4)


# ------------------------------------------------------------------ time base, scope, masks
def test_seconds_are_converted_to_frames_at_the_capture_rate():
    from droplet.config import capture_fps, load_config, resolve_time, to_frames
    assert [to_frames(t, 1500.0) for t in (0.4, 0.05, 0.1, 0.2, 0.02)] == [600, 75, 150, 300, 30]
    assert to_frames(0.005, 1500.0) == 8 and to_frames(0.0, 1500.0) == 0      # 7.5 -> 8
    assert to_frames(1e-5, 1500.0) == 1                  # a positive time is never 0 frames
    assert to_frames(0.4, 60.0) == 24                    # the playback rate would be 25x off
    with pytest.raises(ValueError):
        to_frames(-0.1, 1500.0)
    cfg = load_config()
    assert capture_fps(cfg) == 1500.0 and cfg["video"]["playback_fps"] == 60.0
    m, ev = cfg["model"], cfg["events"]
    assert m["history"] == 600 and m["horizons_frames"] == [0, 1, 75, 150, 300]
    assert m["mass_min_horizon_frames"] == 30 and ev["refractory_frames"] == 75
    assert ev["glare_window"] == 8
    assert cfg["splits"]["purge_frames"] == max(m["horizons_frames"]) == 300
    # the frame counts follow the capture rate, nothing is hard-wired
    c2 = resolve_time({"video": {"capture_fps": 3000.0}, "model": {"history_s": 0.4, "horizons_s": [0.05]},
                       "events": {"refractory_s": 0.05}})
    assert c2["model"]["history"] == 1200 and c2["model"]["horizons_frames"] == [0, 1, 150]
    assert c2["events"]["refractory_frames"] == 150 and c2["splits"]["purge_frames"] == 150


def _label_like_table(n=300):
    """A table as import_rle_labels.py writes it: no pool line (gap NaN), some frames invalid."""
    _, tables = synthetic_grid(MAT, n_frames=n)
    df = next(iter(tables.values())).copy()
    df["gap_mm"] = np.nan
    return df


def test_pendant_for_label_mask_tables_is_valid_mask_with_area():
    df = _label_like_table()
    df.loc[50:59, "valid"] = 0                           # under review: numbers still in the table
    df.loc[100:104, ["valid", "area_mm2"]] = [0, np.nan]  # no mask
    df.loc[150:152, "area_mm2"] = 0.0                    # labelled 'no droplet'
    args = ("v", df, {}, ["current_A"], np.zeros(len(df), int), {})
    v = VideoSeries.from_frames(*args, pendant_from_mask=True)
    off = np.zeros(len(df), bool)
    off[50:60] = off[100:105] = off[150:153] = True
    assert (v.pendant == ~off).all() and v.pendant.mean() > 0.9
    # any other method still needs the gap: unknown gap -> not pendant
    assert not VideoSeries.from_frames(*args).pendant.any()
    df["gap_mm"] = 1.0
    assert VideoSeries.from_frames("v", df, {}, ["current_A"], np.zeros(len(df), int), {}).pendant[:50].all()


def test_all_nan_gap_is_not_a_target_and_is_not_scored():
    df = _label_like_table()
    v = VideoSeries.from_frames("v", df, {}, ["current_A"], np.zeros(len(df), int), {}, pendant_from_mask=True)
    cols = active_target_cols([v])
    assert cols == [c for c in TARGET_COLS if c != "gap_mm"]
    ident = Scaler(np.zeros(len(STATE_COLS)), np.ones(len(STATE_COLS)))
    ds = WindowDataset([v], 0, ident, Scaler(np.zeros(1), np.ones(1)), history=100,
                       horizons=[0, 1, 30], supervised_steps=40, hop=20, target_cols=cols)
    on = ds.pre[0]["fut_mask"].sum((0, 1)) > 0
    assert [c for c, k in zip(STATE_COLS, on) if k] == cols


def test_missing_control_inputs_are_masked_not_zero(tmp_path):
    names = ["current_A", "wire_height_mm", "wire_feed_mm_s", "travel_speed_mm_s"]
    cdf, tables = synthetic_grid(MAT, n_frames=500)
    vids = []
    for s, df in list(tables.items())[:3]:
        c = cdf.loc[s].to_dict()
        c["current_A"], c["wire_height_mm"] = float("nan"), ""        # empty cells of the CSV
        vids.append(VideoSeries.from_frames(
            s, df, c, names, cycle_split(df["cycle"].to_numpy(), purge_frames=60),
            {"vw_mm_s": c["wire_feed_mm_s"], "dw_mm": c["wire_diameter_mm"], "rho": MAT.rho,
             "sigma": MAT.sigma, "fps": 60.0, "mm_per_px": 1.0}))
    assert np.isnan(vids[0].u[:, :2]).all() and np.isfinite(vids[0].u[:, 2:]).all()
    from droplet.stage3.train import fit_scalers
    _, us = fit_scalers(vids)
    f = control_features(vids[0].u, us)
    assert f.shape == (500, 8)
    assert (f[:, 4:] == [0, 0, 1, 1]).all()              # availability flags
    assert (f[:, :2] == 0).all()                         # value slot of a masked control
    known = control_features(np.array([[0.0, 0.0, 20.0, 5.0]]), us)   # a real 0 A is NOT 'missing'
    assert (known[0, 4:] == 1).all()
    r = train_model("ssm", vids, {**MCFG, "max_epochs": 1}, seed=0, out_dir=tmp_path, log=lambda *a: None)
    assert np.isfinite(r["result"]["history"][0]["train_mass"])       # physics ran without them


def test_per_video_tip_in_frame_coordinates():
    from droplet.config import geometry_for, load_config
    cfg = load_config()
    for stem, tip in (("No 26 1500 mms 35mms", (800, 452)), ("No 31 4 mm from melt pool", (862, 455)),
                      ("No 27 0.0 mm from melt pool", (870, 445))):
        g = geometry_for(cfg, stem)
        assert tuple(g.tip + g.roi_origin) == tip
    assert geometry_for(cfg, "No 26 1500 mms 35mms").roi_origin == (672, 322)   # annotations depend on it
    bad = {"geometry": {"v": {"roi_origin": [0, 0], "tip_frame": [900, 10], "wire_dir": [1, 0]}}}
    with pytest.raises(ValueError, match="outside the ROI"):
        geometry_for(bad, "v")


def test_stainless_304_is_a_known_material():
    m = get_material("stainless_304")
    assert (m.rho, m.sigma, m.mu) == (6900.0, 1.6, 6.0e-3) and "not measured" in m.name


def test_three_cycles_give_a_non_empty_validation_split():
    from droplet.validation.splits import EXCLUDED, TEST, TRAIN, VAL
    flags = np.zeros(2000, int)
    flags[[250, 510, 1385]] = 1                          # 3 transfers -> 3 cycles (lead-in joins the first)
    cyc = np.cumsum(flags) - 1
    s = cycle_split(cyc, (0.7, 0.15, 0.15), "contiguous", purge_frames=300)
    n = {k: int((s == k).sum()) for k in (TRAIN, VAL, TEST, EXCLUDED)}
    assert n[VAL] > 0 and n[TRAIN] > 0 and n[TEST] == 2000 - 1385
    order = s[s >= 0]
    assert np.all(np.diff(order) >= 0)                   # train, then val, then test in time
    last_train, first_val = np.where(s == TRAIN)[0][-1], np.where(s == VAL)[0][0]
    assert first_val - last_train - 1 == 300             # purge between train and val
    assert np.where(s == TEST)[0][0] - np.where(s == VAL)[0][-1] - 1 == 300
    assert (s[1385:] == TEST).all()                      # test = the last whole cycle
    # with enough cycles the split is what it always was
    many = np.repeat(np.arange(20), 50)
    assert (cycle_split(many, purge_frames=30) == np.where(
        np.isin(np.arange(1000), np.r_[670:700, 820:850]), EXCLUDED,
        np.where(many < 14, TRAIN, np.where(many < 17, VAL, TEST)))).all()


def test_no_transfer_to_score_is_reported_as_zero_events():
    from droplet.validation.metrics import transfer_time_error
    r = transfer_time_error(np.array([5.0, 9.0]), np.array([4.0, 8.0]), np.array([1.0, 1.0]))
    assert r["n_events"] == 0 and np.isnan(r["median_frames"])
    r = transfer_time_error(np.array([5.0, 9.0]), np.array([4.0, 6.0]), np.array([0.0, 1.0]))
    assert r["n_events"] == 1 and r["median_frames"] == 1.0


def test_empty_validation_is_flagged_in_the_result(tmp_path):
    _, tables = synthetic_grid(MAT, n_frames=500)
    df = next(iter(tables.values()))
    split = np.where(np.arange(500) < 350, 0, 2)         # train + test, no validation
    v = VideoSeries.from_frames("v", df, {}, ["current_A"], split, {})
    msgs = []
    r = train_model("lstm", [v], {**MCFG, "max_epochs": 1}, seed=0, out_dir=tmp_path,
                    use_physics=False, log=msgs.append)
    assert r["result"]["val_empty"] is True and r["result"]["checkpoint_selected_on"] == "train data loss"
    assert any("validation split is EMPTY" in m for m in msgs)
    assert r["result"]["frames"] == {"train": 350, "val": 0, "test": 150, "purged": 0}
    s = score(r["model"], r["datasets"][2], r["scalers"][0], MCFG)
    assert "n_events" in s["transfer_time"]


# ---------------------------------------------------------------- hold reference, split by table

def test_hold_skill_is_zero_for_the_hold_forecast_and_one_for_a_perfect_one():
    from droplet.validation.metrics import hold_skill
    rng = np.random.default_rng(0)
    now, target = rng.normal(size=(200, 4)), rng.normal(size=(200, 4))
    mask = rng.random((200, 4)) > 0.2
    s = hold_skill(now, now, target, mask)                # the model returns exactly y(t)
    assert s["skill"] == 0.0 and s["rmse"] == s["rmse_hold"] and s["n"] == int(mask.sum())
    assert hold_skill(target, now, target, mask)["skill"] == 1.0          # perfect forecast
    worse = hold_skill(now + 3 * (now - target), now, target, mask)
    assert worse["skill"] < 0                             # worse than hold -> negative, reported as is
    assert np.isnan(hold_skill(target, now, target, np.zeros_like(mask))["skill"])


def test_hold_scores_per_horizon_and_per_cycle_use_the_scored_entries_only():
    from droplet.stage3.train import hold_scores
    rng = np.random.default_rng(1)
    H = [0, 1, 10]
    now = rng.normal(size=(60, 3))
    fut = now[:, None, :] + rng.normal(size=(60, 3, 3))
    fm = np.ones((60, 3, 3))
    fm[:, :, 2] = 0                                       # third column is not a target
    now_mask = np.ones((60, 3))
    hold = np.repeat(now[:, None, :], 3, 1)
    groups = {"a": np.arange(60) < 20, "b": np.arange(60) >= 20}
    r = hold_scores(hold, fut, fm, now, now_mask, H, groups)
    assert "skill_h0" not in r                            # the nowcast has no hold reference
    assert r["skill_h1"] == 0.0 and r["skill_h10"] == 0.0 and r["n_scored_h10"] == 60 * 2
    assert all(g["skill_h10"] == 0.0 for g in r["groups"].values())
    assert r["groups"]["a"]["n_scored_h1"] == 40
    perfect = hold_scores(fut, fut, fm, now, now_mask, H, groups)
    assert perfect["skill_h1"] == 1.0 and perfect["groups"]["b"]["skill_h10"] == 1.0
    garbage = fut.copy()
    garbage[:, :, 2] = 1e6                                # errors on a non-target column do not count
    assert hold_scores(garbage, fut, fm, now, now_mask, H)["skill_h10"] == 1.0


def _one_cycle_table(n, seed):
    """Like a table of scripts/import_aligned_cycles.py: one cycle, pixels, no image columns."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    area = 3000 + 60.0 * t + rng.normal(0, 30, n)
    area[-5:] = 3000
    df = pd.DataFrame({c: area ** 0.5 * (i + 1) + rng.normal(0, 1, n) for i, c in enumerate(STATE_COLS)})
    df["area_mm2"] = area
    for c in ("gap_mm", "plume", "confidence", "glare"):
        df[c] = np.nan
    df["transfer"] = 0
    df.loc[[0, n - 5], "transfer"] = 1
    df["valid"], df["cycle"], df["q_transfer_mm3"] = 1, np.cumsum(df["transfer"]) - 1, 0.0
    return df


def test_tables_with_one_cycle_are_split_by_table_and_never_in_two_sets():
    from droplet.validation.splits import TEST, TRAIN, VAL, complete_cycles, one_cycle_per_table, table_split
    tables = {f"c{i}": _one_cycle_table(200 + 10 * i, i) for i in range(6)}
    assert all(complete_cycles(df["transfer"].to_numpy()) == 1 for df in tables.values())
    assert one_cycle_per_table(tables)
    split = table_split(list(tables), test=["c1", "c4"], val=["c2"])
    assert split == {"c0": TRAIN, "c1": TEST, "c2": VAL, "c3": TRAIN, "c4": TEST, "c5": TRAIN}
    vids = [VideoSeries.from_frames(s, df, {}, ["current_A"], np.full(len(df), split[s]), {},
                                    pendant_from_mask=True) for s, df in tables.items()]
    assert all(len(set(v.split.tolist())) == 1 for v in vids)        # a table is in one set only
    assert {k: sorted(v.name for v in vids if v.split[0] == k) for k in (TRAIN, VAL, TEST)} == {
        TRAIN: ["c0", "c3", "c5"], VAL: ["c2"], TEST: ["c1", "c4"]}
    with pytest.raises(ValueError):
        table_split(list(tables), test=["c1"], val=["c1"])           # one table in two sets
    with pytest.raises(ValueError):
        table_split(list(tables), test=["nope"])
    with pytest.raises(ValueError):
        table_split(list(tables), test=list(tables))                 # nothing left to train on
    # a table with several cycles (No 26, synthetic) is not this case
    _, syn = synthetic_grid(MAT, n_frames=900)
    assert not one_cycle_per_table(syn) and not one_cycle_per_table({"only": tables["c0"]})


def test_training_script_splits_one_cycle_tables_by_table():
    import importlib.util
    import sys
    from droplet.config import ROOT, load_config
    from droplet.validation.splits import TEST, TRAIN, VAL
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("train03", ROOT / "scripts" / "03_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = load_config(ROOT / "configs" / "package12.yaml")
    assert cfg["model"]["history"] == 150 and cfg["model"]["horizons_frames"] == [0, 1, 10, 20, 40]
    names = ["A130_C0", "A130_C1", "A130_C2", "A180_C0", "A180_C1", "A180_C2", "A180_C3",
             "A230N_C1", "A230N_C2", "H2_C1", "H2_C2", "H2_C3"]
    tables = {f"pk12_{n}": _one_cycle_table(200, i) for i, n in enumerate(names)}
    cond = pd.DataFrame({"current_A": [130] * 3 + [180] * 4 + [230] * 2 + [180] * 3}, index=list(tables))
    split = mod.whole_table_split(cond, tables, cfg)                  # defaults of the config
    assert sorted(s for s, v in split.items() if v == TEST) == ["pk12_A130_C2", "pk12_A180_C2", "pk12_A230N_C1"]
    assert [s for s, v in split.items() if v == VAL] == ["pk12_A180_C3"]
    assert sum(v == TRAIN for v in split.values()) == 8 and set(split) == set(tables)
    by_hand = mod.whole_table_split(cond, tables, cfg, ["pk12_H2_C1"], ["pk12_H2_C2"])
    assert by_hand["pk12_H2_C1"] == TEST and by_hand["pk12_H2_C2"] == VAL and by_hand["pk12_A130_C2"] == TRAIN
    with pytest.raises(SystemExit):
        mod.whole_table_split(cond, tables, cfg, ["pk12_H2_C1"], ["pk12_H2_C1"])
    # leave one current out: validation is a whole table of the training levels
    lolo = mod.lolo_table_split(tables, [s for s in tables if "A180" not in s and "H2" not in s],
                                [s for s in tables if "A180" in s or "H2" in s], cfg)
    assert lolo["pk12_A180_C3"] == TEST and list(lolo.values()).count(VAL) == 1
    assert all(lolo[s] != VAL for s in tables if "A180" in s or "H2" in s)


def test_empty_columns_do_not_reach_the_scaler_the_targets_or_the_loss(tmp_path):
    from droplet.stage3.train import fit_scalers, make_datasets
    tables = {f"c{i}": _one_cycle_table(260, i) for i in range(4)}
    split = {"c0": 0, "c1": 0, "c2": 1, "c3": 2}
    vids = [VideoSeries.from_frames(s, df, {"current_A": 130.0 + 50 * (i % 2)},
                                    ["current_A", "wire_feed_mm_s"], np.full(len(df), split[s]),
                                    {}, pendant_from_mask=True)
            for i, (s, df) in enumerate(tables.items())]
    empty = ["gap_mm", "plume", "confidence", "glare"]
    ys, us = fit_scalers(vids)
    assert np.isfinite(ys.mean).all() and np.isfinite(ys.std).all() and (ys.std > 0).all()
    assert np.isfinite(us.mean).all() and np.isfinite(us.std).all()
    targets = active_target_cols(vids)
    assert "gap_mm" not in targets and "area_mm2" in targets
    mcfg = {**MCFG, "history": 100, "horizons_frames": [0, 1, 10, 20], "supervised_steps": 30,
            "window_hop": 10, "max_epochs": 2}
    ds = make_datasets(vids, ys, us, mcfg, target_cols=targets)
    item = ds[0][0]
    idx = [STATE_COLS.index(c) for c in empty]
    assert float(item["xmask"][:, idx].sum()) == 0 and float(item["x"][:, idx].abs().sum()) == 0
    assert float(item["fut_mask"][:, :, idx].sum()) == 0             # never a target
    phys_scalars = ("vw_mm_s", "dw_mm", "rho", "sigma", "fps")       # NaN: no physics inputs here
    assert all(torch.isfinite(v).all() for k, v in item.items()
               if torch.is_tensor(v) and k not in phys_scalars)
    assert float(item["u"][0, 3]) == 0.0 and float(item["u"][0, 2]) == 1.0   # wire feed masked
    for kind in ("ssm", "lstm"):
        r = train_model(kind, vids, mcfg, seed=0, out_dir=tmp_path, use_physics=False,
                        log=lambda *_: None, device="cpu")
        assert all(np.isfinite(h["train_total"]) and np.isfinite(h["val_data"]) for h in r["result"]["history"])
        assert r["result"]["tables"] == {"train": ["c0", "c1"], "val": ["c2"], "test": ["c3"]}
        s = score(r["model"], r["datasets"][2], r["scalers"][0], mcfg)
        assert "gap_mm" not in s["scored_cols"]
        for h in (1, 10, 20):
            assert np.isfinite(s[f"nrmse_h{h}"]) and np.isfinite(s[f"skill_h{h}"])
            assert s[f"rmse_hold_h{h}"] > 0
        assert [c["video"] for c in s["per_table"]] == ["c3"] and "skill_h10" in s["per_cycle"][0]
