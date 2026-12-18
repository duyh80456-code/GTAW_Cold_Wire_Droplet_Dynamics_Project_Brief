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


@pytest.mark.parametrize("kind", ["ssm", "lstm", "gru", "pinn", "transformer"])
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


# ------------------------------------------------------------- ablation options (features.py)
def _ablation_module():
    import importlib
    import sys
    from droplet.config import ROOT
    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))
    return importlib.import_module("run_ablation")


def _one_cycle_videos(lengths, split, k_shape=0, seed=0):
    from droplet.stage3.features import shape_cols
    rng = np.random.default_rng(seed)
    vids = []
    for i, n in enumerate(lengths):
        s = f"c{i}"
        v = VideoSeries.from_frames(s, _one_cycle_table(n, i), {"current_A": 130.0 + 50 * (i % 3)},
                                    ["current_A", "wire_feed_mm_s"], np.full(n, split[s]), {},
                                    pendant_from_mask=True)
        if k_shape:
            pcs = np.cumsum(rng.normal(0, 0.1, (n, k_shape)), 0)
            v = v.with_columns(shape_cols(k_shape), pcs)
        vids.append(v)
    return vids


class _ConstModel(torch.nn.Module):
    """Stub: every quantile of every horizon is `value` (standardised)."""

    def __init__(self, H, D, value=0.0):
        super().__init__()
        self.H, self.D, self.value = H, D, value
        self.p = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x, xmask, u):
        B, L, _ = x.shape
        return {"q": torch.full((B, L, self.H, self.D, 3), self.value) + 0 * self.p}


def test_delta_target_converts_back_to_the_original_value():
    from droplet.stage3.dataset import series_arrays, target_mask
    from droplet.stage3.train import forecast_origins
    v = _one_cycle_videos([160], {"c0": 0})[0]
    ys, us = Scaler().fit([v.y]), Scaler().fit([v.u])
    H, tm = [0, 1, 10], target_mask(None, v.cols)
    for k in (1, 5):
        ab = series_arrays(v, ys, us, H, tm, {"target_mode": "absolute", "smooth_frames": k})
        de = series_arrays(v, ys, us, H, tm, {"target_mode": "delta", "smooth_frames": k})
        m = de["fut_mask"] > 0
        assert m.sum() > 0 and np.array_equal(m, ab["fut_mask"] > 0)
        back = de["fut"] + de["x"][:, None, :]                       # delta + y(t)
        assert np.allclose(back[m], ab["fut"][m], atol=1e-5)
    # at inference the delta is added to y(t) and the scaler undone: a zero delta = y(t)
    mcfg = {**MCFG, "history": 50, "horizons_frames": [0, 1, 10], "target_mode": "delta"}
    a = v.cols.index("area_mm2")
    out = forecast_origins(_ConstModel(3, len(v.cols)), v, ys, us, mcfg, [1, 10], ["area_mm2"])
    for j, h in enumerate([1, 10]):
        t = np.arange(len(v.y) - h)
        assert np.allclose(out[t, j, 0, 1], v.y[t, a], rtol=1e-6)
        assert np.isnan(out[len(v.y) - h:, j]).all()                 # nothing past the end
    absolute = forecast_origins(_ConstModel(3, len(v.cols)), v, ys, us,
                                {**mcfg, "target_mode": "absolute"}, [1], ["area_mm2"])
    assert np.allclose(absolute[:-1, 0, 0, 1], ys.mean[a])


def test_input_smoothing_never_uses_future_frames():
    from droplet.stage3.dataset import model_inputs
    from droplet.stage3.features import causal_smooth, centered_smooth
    rng = np.random.default_rng(0)
    y = rng.normal(size=(60, 4))
    a = causal_smooth(y, 5)
    assert np.allclose(a[10], y[6:11].mean(0)) and np.allclose(a[0], y[0])
    for t in (0, 3, 20, 59):
        y2 = y.copy()
        y2[t + 1:] = 1e6                                             # change every future frame
        assert np.allclose(causal_smooth(y2, 5)[: t + 1], a[: t + 1])
    assert not np.allclose(centered_smooth(y, 5)[10], a[10])         # the target does look ahead
    assert np.allclose(centered_smooth(y, 5)[10], a[12])             # = causal mean 2 frames later
    v = _one_cycle_videos([120], {"c0": 0})[0]
    ys = Scaler().fit([v.y])
    x = model_inputs(v, ys, {"smooth_frames": 5})
    v.y[80:, :] = v.y[80:, :] * 3 + 100
    assert np.allclose(model_inputs(v, ys, {"smooth_frames": 5})[:80], x[:80], equal_nan=True)
    tr = v.cols.index("transfer")
    assert np.array_equal(np.isnan(x[:, tr]), np.isnan(ys.transform(v.y)[:, tr]))   # flag not smoothed


def test_pca_scaler_and_ridge_never_see_the_test_cycles():
    from droplet.stage3.baselines import RidgeBank
    from droplet.stage3.features import shape_pcs_from_sdf
    from droplet.stage3.train import fit_scalers
    split = {"c0": 0, "c1": 0, "c2": 0, "c3": 1, "c4": 2}
    lengths = [240, 260, 250, 230, 245]
    rng = np.random.default_rng(1)
    sdf = {f"c{i}": rng.normal(size=(n, 30)).astype(np.float32) for i, n in enumerate(lengths)}
    train = [s for s, v in split.items() if v == 0]
    pcs, pca = shape_pcs_from_sdf(sdf, train, 4)
    sdf2 = {**sdf, "c4": sdf["c4"] * 5 + 3}                          # change the test cycle
    pcs2, pca2 = shape_pcs_from_sdf(sdf2, train, 4)
    assert np.allclose(pca["components"], pca2["components"]) and np.allclose(pca["mean"], pca2["mean"])
    assert all(np.allclose(pcs[s], pcs2[s]) for s in train + ["c3"])

    def fitted(scale_test):
        vids = _one_cycle_videos(lengths, split, k_shape=3)
        vids[4].y = vids[4].y * scale_test + 50 * (scale_test != 1)
        ys, us = fit_scalers(vids)
        bank = RidgeBank(20, [1, 10], ["area_mm2", "xc_mm"], ["area_mm2", "xc_mm", "shape_pc1"],
                         {"smooth_frames": 5}).fit(vids, ys)
        return ys, bank

    ys1, b1 = fitted(1.0)
    ys2, b2 = fitted(7.0)
    assert np.allclose(ys1.mean, ys2.mean) and np.allclose(ys1.std, ys2.std)
    for key, (w, b) in b1.coef.items():
        assert np.allclose(w, b2.coef[key][0]) and np.isclose(b, b2.coef[key][1])
    assert b1.info == b2.info                                        # same penalties, same row counts


def test_oscillating_states_step_matches_forward():
    torch.manual_seed(0)
    mcfg = dict(horizons_frames=[0, 1], quantiles=[0.1, 0.5, 0.9], d_model=32, n_layers=2,
                osc_states=True)
    m = build_model("ssm", 12, 4, mcfg).eval()
    for blk in m.blocks:
        torch.nn.init.normal_(blk.mixer.u_dt.weight, std=0.5)
        mix = blk.mixer
        dt0 = torch.nn.functional.softplus(mix.dt_proj.bias)
        period = 2 * np.pi / (dt0[:, None] * torch.exp(mix.omega_log)).detach()
        assert period.min() > 19.99 and period.max() < 100.01          # initial periods 20 .. 100
    x, xm, u = torch.randn(2, 40, 12), torch.ones(2, 40, 12), torch.randn(2, 40, 4)
    with torch.no_grad():
        full = m(x, xm, u)["q"]
        caches, steps = m.init_cache(2), []
        for t in range(40):
            o, caches = m.step(x[:, t], xm[:, t], u[:, t], caches)
            steps.append(o["q"])
        assert torch.allclose(torch.cat(steps, 1), full, atol=1e-4)
        # caches rebuilt from the forward states at frame t continue exactly like step()
        st = m(x[:, :25], xm[:, :25], u[:, :25], return_states=True)
        assert torch.allclose(st["q"], full[:, :25], atol=1e-4)
        c = m.caches_at(st["states"], torch.tensor([0, 1]), torch.tensor([24, 24]))
        o, _ = m.step(x[:, 25], xm[:, 25], u[:, 25], c)
        assert torch.allclose(o["q"][:, 0], full[:, 25], atol=1e-4)
    m2 = build_model("ssm", 12, 4, {**mcfg, "osc_states": False}).eval()
    with torch.no_grad():
        st = m2(x, xm, u, return_states=True)
        c = m2.caches_at(st["states"], torch.tensor([0, 1]), torch.tensor([9, 30]))
        o, _ = m2.step(x[[0, 1], [10, 31]], xm[:, 0], u[[0, 1], [10, 31]], c)
        assert torch.allclose(o["q"][:, 0], st["q"][[0, 1], [10, 31]], atol=1e-4)


# reference: commit 6fda58b (before the options existed), CPU, same data / seed / epochs
REFERENCE_6FDA58B = {"ssm": {"best_val": 1.5670357942581177, "nrmse_h30": 1.0777262338796954,
                             "skill_h30": 0.20905088293738205},
                     "lstm": {"best_val": 1.4385386109352112, "nrmse_h30": 1.0234745442651993,
                              "skill_h30": 0.25159820594869997}}
OFF = dict(target_mode="absolute", targets=None, smooth_frames=1, dropout=0.0,
           sequence_mode="window", shape_latent=0, forecast_mode="direct", osc_states=False)


@pytest.mark.parametrize("kind", ["ssm", "lstm"])
def test_every_option_off_reproduces_the_previous_run(synthetic_videos, tmp_path, kind):
    torch.set_num_threads(1)
    _, vids = synthetic_videos
    vids = vids[:3]
    res = {}
    for tag, extra in (("none", {}), ("off", OFF)):
        r = train_model(kind, vids, {**MCFG, "max_epochs": 2, **extra}, seed=0,
                        out_dir=tmp_path / tag, use_physics=False, log=lambda *a: None, device="cpu")
        s = score(r["model"], r["datasets"][2], r["scalers"][0], MCFG)
        res[tag] = {"best_val": r["result"]["best_val"], "nrmse_h30": s["nrmse_h30"],
                    "skill_h30": s["skill_h30"]}
    assert res["none"] == res["off"]                                 # keys at "off" = keys absent
    for k, ref in REFERENCE_6FDA58B[kind].items():                   # = the code before the options
        assert res["none"][k] == pytest.approx(ref, rel=1e-3), (k, res["none"][k], ref)


@pytest.mark.parametrize("step", ["V0", "V1", "V2", "V3", "V4", "V5"])
def test_every_ablation_step_trains_and_forecasts(tmp_path, step):
    from droplet.config import ROOT, load_config
    from droplet.stage3.features import options
    from droplet.stage3.train import fit_scalers, forecast_origins, free_rollout
    ra = _ablation_module()
    cfg = load_config(ROOT / "configs" / "package12.yaml")
    mcfg = {**ra.step_cfg(cfg, step), "max_epochs": 1, "batch_size": 8}
    o = options(mcfg)
    split = {"c0": 0, "c1": 0, "c2": 1, "c3": 2}
    vids = _one_cycle_videos([230, 250, 220, 240], split, k_shape=o["shape_latent"])
    scalers = fit_scalers(vids)
    Q, H = cfg["ablation"]["quantities"], cfg["ablation"]["horizons"]
    for kind in cfg["ablation"]["steps"][step]["models"]:
        r = train_model(kind, vids, mcfg, 0, tmp_path / kind, use_physics=False,
                        log=lambda *a: None, device="cpu", scalers=scalers)
        assert all(np.isfinite(h["train_total"]) for h in r["result"]["history"])
        f = forecast_origins(r["model"], vids[3], *scalers, mcfg, H, Q)
        assert f.shape == (240, len(H), len(Q), 3)
        assert np.isfinite(f[149:200, :, :, 1]).all()                 # every origin with 150 frames
        assert np.isfinite(f[19:149, 0, :, 1]).all()                  # ... and the short histories
        if o["forecast_mode"] == "rollout":
            tr = free_rollout(r["model"], vids[3], *scalers, mcfg, 149, Q)
            assert np.isnan(tr[:150]).all() and np.isfinite(tr[150:]).all()
        else:
            assert (f[149:200, :, :, 0] <= f[149:200, :, :, 2] + 1e-9).all()


def test_ablation_plan_and_metrics():
    from droplet.config import ROOT, load_config
    ra = _ablation_module()
    cfg = load_config(ROOT / "configs" / "package12.yaml")
    jobs = ra.job_list(cfg, "cycles")
    assert len(jobs) == 3 * (2 + 2 + 4)                              # ssm V0..V5, lstm V0, V1; 3 seeds
    assert {(j["step"], j["model"]) for j in jobs if j["model"] == "lstm"} == {("V0", "lstm"), ("V1", "lstm")}
    assert ra.matching_ridge(cfg, "V0") == "ridge_raw" and ra.matching_ridge(cfg, "V2") == "ridge_smooth"
    assert ra.matching_ridge(cfg, "V5") == "ridge_smooth_pca"
    rng = np.random.default_rng(0)
    y, hold = rng.normal(size=200), rng.normal(size=200)
    nan = np.full(200, np.nan)
    perfect = ra._metrics(y, y, y - 1, y + 1, hold)
    assert perfect["r2"] == 1.0 and perfect["skill"] == 1.0 and perfect["coverage80"] == 1.0
    same = ra._metrics(y, hold, nan, nan, hold)
    assert same["skill"] == 0.0 and np.isnan(same["coverage80"])
    mean = ra._metrics(y, np.full(200, y.mean()), nan, nan, hold)
    assert abs(mean["r2"]) < 1e-12


# ------------------------------------------------------------------------- learning curve
def _script_module(name):
    import importlib
    import sys
    from droplet.config import ROOT
    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))
    return importlib.import_module(name)


def _lc_cfg():
    from droplet.config import ROOT, load_config
    cfg = load_config(ROOT / "configs" / "package12.yaml")
    return cfg, _script_module("run_learning_curve").lc_cfg(cfg)


def test_learning_curve_subsets_are_nested_and_never_hold_a_test_cycle():
    from droplet.stage3 import learning_curve as LC
    cfg, lc = _lc_cfg()
    folds = lc["folds"]
    every = [s for f in folds.values() for s in f]
    assert len(every) == len(set(every)) == 12                       # the 4 folds test all 12 once
    for f, test in folds.items():
        pool = LC.pool_of(folds, f)
        assert len(pool) == 9 and not set(pool) & set(test)
        for r in lc["draws"]:
            subs = {k: LC.draw_subset(folds, f, r, k) for k in lc["ks"]}
            vals = {v for _, v in subs.values()}
            assert len(vals) == 1                                    # one validation cycle per draw
            for k, (sub, val) in subs.items():
                assert len(sub) == k and sub[0] == val and not set(sub) & set(test)
                split = LC.run_split(folds, f, r, k)
                assert sorted(s for s, v in split.items() if v == LC.TEST) == sorted(test)
                assert [s for s, v in split.items() if v == LC.VAL] == [val]
                assert sum(v == LC.TRAIN for v in split.values()) == k - 1
            ks = sorted(subs)
            for a, b in zip(ks, ks[1:]):
                assert subs[b][0][:a] == subs[a][0]                  # nested: 3 in 5 in 7 in 9
            assert sorted(subs[max(ks)][0]) == sorted(pool)          # k = 9 = the whole pool
        # the draws differ (seed 100 f + r)
        assert len({tuple(LC.draw_order(pool, f, r)) for r in lc["draws"]}) == len(lc["draws"])
    # the two shards split the folds, 24 runs each
    ra = _script_module("run_learning_curve")
    jobs = [ra.job_list(lc, s) for s in (0, 1)]
    assert [len(j) for j in jobs] == [24, 24]
    assert not {ra.tag(j) for j in jobs[0]} & {ra.tag(j) for j in jobs[1]}
    queues, load = ra.plan_queues(jobs[0], lc["est_minutes_k9"])
    assert sum(map(len, queues)) == 24 and abs(load[0] - load[1]) <= lc["est_minutes_k9"]


def test_learning_curve_scaler_and_ridge_never_see_the_test_cycles():
    from droplet.stage3 import learning_curve as LC
    from droplet.stage3.baselines import RidgeBank
    from droplet.stage3.train import fit_scalers
    folds = {1: ["c0", "c1"], 2: ["c2", "c3"], 3: ["c4", "c5"]}
    split = LC.run_split(folds, 1, 0, 3)
    lengths = [200, 210, 220, 205, 215, 225]
    names = [f"c{i}" for i in range(6)]

    def fitted(scale_test):
        vids = _one_cycle_videos(lengths, {s: split.get(s, 0) for s in names})
        vids = [v for v in vids if v.name in split]                  # pool cycles outside: absent
        for v in vids:
            if split[v.name] == LC.TEST:
                v.y = v.y * scale_test + 50 * (scale_test != 1)
        ys, us = fit_scalers(vids)
        bank = RidgeBank(20, [1, 10], ["area_mm2", "xc_mm"], ["area_mm2", "xc_mm"],
                         {"smooth_frames": 1}).fit(vids, ys)
        return ys, us, bank

    ys1, us1, b1 = fitted(1.0)
    ys2, us2, b2 = fitted(9.0)
    assert np.allclose(ys1.mean, ys2.mean) and np.allclose(ys1.std, ys2.std)
    assert np.allclose(us1.mean, us2.mean, equal_nan=True)
    for key, (w, b) in b1.coef.items():
        assert np.allclose(w, b2.coef[key][0]) and np.isclose(b, b2.coef[key][1])
    assert b1.info == b2.info


def _fake_shard(root, lc, folds, keys, rng):
    """Prediction files + done.json like scripts/run_learning_curve.py writes them."""
    import json
    from droplet.stage3 import learning_curve as LC
    Q, H = lc["quantities"], lc["horizons"]
    for f, k, r in keys:
        test = folds[f]
        series = {s: rng.normal(size=(260, len(Q))).cumsum(0) for s in test}
        preds = {"ssm": {s: series[s][:, None, :, None] + rng.normal(size=(260, len(H), len(Q), 3)) for s in test},
                 "ridge": {s: series[s][:, None, :] + rng.normal(size=(260, len(H), len(Q))) for s in test},
                 "hold": {s: np.repeat(series[s][:, None, :], len(H), 1) for s in test}}
        preds["ssm_step800"] = preds["ssm"]                            # the last monitored step
        for m, p in preds.items():
            np.savez_compressed(root / f"predictions_{f}_{k}_{r}_{m}.npz", **LC.flatten(test, series, p, H, Q))
        d = root / "runs" / f"f{f}_k{k}_r{r}"
        d.mkdir(parents=True)
        json.dump({"fold": f, "k": k, "r": r, "seed": r, "draw_seed": 100 * f + r, "val_cycle": "v",
                   "train_cycles": ["a", "b"], "current_mix": "130:3", "test_cycles": test,
                   "train_frames": 500, "train_windows": 40, "val_windows": 9, "epochs": 5,
                   "shard": int(f > 2), "queue": 0, "gpu": "cpu", "seconds": 60.0,
                   "ssm_seconds": 50.0, "ridge_seconds": 1.0}, open(d / "done.json", "w"))


def test_learning_curve_merge_does_not_depend_on_the_shard_order(tmp_path):
    mg = _script_module("merge_learning_curve")
    cfg, lc = _lc_cfg()
    folds = {1: ["a0", "a1", "a2"], 2: ["b0", "b1", "b2"], 3: ["c0", "c1", "c2"], 4: ["d0", "d1", "d2"]}
    lc = {**lc, "length_groups": {"long": folds[1] + folds[3] + ["b0"], "short": ["b1", "b2"] + folds[4]}}
    rng = np.random.default_rng(3)
    s0, s1 = tmp_path / "shard0", tmp_path / "shard1"
    s0.mkdir(), s1.mkdir()
    _fake_shard(s0, lc, folds, [(f, k, r) for f in (1, 2) for k in (3, 9) for r in (0, 1)], rng)
    _fake_shard(s1, lc, folds, [(f, k, r) for f in (3, 4) for k in (3, 9) for r in (0, 1)], rng)
    a, ra_, _ = mg.merge([s0, s1], lc)
    b, rb_, _ = mg.merge([s1, s0], lc)
    key = ["fold", "k", "r", "model", "cycle", "quantity", "horizon"]
    a = a.astype({"fold": str}).sort_values(key).reset_index(drop=True)
    b = b.astype({"fold": str}).sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    grp = a[(a.fold == "all") & (a.cycle == "all") & (a.group != "all")]
    assert set(grp.group) == {"long", "short"}
    n_g = grp[grp.model == "hold"].groupby(["group", "k", "r", "quantity", "horizon"]).n.sum()
    n_all = a[(a.fold == "all") & (a.cycle == "all") & (a.group == "all") & (a.model == "hold")
              ].groupby(["k", "r", "quantity", "horizon"]).n.sum()
    assert (n_g.groupby(["k", "r", "quantity", "horizon"]).sum() == n_all).all()   # groups split the 12
    pooled = a[(a.fold == "all") & (a.cycle == "all") & (a.group == "all")]
    assert set(pooled.n_folds) == {4} and len(pooled) == 2 * 2 * 4 * len(lc["quantities"]) * len(lc["horizons"])
    hold = pooled[pooled.model == "hold"]
    assert np.allclose(hold.skill, 0.0)                               # hold against itself
    # only origins with >= min_seen frames seen are scored
    n_expect = 12 * sum(260 - h - (lc["min_seen"] - 1) for h in lc["horizons"]) / len(lc["horizons"])
    assert np.allclose(pooled.groupby("horizon").n.first().mean(), n_expect)
    st = pooled[pooled.model == "ssm_step800"].set_index(["k", "r", "quantity", "horizon"]).r2
    fin = pooled[pooled.model == "ssm"].set_index(["k", "r", "quantity", "horizon"]).r2
    assert len(st) and np.allclose(st.sort_index(), fin.sort_index())          # step 800 = final
    mg.write_summary(a, ra_, [], lc, tmp_path / "summary.md", 8, old=a, label_old="itself")
    mg.plot(a, lc, tmp_path / "lc.png")
    mg.plot_by_length(a, lc, tmp_path / "lc_len.png")
    txt = (tmp_path / "summary.md").read_text()
    assert (tmp_path / "lc_len.png").exists() and "Table 1" in txt and "Table 4" in txt and "Table 5" in txt
    assert "Table 6" in txt and "Table 7" in txt


def test_learning_curve_fixed_variant_trains_on_every_drawn_cycle():
    from droplet.stage3 import learning_curve as LC
    cfg, lc0 = _lc_cfg()
    lc = _script_module("run_learning_curve").lc_cfg(cfg, "fixed")
    assert lc["validation"] is False and lc["model"]["fixed_steps"] == 800
    for f in lc["folds"]:
        for r in lc["draws"]:
            for k in lc["ks"]:
                a = LC.run_split(lc["folds"], f, r, k)
                b = LC.run_split(lc["folds"], f, r, k, validation=False)
                assert sorted(a) == sorted(b)                       # same drawn cycles as before
                assert sum(v == LC.TRAIN for v in b.values()) == k and LC.VAL not in b.values()
    alphas = _script_module("run_learning_curve").ridge_alphas(lc)
    from droplet.stage3.baselines import ALPHAS
    assert np.isclose(min(alphas), min(ALPHAS) / 100) and np.isclose(max(alphas), max(ALPHAS) * 100)


def test_ridge_leave_one_cycle_out_uses_training_cycles_only():
    from droplet.stage3.baselines import RidgeBank
    from droplet.stage3.train import fit_scalers
    split = {"c0": 0, "c1": 0, "c2": 0, "c3": 2, "c4": 1}
    lengths = [200, 210, 220, 205, 215]

    def fitted(scale_other):
        vids = _one_cycle_videos(lengths, split)
        for v in vids:
            if split[v.name] != 0:
                v.y = v.y * scale_other + 50 * (scale_other != 1)
        ys, _ = fit_scalers(vids)
        return ys, RidgeBank(20, [1, 10], ["area_mm2", "xc_mm"], ["area_mm2", "xc_mm"],
                             {"smooth_frames": 1}).fit_cv(vids, ys), vids

    ys, b1, vids = fitted(1.0)
    _, b2, _ = fitted(9.0)
    for key, (w, b) in b1.coef.items():
        assert np.allclose(w, b2.coef[key][0]) and np.isclose(b, b2.coef[key][1])
    assert b1.info == b2.info and all(x["n_folds"] == 3 for x in b1.info.values())
    # the final model = plain ridge on every training row with the chosen penalty
    from droplet.stage3.baselines import _rows
    for h in (1, 10):
        X, Y = [], []
        for v in vids[:3]:
            xz, tz, ii, oi = b1._series(v, ys)
            _, x, y = _rows(xz, tz, len(v.y), 20, h, ii, oi, v.split, 0)
            X.append(x), Y.append(y)
        X, Y = np.concatenate(X), np.concatenate(Y)
        for qi, q in enumerate(["area_mm2", "xc_mm"]):
            a = b1.info[f"h{h}/{q}"]["alpha"]
            Xc = X - X.mean(0)
            w = np.linalg.solve(Xc.T @ Xc + a * np.eye(X.shape[1]), Xc.T @ (Y[:, qi] - Y[:, qi].mean()))
            assert np.allclose(w, b1.coef[(h, q)][0], rtol=1e-5, atol=1e-8)


def test_fixed_steps_training_keeps_the_last_step(synthetic_videos, tmp_path):
    _, vids = synthetic_videos
    cfg = {**MCFG, "fixed_steps": 6, "log_every": 2, "monitor_steps": [3, 6], "batch_size": 4}
    seen = []

    def monitor(model, step):
        seen.append(step)
        return {"ok": True}

    r = train_model("ssm", vids, cfg, seed=0, out_dir=tmp_path, log=lambda *a: None, monitor=monitor)
    res = r["result"]
    assert seen == [3, 6] and res["fixed_steps"] == 6 and np.isnan(res["best_val"])
    assert [h["step"] for h in res["history"] if "train_total" in h] == [2, 4, 6]
    assert res["history"][-2]["lr"] == pytest.approx(0.0, abs=1e-12)          # cosine to 0 at step 6
    assert res["checkpoint_selected_on"].startswith("last step")
    st = res["train_stats"]
    assert st["steps"] == 6 and st["train_seconds"] > 0 and st["s_per_step_median"] > 0
    assert st["final_train_loss"] == res["history"][-2]["train_total"]
    assert np.isfinite(res["val_loss_last"]) == any((v.split == 1).any() for v in vids)
    saved = torch.load(res["checkpoint"], map_location="cpu")["state_dict"]
    for k, v in r["model"].state_dict().items():
        assert torch.equal(v.cpu(), saved[k])


# ------------------------------------------------------------- experiment wave options
def test_linear_branch_starts_as_the_plain_ssm():
    cfg = dict(horizons_frames=[0, 1, 10], quantiles=[0.1, 0.5, 0.9], d_model=16, n_layers=1, d_state=4)
    torch.manual_seed(0)
    a = build_model("ssm", 6, 4, cfg)
    torch.manual_seed(0)
    b = build_model("ssm", 6, 4, {**cfg, "linear_branch": 20})
    x, m, u = torch.randn(2, 30, 6), torch.ones(2, 30, 6), torch.zeros(2, 30, 4)
    assert torch.allclose(a(x, m, u)["q"], b(x, m, u)["q"])          # zero-initialised branch
    with torch.no_grad():
        b.lin.W[0, 0, 1] = 1.0                                         # column 0, k = 0 (frame t), head 1
    d = b(x, m, u)["q"] - a(x, m, u)["q"]
    assert torch.allclose(d[:, :, 1, 0, 1], x[:, :, 0], atol=1e-5)     # offset = x(t) of column 0
    assert torch.allclose(d[:, :, 0], torch.zeros_like(d[:, :, 0]))
    # causal: frame t never sees t + 1
    x2 = x.clone(); x2[:, 20:] += 5.0
    assert torch.allclose(b(x2, m, u)["q"][:, :20], b(x, m, u)["q"][:, :20], atol=1e-5)


def test_input_noise_only_in_training(synthetic_videos):
    from droplet.stage3.train import _step_losses
    b, _ = _batch(synthetic_videos[1])
    cfg = {**MCFG, "input_noise": 0.5}
    m = build_model("ssm", len(STATE_COLS), b["u"].shape[-1], cfg)
    m.eval()
    l1 = _step_losses(m, b, cfg, None, False)[1]["total"]
    l2 = _step_losses(m, b, cfg, None, False)[1]["total"]
    assert torch.allclose(l1, l2)                                      # eval: no noise
    m.train()
    torch.manual_seed(1)
    l3 = _step_losses(m, b, cfg, None, False)[1]["total"]
    assert not torch.allclose(l1, l3)


def test_residual_base_shifts_targets_and_forecast(synthetic_videos):
    import copy
    from droplet.stage3.dataset import series_arrays, target_mask
    from droplet.stage3.train import fit_scalers, forecast_origins
    v = copy.deepcopy(synthetic_videos[1][0])
    ys, us = fit_scalers([v])
    H = MCFG["horizons_frames"]
    a0 = series_arrays(v, ys, us, H, target_mask())
    v.base = np.full((len(v.y), len(H), len(v.cols)), 0.25, np.float32)
    a1 = series_arrays(v, ys, us, H, target_mask())
    ok = a0["fut_mask"] > 0
    assert np.allclose((a0["fut"] - a1["fut"])[ok], 0.25)
    m = build_model("ssm", len(v.cols), a0["u"].shape[-1], MCFG)
    q = ["area_mm2"]
    f1 = forecast_origins(m, v, ys, us, MCFG, [1], q)
    v.base = None
    f0 = forecast_origins(m, v, ys, us, MCFG, [1], q)
    c = v.cols.index("area_mm2")
    d = (f1 - f0)[np.isfinite(f0)]
    assert np.allclose(d, 0.25 * ys.std[c], rtol=1e-4)


def test_transformer_is_causal():
    from droplet.stage3.model import build_model
    torch.manual_seed(0)
    m = build_model("transformer", 3, 2, {"quantiles": [0.1, 0.5, 0.9], "horizons_frames": [1, 5]}).eval()
    x, u = torch.randn(1, 20, 3), torch.randn(1, 20, 2)
    a = m(x, torch.ones_like(x), u)["q"]
    x2 = x.clone(); x2[:, 12:] += 5.0                                   # change the future only
    b = m(x2, torch.ones_like(x2), u)["q"]
    assert torch.allclose(a[:, :12], b[:, :12], atol=1e-5) and not torch.allclose(a[:, 12:], b[:, 12:])


_SSM_CFG = {"quantiles": [0.1, 0.5, 0.9], "horizons_frames": [1, 5], "d_model": 16, "n_layers": 2,
            "d_state": 4}


@pytest.mark.parametrize("extra", [{}, {"selective": "lti"}, {"selective": "fixdelta"},
                                   {"control_in_delta": False}, {"linear_branch": 6}])
def test_ssm_is_causal(extra):
    torch.manual_seed(0)
    m = build_model("ssm", 3, 2, {**_SSM_CFG, **extra}).eval()
    x, u = torch.randn(1, 20, 3), torch.randn(1, 20, 2)
    a = m(x, torch.ones_like(x), u)["q"]
    x2, u2 = x.clone(), u.clone()
    x2[:, 12:] += 5.0                                                   # change the future only
    u2[:, 12:] -= 3.0
    b = m(x2, torch.ones_like(x2), u2)["q"]
    assert torch.allclose(a[:, :12], b[:, :12], atol=1e-5) and not torch.allclose(a[:, 12:], b[:, 12:])


@pytest.mark.parametrize("extra", [{}, {"selective": "lti"}, {"selective": "fixdelta"},
                                   {"control_in_delta": False}, {"linear_branch": 6}])
def test_ssm_recurrent_equals_window(extra):
    """step() frame by frame from an empty state == forward() on the same frames."""
    torch.manual_seed(1)
    m = build_model("ssm", 3, 2, {**_SSM_CFG, **extra}).eval()
    for blk in m.blocks:                                                # non-trivial control path
        torch.nn.init.normal_(blk.mixer.u_dt.weight, std=0.3)
    if m.lin is not None:
        torch.nn.init.normal_(m.lin.W, std=0.3)
    x, u = torch.randn(1, 15, 3), torch.randn(1, 15, 2)
    xm = (torch.rand(1, 15, 3) > 0.2).float()
    with torch.no_grad():
        w = m(x, xm, u)["q"][0]                                         # (L, H, D, Q)
        c = m.init_cache(1)
        rec = []
        for t in range(15):
            st, c = m.step(x[:, t], xm[:, t], u[:, t], c)
            rec.append(st["q"][0, 0])
    assert torch.allclose(torch.stack(rec), w, atol=1e-4)


def test_linbranch_recurrent_equals_window():
    torch.manual_seed(2)
    m = build_model("ssm", 3, 2, {**_SSM_CFG, "linear_branch": 6}).eval()
    torch.nn.init.normal_(m.lin.W, std=0.5)
    torch.nn.init.normal_(m.lin.c, std=0.5)
    x, u = torch.randn(1, 12, 3), torch.randn(1, 12, 2)
    xm = torch.ones_like(x)
    with torch.no_grad():
        w = m(x, xm, u)["q"][0, -1]
        c = m.init_cache(1)
        for t in range(12):
            st, c = m.step(x[:, t], xm[:, t], u[:, t], c)
    assert torch.allclose(st["q"][0, 0], w, atol=1e-4)


def test_selective_variants_differ_in_parameters():
    base = build_model("ssm", 3, 2, _SSM_CFG)
    lti = build_model("ssm", 3, 2, {**_SSM_CFG, "selective": "lti"})
    fix = build_model("ssm", 3, 2, {**_SSM_CFG, "selective": "fixdelta"})
    assert hasattr(lti.blocks[0].mixer, "B_c") and hasattr(fix.blocks[0].mixer, "delta_c")
    assert not hasattr(base.blocks[0].mixer, "delta_c")
    with pytest.raises(ValueError):
        build_model("transformer", 3, 2, {**_SSM_CFG, "selective": "lti"})


def test_grad_accum_matches_full_batch(synthetic_videos, tmp_path):
    """model.grad_accum splits each batch into micro-batches; the trained weights stay close."""
    _, vids = synthetic_videos
    cfg = {**MCFG, "fixed_steps": 3, "log_every": 1, "batch_size": 8}
    a = train_model("ssm", vids, cfg, seed=0, out_dir=tmp_path / "a", log=lambda *x: None)["model"]
    b = train_model("ssm", vids, {**cfg, "grad_accum": 2}, seed=0, out_dir=tmp_path / "b", log=lambda *x: None)["model"]
    for (k, x), y in zip(a.state_dict().items(), b.state_dict().values()):
        assert torch.allclose(x.float(), y.float(), atol=5e-3), k
