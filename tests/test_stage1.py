import json

import cv2
import numpy as np
import pandas as pd
import pytest

from droplet.config import Geometry
from droplet.io import is_label_table, parse_video_name
from droplet.stage1.annotations import (base_stem, iou, labelme_to_label, mask_to_labelme,
                                        rle_decode, rle_encode, split_stem, split_train_val,
                                        to_pipeline_roi)
from droplet.stage1.descriptors import compute_descriptors
from droplet.stage1.events import cycle_ids, detect_transfers, transferred_volume


def geom(**kw):
    g = dict(roi_origin=(0, 0), roi_size=128, tip=np.array([40.0, 40.0]),
             wire_dir=np.array([1.0, 0.0]), wire_diameter_px=10.0)
    g.update(kw)
    return Geometry(**g)


def disk(cx, cy, r, n=128):
    yy, xx = np.mgrid[0:n, 0:n]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2


def test_parse_video_name():
    assert parse_video_name("No 26 1500 mms 35mms.mov") == {
        "condition_id": 26, "param_a_raw": 1500.0, "param_b_raw": 35.0}
    assert parse_video_name("No 31 4 mm from melt pool.mov") == {
        "condition_id": 31, "param_a_raw": None, "param_b_raw": None, "wire_to_pool_mm_raw": 4.0}
    assert parse_video_name("No 27 0.0 mm from melt pool.mov")["wire_to_pool_mm_raw"] == 0.0
    assert parse_video_name("other.mov")["condition_id"] is None


def test_descriptors_of_a_disk_match_analytic_values():
    r = 20
    m = disk(40, 40, r)
    d = compute_descriptors(m, np.full(m.shape, 100, np.uint8), geom(), mm_per_px=0.1)
    assert d["area_mm2"] == pytest.approx(np.pi * (r * 0.1) ** 2, rel=0.02)
    assert d["d_eq_mm"] == pytest.approx(2 * r * 0.1, rel=0.01)
    # solid of revolution of a disk about a diameter = sphere
    assert d["volume_mm3"] == pytest.approx(4 / 3 * np.pi * (r * 0.1) ** 3, rel=0.05)
    assert d["aspect"] == pytest.approx(1.0, abs=0.02)
    assert (d["xc_mm"], d["yc_mm"]) == (pytest.approx(4.0), pytest.approx(4.0))


def test_gap_to_pool_line():
    g = geom(pool_line=np.array([[0.0, 100.0], [127.0, 100.0]]))
    d = compute_descriptors(disk(40, 50, 10), np.zeros((128, 128), np.uint8), g, 1.0)
    assert d["gap_mm"] == pytest.approx(40.0, abs=1.0)  # lowest point y=60 -> 40 px above y=100


def test_transfer_detection_sawtooth_and_flash():
    a = np.tile(np.linspace(1, 3, 50), 6)          # 6 growth ramps, 5 abrupt drops
    glare = np.full_like(a, 100.0)
    glare[120] = 255.0                              # flash inside a ramp -> also an event
    f = detect_transfers(a, glare, refractory_frames=5, glare_mode="or")
    assert set(np.where(f)[0]) == {50, 100, 120, 150, 200, 250}
    for mode in ("confirm", "off"):                 # a flash alone is not a transfer
        assert set(np.where(detect_transfers(a, glare, refractory_frames=5, glare_mode=mode))[0]) \
            == {50, 100, 150, 200, 250}
    c = cycle_ids(f)
    assert c[0] == -1 and c[50] == 0 and c[-1] == 5
    q = transferred_volume(a, f)
    assert q[50] == pytest.approx(2.0) and q.sum() > 0


# ------------------------------------------------------------ Droplet Mask Studio (RLE) labels
def test_rle_round_trip_random_empty_and_leading_foreground():
    rng = np.random.default_rng(0)
    w, h = 220, 160
    for m in (rng.random((h, w)) < 0.3, np.zeros((h, w), bool), np.ones((h, w), bool),
              disk(110, 80, 40, 220)[:h]):
        runs = rle_encode(m)
        assert sum(runs) == w * h
        assert np.array_equal(rle_decode(runs, w, h), m)
        assert np.array_equal(rle_decode(",".join(map(str, runs)), w, h), m)   # studio: a string
    assert rle_encode(np.zeros((h, w), bool)) == [w * h]
    first = np.zeros((2, 3), bool)
    first[0, 0] = first[1, 2] = True                    # starts (and ends) with foreground
    assert rle_encode(first) == [0, 1, 4, 1]
    assert rle_decode("0,1,4,1", 3, 2).tolist() == first.tolist()
    assert rle_decode([1, 2, 3], 3, 2).tolist() == [[False, True, True], [False, False, False]]


@pytest.mark.parametrize("runs", [[5], [3, 4], "2,2,1", [7, -1]])
def test_rle_decode_rejects_runs_that_do_not_fill_the_image(runs):
    with pytest.raises(ValueError):
        rle_decode(runs, 3, 2)


def test_label_roi_is_pasted_at_the_right_place_and_clipped():
    src = [715, 390, 220, 160]                          # label ROI [x0, y0, w, h]
    full = np.ones((160, 220), bool)
    out, cut = to_pipeline_roi(full, src, [672, 322], 256)
    assert out.shape == (256, 256)
    assert out[68:228, 43:256].all() and out.sum() == 160 * (256 - 43)
    assert cut == 160 * 7                               # columns 256..262 fall off the right edge
    one = np.zeros((160, 220), bool)
    one[10, 20] = True                                  # full-frame pixel (735, 400)
    out, cut = to_pipeline_roi(one, src, [672, 322], 256)
    assert cut == 0 and np.argwhere(out).tolist() == [[78, 63]]
    edge = np.zeros((160, 220), bool)
    edge[5, 212] = edge[5, 213] = True                  # x = 255 kept, x = 256 cut
    out, cut = to_pipeline_roi(edge, src, [672, 322], 256)
    assert cut == 1 and np.argwhere(out).tolist() == [[73, 255]]
    with pytest.raises(ValueError):
        to_pipeline_roi(np.ones((10, 10), bool), src, [672, 322], 256)


def test_mask_to_labelme_round_trip(tmp_path):
    m = disk(120, 110, 37, 256) | disk(150, 120, 22, 256)      # droplet-like blob
    m |= disk(40, 200, 6, 256)                                  # second component
    ann = mask_to_labelme(m, "f00010.png")
    assert {s["label"] for s in ann["shapes"]} == {"droplet"} and len(ann["shapes"]) == 2
    assert (ann["imageHeight"], ann["imageWidth"]) == (256, 256)
    path = tmp_path / "f00010.json"
    path.write_text(json.dumps(ann))
    back = labelme_to_label(path, m.shape)
    assert set(np.unique(back)) == {0, 1}
    assert iou(back == 1, m) >= 0.999
    assert mask_to_labelme(np.zeros((8, 8), bool))["shapes"] == []


def test_no_fake_transfer_at_the_edges_of_an_invalid_block():
    a = np.tile(np.linspace(1, 3, 50), 4)               # real drops at 50, 100, 150
    clean = set(np.where(detect_transfers(a, refractory_frames=5))[0])
    assert clean == {50, 100, 150}
    gap = a.copy()
    gap[20:30] = np.nan                                 # invalid block inside a growth ramp
    glare = np.full_like(a, 100.0)
    glare[70:74] = np.nan
    f = detect_transfers(gap, glare, refractory_frames=20)
    assert set(np.where(f)[0]) == clean                 # nothing at 20 (start) or 30 (end)
    # a real drop hidden by a short block is dated at the first valid frame after it
    short = a.copy()
    short[98:103] = np.nan
    assert set(np.where(detect_transfers(short, refractory_frames=20))[0]) == {50, 103, 150}
    # ... but nothing is inferred across a block longer than the refractory period
    long_ = a.copy()
    long_[90:115] = np.nan
    assert set(np.where(detect_transfers(long_, refractory_frames=20))[0]) == {50, 150}
    # leading / trailing invalid blocks and an all-invalid series are harmless
    ends = a.copy()
    ends[:7] = ends[-7:] = np.nan
    assert set(np.where(detect_transfers(ends, refractory_frames=5))[0]) == clean
    assert detect_transfers(np.full(30, np.nan), np.full(30, np.nan)).sum() == 0


def test_transferred_volume_uses_the_valid_frames_around_the_event():
    v = np.tile(np.linspace(1, 3, 50), 3)
    v[48:52] = np.nan                                   # the drop at 50 is hidden
    f = np.zeros(len(v), int)
    f[52] = f[100] = 1
    q = transferred_volume(v, f)
    assert q[52] == pytest.approx(v[47] - v[52]) and q[100] == pytest.approx(2.0)
    assert np.isfinite(q).all() and (q[f == 0] == 0).all()
    assert transferred_volume(v, f, max_gap=3)[52] == 0  # 4 missing frames > max_gap
    f2 = np.zeros(len(v), int)
    f2[50] = 1                                          # flag on an invalid frame (arc flash)
    assert transferred_volume(v, f2)[50] == pytest.approx(v[47] - v[52])
    assert cycle_ids(f).tolist()[51:53] == [-1, 0]      # cycle_ids: unchanged meaning


def test_train_val_split_of_one_video_is_disjoint_purged_and_val_is_manual():
    rng = np.random.default_rng(1)
    labels = []
    for k in range(600):
        l = {"frame": k, "review": bool(rng.random() < 0.05)}
        if rng.random() < 0.9:
            l["auto"] = True                            # the studio omits `auto` on manual masks
        elif rng.random() < 0.5:
            l["auto"] = False
        labels.append(l)
    by_frame = {l["frame"]: l for l in labels}
    auto = lambda f: by_frame[f].get("auto", False)     # noqa: E731
    for use, purge, every in (("trusted", 60, 1), ("all", 0, 3), ("manual", 120, 1)):
        train, val = split_train_val(labels, 600, val_frac=0.25, purge=purge, use=use, every=every)
        assert train and val and not set(train) & set(val)          # no frame in both
        assert max(train) < 450 - purge and min(val) >= 450         # cut = 600 * 0.75
        assert min(val) - max(train) > purge
        assert not any(auto(f) for f in val)                        # val: hand-drawn only
        assert set(val) == {f for f in range(450, 600) if not auto(f)}
        if use == "manual":
            assert not any(auto(f) for f in train)
        if use == "trusted":
            assert any(auto(f) for f in train)
            assert not any(auto(f) and by_frame[f]["review"] for f in train)
        if use == "all":
            assert any(auto(f) and by_frame[f]["review"] for f in train)
            assert all(f % 3 == 0 for f in train if auto(f))
    with pytest.raises(ValueError):
        split_train_val(labels, 600, use="some")
    assert base_stem(split_stem("No 26 1500 mms 35mms", "val")) == "No 26 1500 mms 35mms"
    assert base_stem("No 26 1500 mms 35mms") == "No 26 1500 mms 35mms"


def test_label_mask_table_is_recognised(tmp_path):
    csv = tmp_path / "v.csv"
    assert not is_label_table(csv)
    csv.write_text("frame\n0\n")
    assert not is_label_table(csv)                      # no sidecar
    (tmp_path / "v.json").write_text(json.dumps({"method": "unet"}))
    assert not is_label_table(csv)
    (tmp_path / "v.json").write_text(json.dumps({"method": "label_masks"}))
    assert is_label_table(csv)


def test_unet_trains_and_evaluates_without_wire_labels(tmp_path):
    """Imported masks only have 'droplet': no error, and no IoU for the absent class."""
    from droplet.stage1.unet import CompactUNet, MaskDataset, evaluate_unet, train_unet
    rng = np.random.default_rng(0)
    for part, frames in (("v__train", (0, 1, 2, 3)), ("v__val", (9,))):
        d = tmp_path / part
        d.mkdir()
        cv2.imwrite(str(d / "_median.png"), np.full((32, 32), 120, np.uint8))
        for k in frames:
            m = disk(16, 16, 6 + k % 3, 32)
            img = np.where(m, 40, 200).astype(np.uint8) + rng.integers(0, 10, (32, 32), dtype=np.uint8)
            cv2.imwrite(str(d / f"f{k:05d}.png"), img)
            (d / f"f{k:05d}.json").write_text(json.dumps(mask_to_labelme(m)))
    best = train_unet(tmp_path, ["v__train"], ["v__val"], tmp_path / "u.pt", epochs=2,
                      batch_size=2, base=4, log=lambda *a: None)
    assert (tmp_path / "u.pt").exists() and np.isfinite(best["val_iou_droplet"])
    assert "iou_wire" not in best and best["n_wire"] == 0 and best["n_droplet"] == 1
    res = evaluate_unet(CompactUNet(base=4), MaskDataset(tmp_path, ["v__val"]))
    assert "iou_wire" not in res and 0.0 <= res["iou_droplet"] <= 1.0


def test_glare_alone_never_creates_a_transfer_in_confirm_mode():
    a = np.linspace(3000, 6000, 300)                    # steady growth, no drop
    glare = np.full(300, 0.01)
    glare[100:110] = 0.1                                # arc flash
    f, info = detect_transfers(a, glare, return_info=True)
    assert f.sum() == 0 and info["glare_jumps"] >= 1 and info["glare_confirmed"] == 0
    assert detect_transfers(a, glare, glare_mode="or").sum() == 1
    with pytest.raises(ValueError):
        detect_transfers(a, glare, glare_mode="and")


def test_lasting_area_drop_is_exactly_one_transfer():
    a = np.concatenate([np.linspace(4000, 5000, 100), np.linspace(3000, 3600, 100)])   # -40 %
    glare = np.full(200, 0.01)
    glare[99:104] = 0.1
    f, info = detect_transfers(a, glare, return_info=True)
    assert np.where(f)[0].tolist() == [100] and info["glare_confirmed"] == 1
    assert np.where(detect_transfers(a, glare_mode="off"))[0].tolist() == [100]
    # the drop is hidden by invalid frames: dated at the glare jump inside them, same Q
    h = a.copy()
    h[97:103] = np.nan
    assert np.where(detect_transfers(h))[0].tolist() == [103]
    f = detect_transfers(h, glare)
    assert np.where(f)[0].tolist() == [99]
    assert transferred_volume(h, f)[99] == pytest.approx(h[96] - h[103])


def test_single_small_mask_between_normal_ones_is_not_a_transfer():
    a = np.linspace(3000, 3300, 120)
    a[60] = 800.0                                       # one bad mask
    assert detect_transfers(a).sum() == 0
    assert detect_transfers(a, persist_frames=0).sum() == 1          # the legacy rule fires
    lone = np.full(120, np.nan)                         # ... also when its neighbours are invalid
    lone[:50], lone[70:] = a[:50], a[70:]
    lone[60] = 800.0
    assert detect_transfers(lone).sum() == 0


def test_finalize_removes_flags_without_transferred_volume():
    from droplet.io import event_config
    from droplet.stage1.descriptors import DESCRIPTORS
    from droplet.stage1.extract import finalize
    n = 200
    area = np.concatenate([np.linspace(4000, 5000, 100), np.linspace(3000, 3600, 100)])
    df = pd.DataFrame({k: np.zeros(n) for k in DESCRIPTORS + ["spatter_blobs", "frame", "t_s"]})
    df["valid"], df["area_mm2"], df["glare"] = 1, area, 0.01
    df["volume_mm3"] = area ** 1.5
    out = finalize(df.copy(), 60.0, {})
    assert out["transfer"].sum() == 1 and out.attrs["events"]["dropped_zero_q"] == 0
    df["volume_mm3"] = np.linspace(1, 2, n)             # area drops but no volume is lost
    out = finalize(df.copy(), 60.0, {})
    ev = out.attrs["events"]
    assert out["transfer"].sum() == 0 and ev["dropped_zero_q"] == 1 and ev["dropped_zero_q_frames"] == [100]
    assert (out["cycle"] == -1).all()
    cfg = {"events": {"glare_mode": "confirm", "persist_frames": 5, "baseline": {"glare_mode": "or", "persist_frames": 0}}}
    assert event_config(cfg, "classical") == {"glare_mode": "or", "persist_frames": 0}
    assert event_config(cfg, "label_masks") == {"glare_mode": "confirm", "persist_frames": 5}


def test_transfer_inside_a_review_stretch_is_not_lost():
    """valid = 0 keeps a frame out of the model, not out of the event detection: a lasting 50 %
    drop whose frames are all flagged for review is exactly one transfer."""
    from droplet.stage1.descriptors import DESCRIPTORS
    from droplet.stage1.extract import finalize
    n = 300
    area_all = np.concatenate([np.linspace(4000, 4600, 150), np.linspace(2300, 2900, 150)])  # -50 %
    vol_all = area_all ** 1.5 / 50
    valid = np.ones(n, int)
    valid[130:171] = 0                                   # review stretch around the drop
    df = pd.DataFrame({k: np.zeros(n) for k in DESCRIPTORS + ["spatter_blobs", "frame", "t_s"]})
    df["valid"], df["glare"] = valid, 0.01
    df["area_mm2"] = np.where(valid > 0, area_all, np.nan)   # the table: NaN on review frames
    df["volume_mm3"] = np.where(valid > 0, vol_all, np.nan)
    ec = {"refractory_frames": 20, "persist_frames": 5}
    lost = finalize(df.copy(), 1500.0, ec)               # table columns only: 41 missing frames
    assert lost["transfer"].sum() == 0
    out = finalize(df.copy(), 1500.0, ec, event_area=area_all, event_volume=vol_all)
    ev = out.attrs["events"]
    assert np.where(out["transfer"])[0].tolist() == [150] and ev["transfers"] == 1
    assert ev["transfers_in_review"] == 1 and ev["transfers_in_review_frames"] == [150]
    assert ev["area_after_over_before"][0] == pytest.approx(0.5, abs=0.02)
    assert out["q_transfer_mm3"].iloc[150] == pytest.approx(vol_all[149] - vol_all[150])
    assert out["area_mm2"].iloc[130:171].isna().all() and (out["valid"].iloc[130:171] == 0).all()
    assert (out["cycle"].iloc[:150] == -1).all() and (out["cycle"].iloc[150:] == 0).all()
    # a review stretch without a drop adds nothing
    flat = np.linspace(4000, 4600, n)
    none = finalize(df.copy(), 1500.0, ec, event_area=flat, event_volume=flat ** 1.5 / 50)
    assert none["transfer"].sum() == 0 and none.attrs["events"]["transfers_in_review"] == 0
