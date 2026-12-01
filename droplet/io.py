"""Video access, metadata audit and the per-video condition table."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterator, Optional, Tuple

import cv2
import numpy as np
import pandas as pd


def iter_frames(path, roi_box: Optional[Tuple[int, int, int, int]] = None,
                step: int = 1) -> Iterator[Tuple[int, float, np.ndarray]]:
    """Yield (frame_index, timestamp_ms, grey uint8 frame or ROI crop)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video {path}")
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                t = cap.get(cv2.CAP_PROP_POS_MSEC)
                g = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if roi_box is not None:
                    x0, y0, x1, y1 = roi_box
                    g = g[y0:y1, x0:x1]
                yield i, t, np.ascontiguousarray(g)
            i += 1
    finally:
        cap.release()


def load_roi_stack(path, roi_box, step: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Return (frames (N, H, W) uint8, timestamps_ms (N,))."""
    frames, ts = [], []
    for _, t, g in iter_frames(path, roi_box, step):
        frames.append(g)
        ts.append(t)
    return np.stack(frames), np.asarray(ts)


def probe(path) -> Dict:
    """Phase-0 metadata check: container values vs. what is actually decoded.

    Everything here describes the FILE (playback): `container_fps`, `fps_from_timestamps` and
    `playback_duration_s` say how fast the file plays, not how fast the camera recorded. Real
    time comes from video.capture_fps in the config only."""
    cap = cv2.VideoCapture(str(path))
    meta = {
        "file": Path(path).name,
        "size_bytes": Path(path).stat().st_size,
        "container_fps": cap.get(cv2.CAP_PROP_FPS),
        "container_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fourcc": int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode(errors="replace"),
    }
    ts, n, colour_diff = [], 0, 0.0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        ts.append(cap.get(cv2.CAP_PROP_POS_MSEC))
        if n % 100 == 0 and f.ndim == 3:
            colour_diff = max(colour_diff, float(np.abs(f[..., 0].astype(int) - f[..., 2]).mean()))
        n += 1
    cap.release()
    ts = np.asarray(ts)
    dt = np.diff(ts)
    good = dt[dt > 0]
    meta.update({
        "decoded_frames": n,
        "playback_duration_s": n / meta["container_fps"] if meta["container_fps"] else None,
        "dt_ms_median": float(np.median(good)) if len(good) else None,
        "fps_from_timestamps": float(1000.0 / np.median(good)) if len(good) else None,
        "timestamp_anomalies": [int(i + 1) for i in np.where((dt <= 0) | (dt > 1.5 * np.median(good)))[0]],
        "mean_bgr_channel_difference": colour_diff,  # ~0 -> monochrome stored as RGB
    })
    return meta


# --------------------------------------------------------------------------------------------
# Condition table (one row per video). The file name encodes the condition index and two
# parameter values whose meaning must be confirmed from the experiment log.
# --------------------------------------------------------------------------------------------
_NAME_RE = re.compile(r"No\.?\s*(\d+)\s+([\d.]+)\s*mms\s+([\d.]+)\s*mms", re.IGNORECASE)


_HEIGHT_RE = re.compile(r"No\.?\s*(\d+)\s+([\d.]+)\s*mm\s+from\s+melt\s+pool", re.IGNORECASE)


def parse_video_name(name: str) -> Dict:
    """Fields encoded in the file name: 'No 26 1500 mms 35mms' or 'No 31 4 mm from melt pool'."""
    m = _NAME_RE.search(Path(name).stem)
    if not m:
        h = _HEIGHT_RE.search(Path(name).stem)
        out = {"condition_id": None, "param_a_raw": None, "param_b_raw": None}
        if h:
            out.update(condition_id=int(h.group(1)), wire_to_pool_mm_raw=float(h.group(2)))
        return out
    return {"condition_id": int(m.group(1)), "param_a_raw": float(m.group(2)),
            "param_b_raw": float(m.group(3))}


CONTROL_COLUMNS = ["current_A", "wire_height_mm", "wire_feed_mm_s", "travel_speed_mm_s"]


def load_conditions(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["stem"] = df["video"].map(lambda v: Path(v).stem)
    return df.set_index("stem")


def condition_row(conditions: pd.DataFrame, video_stem: str) -> pd.Series:
    if video_stem not in conditions.index:
        raise KeyError(f"'{video_stem}' is not in the conditions table")
    return conditions.loc[video_stem]


# --------------------------------------------------------------------------------------------
# Where descriptor tables live. The classical threshold segmentation is the RQ1 *reference*: on
# the reference video its masks swallow the pool, the wire shadow and reflections, so its
# descriptor tables are not results. They are written to a
# separate tree so that Stage II / III can never pick them up by accident.
# --------------------------------------------------------------------------------------------
BASELINE_METHODS = ("classical",)
BASELINE_DIR = "baseline_classical"
BASELINE_NOTICE = (
    "NOT RESULTS. Everything in this folder comes from the classical threshold segmentation, "
    "the RQ1 reference that the learned segmenters must beat. Its masks include the weld pool, "
    "the wire shadow and reflections, so the descriptors and transfer flags here "
    "are not valid measurements. Do not use them for conclusions or Stage III training; "
    "scripts/03_train.py refuses them.\n")


def stage_root(outputs_root, method: str) -> Path:
    """Root for the descriptors/ folder of a segmentation method."""
    root = Path(outputs_root)
    return root / BASELINE_DIR if method in BASELINE_METHODS else root


def event_config(cfg: Dict, method: str) -> Dict:
    """cfg["events"] for a segmentation method: the classical baseline gets the
    events.baseline overrides (the detection its tables were produced with)."""
    ec = dict(cfg.get("events") or {})
    base = ec.pop("baseline", None) or {}
    if method in BASELINE_METHODS:
        ec.update(base)
    return ec


def read_descriptor_meta(csv_path) -> Dict:
    """Sidecar <stem>.json written by scripts/01_extract.py ({} if absent)."""
    p = Path(csv_path).with_suffix(".json")
    if not p.exists():
        return {}
    with open(p) as f:
        return json.load(f)


LABEL_METHOD = "label_masks"   # table computed straight from imported masks (import_rle_labels.py)


def is_label_table(csv_path) -> bool:
    """True if the descriptor table at `csv_path` was computed from imported label masks.

    Such a table is the reference for its video; a segmenter run (01_extract.py) must not
    replace it unless explicitly asked to (--overwrite).
    """
    return Path(csv_path).exists() and read_descriptor_meta(csv_path).get("method") == LABEL_METHOD
