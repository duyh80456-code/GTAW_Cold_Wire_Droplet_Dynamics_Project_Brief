from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml

from .thirdparty import ROOT

DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


def to_frames(seconds: float, fps: float) -> int:
    """Real seconds -> whole frames at `fps` (round half up; any positive time is >= 1 frame)."""
    if seconds < 0:
        raise ValueError(f"a duration cannot be negative: {seconds}")
    return max(int(math.floor(seconds * fps + 0.5)), 1) if seconds > 0 else 0


def capture_fps(cfg: Dict[str, Any]) -> float:
    """Frame rate the camera recorded at = the time base of every computation.

    The container plays the same frames back at video.playback_fps; that number is only a
    property of the file and must never be used to turn frames into time."""
    return float(cfg["video"]["capture_fps"])


def resolve_time(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Fill in the frame counts the code works with from the real-time values of the config.

    Every duration is given in real seconds (`*_s`) and converted with video.capture_fps:
        events.refractory_s        -> events.refractory_frames
        events.glare_window_s      -> events.glare_window
        model.history_s            -> model.history
        model.horizons_s           -> model.horizons_frames = [0, 1, ...]  (0 = nowcast and
                                      1 = one frame ahead are always present)
        model.supervised_s         -> model.supervised_steps
        model.window_hop_s         -> model.window_hop
        model.mass_min_horizon_s   -> model.mass_min_horizon_frames
        splits.purge_s             -> splits.purge_frames (null: the largest horizon)
    A `*_s` key that is absent leaves the frame key alone (tests pass frame counts directly).
    """
    fps = capture_fps(cfg)
    f = lambda sec: to_frames(float(sec), fps)
    ev, m, sp = cfg.setdefault("events", {}), cfg.setdefault("model", {}), cfg.setdefault("splits", {})
    for sec_key, frame_key, d in (("refractory_s", "refractory_frames", ev),
                                  ("glare_window_s", "glare_window", ev),
                                  ("history_s", "history", m),
                                  ("supervised_s", "supervised_steps", m),
                                  ("window_hop_s", "window_hop", m),
                                  ("mass_min_horizon_s", "mass_min_horizon_frames", m)):
        if d.get(sec_key) is not None:
            d[frame_key] = f(d[sec_key])
    if m.get("horizons_s") is not None:
        hz = sorted({f(h) for h in m["horizons_s"]} - {0, 1})
        m["horizons_frames"] = [0, 1] + hz
    if sp.get("purge_s") is not None:
        sp["purge_frames"] = f(sp["purge_s"])
    elif m.get("horizons_frames"):
        sp["purge_frames"] = int(max(m["horizons_frames"]))
    return cfg


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    with open(path or DEFAULT_CONFIG) as f:
        return resolve_time(yaml.safe_load(f))


@dataclass
class Geometry:
    """Per-video geometry. Points are in ROI pixel coordinates (x right, y down)."""

    roi_origin: tuple
    roi_size: int
    tip: np.ndarray            # (2,)
    wire_dir: np.ndarray       # (2,) unit vector from the tip back along the wire
    pool_line: Optional[np.ndarray] = None   # (2, 2) two points
    wire_diameter_px: Optional[float] = None

    @property
    def roi_box(self):
        x0, y0 = self.roi_origin
        return int(x0), int(y0), int(x0) + self.roi_size, int(y0) + self.roi_size

    @property
    def wire_normal(self) -> np.ndarray:
        return np.array([-self.wire_dir[1], self.wire_dir[0]])

    def axis_coords(self, shape=None):
        """(along, perp) coordinates of every ROI pixel relative to the tip / wire axis.

        along > 0 is behind the tip (inside the wire), along < 0 is ahead of the tip.
        """
        h, w = shape or (self.roi_size, self.roi_size)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        rx, ry = xx - self.tip[0], yy - self.tip[1]
        along = rx * self.wire_dir[0] + ry * self.wire_dir[1]
        perp = rx * self.wire_normal[0] + ry * self.wire_normal[1]
        return along, perp

    def pool_signed_distance(self, pts: np.ndarray) -> Optional[np.ndarray]:
        """Signed distance (px) of points to the pool line; positive = above the pool (smaller y)."""
        if self.pool_line is None:
            return None
        (x1, y1), (x2, y2) = self.pool_line
        n = np.array([y1 - y2, x2 - x1], dtype=np.float64)  # normal
        n /= np.linalg.norm(n)
        if n[1] > 0:  # make the normal point upwards in the image
            n = -n
        return (pts - np.array([x1, y1])) @ n


def geometry_for(cfg: Dict[str, Any], video_stem: str) -> Geometry:
    g = copy.deepcopy(cfg.get("geometry_default", {}))
    g.update((cfg.get("geometry") or {}).get(video_stem, {}) or {})
    if g.get("tip_frame") is not None:      # wire tip given in full-frame pixels
        if g.get("roi_origin") is None:
            raise ValueError(f"Geometry for '{video_stem}': tip_frame needs roi_origin")
        g["tip"] = [g["tip_frame"][0] - g["roi_origin"][0], g["tip_frame"][1] - g["roi_origin"][1]]
        if not all(0 <= v < int(g.get("roi_size", 256)) for v in g["tip"]):
            raise ValueError(f"Geometry for '{video_stem}': tip_frame {g['tip_frame']} lies outside the ROI")
    missing = [k for k in ("roi_origin", "tip", "wire_dir") if g.get(k) is None]
    if missing:
        raise ValueError(
            f"Geometry for '{video_stem}' is missing {missing}. Add it under `geometry:` in the "
            f"config (use scripts/00_audit.py --preview to locate the wire tip)."
        )
    d = np.asarray(g["wire_dir"], dtype=np.float64)
    return Geometry(
        roi_origin=tuple(g["roi_origin"]),
        roi_size=int(g.get("roi_size", 256)),
        tip=np.asarray(g["tip"], dtype=np.float64),
        wire_dir=d / np.linalg.norm(d),
        pool_line=None if g.get("pool_line") is None else np.asarray(g["pool_line"], float),
        wire_diameter_px=g.get("wire_diameter_px"),
    )


def stem(path) -> str:
    return Path(path).stem
