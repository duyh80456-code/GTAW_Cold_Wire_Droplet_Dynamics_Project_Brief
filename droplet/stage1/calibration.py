"""Pixel -> millimetre calibration from the known wire diameter (Phase 0).

The wire diameter in pixels is measured on the temporal-median ROI at five positions along the
wire, behind the molten tip: for each position the intensity profile across the wire axis is
sampled and the two strongest opposite-sign gradient extrema give the wire edges.
"""
from __future__ import annotations

from typing import Dict, Sequence

import cv2
import numpy as np

from ..config import Geometry


def measure_wire_diameter_px(median_roi: np.ndarray, geom: Geometry,
                             along_positions: Sequence[float] = (60, 70, 80, 90, 100),
                             half_span: float = 40.0) -> Dict:
    img = cv2.GaussianBlur(median_roi.astype(np.float32), (5, 5), 0)
    widths = []
    s = np.arange(-half_span, half_span + 0.5, 0.5)
    for a in along_positions:
        c = geom.tip + a * geom.wire_dir
        pts = c[None, :] + s[:, None] * geom.wire_normal[None, :]
        mx, my = pts[:, 0].astype(np.float32), pts[:, 1].astype(np.float32)
        prof = cv2.remap(img, mx[None, :], my[None, :], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)[0]
        g = np.gradient(prof)
        i_max, i_min = int(np.argmax(g)), int(np.argmin(g))
        if abs(g[i_max]) < 1.0 or abs(g[i_min]) < 1.0:
            continue
        widths.append(abs(s[i_max] - s[i_min]))
    widths = np.asarray(widths)
    return {
        "wire_diameter_px": float(np.median(widths)) if len(widths) else float("nan"),
        "per_position_px": widths.tolist(),
        "relative_spread": float(widths.std() / widths.mean()) if len(widths) > 1 else float("nan"),
    }


def mm_per_px(wire_diameter_mm: float, wire_diameter_px: float) -> float:
    if not (wire_diameter_mm and wire_diameter_px and np.isfinite(wire_diameter_px)):
        return float("nan")
    return float(wire_diameter_mm) / float(wire_diameter_px)
