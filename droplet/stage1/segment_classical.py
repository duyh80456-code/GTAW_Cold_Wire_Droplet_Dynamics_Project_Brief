"""Classical baseline segmentation (Stage I, RQ1 reference).

The pendant droplet appears darker than the arc plume behind it, with specular highlights.
Baseline: local adaptive dark threshold inside a search zone around the wire tip, the wire band
far behind the tip excluded, the component closest to the tip kept and its holes (highlights)
filled. On the reference video this also captures parts of the wire shadow and the dark pool,
which is exactly the failure mode the learned models (U-Net / SAM 2) must beat.
"""
from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np

from ..config import Geometry


def _fill_holes(m: np.ndarray) -> np.ndarray:
    h, w = m.shape
    ff = m.copy()
    cv2.floodFill(ff, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 1)
    return m | (1 - ff)


class ClassicalSegmenter:
    def __init__(self, geom: Geometry, blur: int = 5, block: int = 61, C: float = 6,
                 search_radius: float = 100, max_along: float = 110,
                 wire_exclude_after: float = 60, wire_halfwidth: float = None):
        self.geom = geom
        self.blur, self.block, self.C = blur, block | 1, C
        along, perp = geom.axis_coords()
        dist = np.hypot(along, perp)
        zone = (dist < search_radius) & (along < max_along)
        hw = wire_halfwidth or (geom.wire_diameter_px or 20) / 2
        zone &= ~((along > wire_exclude_after) & (np.abs(perp) < hw))
        self.zone = zone
        self.dist_to_tip = dist

    def __call__(self, roi: np.ndarray) -> Tuple[np.ndarray, Dict]:
        b = cv2.GaussianBlur(roi, (self.blur, self.blur), 0)
        dark = cv2.adaptiveThreshold(b, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV,
                                     self.block, self.C)
        m = (dark.astype(bool) & self.zone).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
        # spatter is not measurable here: dark threshold fragments are noise, not ejected
        # droplets, so the baseline reports NaN instead of a misleading count
        extra = {"spatter_blobs": np.nan, "confidence": np.nan}
        if n < 2:
            return np.zeros_like(m, bool), extra
        # keep the component that comes closest to the wire tip
        best, best_d = 0, np.inf
        for k in range(1, n):
            d = self.dist_to_tip[lab == k].min()
            if d < best_d:
                best, best_d = k, d
        main = (lab == best).astype(np.uint8)
        return _fill_holes(main).astype(bool), extra
