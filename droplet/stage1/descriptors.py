"""Deterministic mask -> descriptor vector y(t) (Stage I, no learning).

All lengths are computed in pixels in a frame aligned with the wire axis and converted to mm
with `mm_per_px`. If the calibration is unknown (NaN), the px values are kept and the column
names still say mm -- the audit report flags this.

Columns of y(t) (12):
    area_mm2, d_eq_mm, xc_mm, yc_mm, aspect, neck_mm, gap_mm, volume_mm3,
    transfer (filled in by events.detect_transfers), plume, confidence, glare
`glare` (fraction of saturated pixels, >= 240, in a box of +/-40 px around the wire tip) is an
addition to the brief's list: on the reference video transfers coincide with a 1-2 frame arc
flash. A percentile of intensity does not work there because the tip region is already near
saturation (median p99.5 = 246/255); the saturated *area* does jump at the flash.
"""
from __future__ import annotations

from typing import Dict, Optional

import cv2
import numpy as np

from ..config import Geometry

DESCRIPTORS = ["area_mm2", "d_eq_mm", "xc_mm", "yc_mm", "aspect", "neck_mm", "gap_mm",
               "volume_mm3", "transfer", "plume", "confidence", "glare"]
AUX = ["spatter_blobs", "valid"]


def glare(roi: np.ndarray, geom: Geometry, half: int = 40, level: int = 240) -> float:
    """Fraction of saturated pixels in a box around the wire tip (arc-flash indicator)."""
    x, y = np.round(geom.tip).astype(int)
    box = roi[max(y - half, 0):y + half, max(x - half, 0):x + half]
    return float((box >= level).mean()) if box.size else np.nan


def _axis_profile(mask: np.ndarray, geom: Geometry):
    """Rotate the mask so the wire axis is horizontal (wire to the right of the tip).

    Returns along-axis positions (px, relative to the tip; negative = ahead of the tip) and the
    chord length of the mask perpendicular to the axis at each position.
    """
    along, perp = geom.axis_coords(mask.shape)
    a = np.round(along[mask]).astype(int)
    p = perp[mask]
    if a.size == 0:
        return np.array([]), np.array([])
    lo = a.min()
    idx = a - lo
    n = idx.max() + 1
    pmin = np.full(n, np.inf)
    pmax = np.full(n, -np.inf)
    np.minimum.at(pmin, idx, p)
    np.maximum.at(pmax, idx, p)
    width = np.where(np.isfinite(pmin), pmax - pmin + 1.0, 0.0)
    return np.arange(lo, lo + n), width


def compute_descriptors(mask: np.ndarray, roi: np.ndarray, geom: Geometry, mm_per_px: float,
                        prob: Optional[np.ndarray] = None, spatter_blobs: int = 0) -> Dict:
    s = mm_per_px if np.isfinite(mm_per_px) else 1.0
    out = {k: np.nan for k in DESCRIPTORS}
    out.update(spatter_blobs=spatter_blobs, valid=0, transfer=0)
    outside = ~mask
    out["plume"] = float(roi[outside].mean()) if outside.any() else np.nan
    out["glare"] = glare(roi, geom)
    area_px = int(mask.sum())
    if area_px < 10:
        return out
    out["valid"] = 1
    out["area_mm2"] = area_px * s * s
    out["d_eq_mm"] = float(np.sqrt(4 * out["area_mm2"] / np.pi))

    m = cv2.moments(mask.astype(np.uint8), binaryImage=True)
    cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    out["xc_mm"], out["yc_mm"] = cx * s, cy * s
    mu20, mu02, mu11 = m["mu20"] / m["m00"], m["mu02"] / m["m00"], m["mu11"] / m["m00"]
    common = np.sqrt(((mu20 - mu02) / 2) ** 2 + mu11 ** 2)
    l1, l2 = (mu20 + mu02) / 2 + common, (mu20 + mu02) / 2 - common
    out["aspect"] = float(np.sqrt(l1 / l2)) if l2 > 1e-9 else np.nan

    pos, width = _axis_profile(mask, geom)
    # volume of revolution about the wire axis: sum pi r^2 dz
    out["volume_mm3"] = float(np.sum(np.pi * (width / 2.0) ** 2)) * s ** 3
    # neck: narrowest chord in the junction zone between the tip and one wire diameter
    # ahead of / behind it, restricted to where the droplet actually exists
    dw = geom.wire_diameter_px or 20.0
    zone = (pos > -dw) & (pos < dw) & (width > 0)
    out["neck_mm"] = float(width[zone].min()) * s if zone.any() else np.nan

    if geom.pool_line is not None:
        ys, xs = np.nonzero(mask)
        d = geom.pool_signed_distance(np.stack([xs, ys], 1).astype(float))
        out["gap_mm"] = float(max(d.min(), 0.0)) * s
    if prob is not None:
        out["confidence"] = float(prob[mask].mean())
    return out
