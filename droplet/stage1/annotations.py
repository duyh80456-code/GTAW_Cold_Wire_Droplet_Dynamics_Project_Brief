"""Manual polygon annotations -> label masks.

Layout expected (what scripts/export_frames.py produces and LabelMe edits in place):

    data/annotations/<video_stem>/_median.png        temporal-median ROI (model input channel)
    data/annotations/<video_stem>/f01234.png         ROI crop of frame 1234
    data/annotations/<video_stem>/f01234.json        LabelMe polygons, labels 'droplet' / 'wire'

COCO-style polygon JSON is also accepted via `coco_to_labelme`.
Label values: 0 background, 1 droplet, 2 wire.

Run-length masks exported by Droplet Mask Studio (scripts/import_rle_labels.py) are converted
with `rle_decode` -> `to_pipeline_roi` -> `mask_to_labelme`. Such an import is stored as
"<video_stem>__train" / "<video_stem>__val" (`split_stem`, `base_stem`): two purged, contiguous
parts of ONE video, so a validation IoU on them is within-video only.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

CLASSES = {"background": 0, "droplet": 1, "wire": 2}


def labelme_to_label(json_path, shape: Tuple[int, int]) -> np.ndarray:
    with open(json_path) as f:
        ann = json.load(f)
    lab = np.zeros(shape, np.uint8)
    # draw wire first so that the droplet wins where polygons overlap at the junction
    shapes = sorted(ann.get("shapes", []), key=lambda s: s.get("label") != "wire")
    for s in shapes:
        cls = CLASSES.get(s.get("label", "").lower())
        if not cls:
            continue
        pts = np.round(np.asarray(s["points"], np.float32)).astype(np.int32)
        if s.get("shape_type", "polygon") == "polygon" and len(pts) >= 3:
            cv2.fillPoly(lab, [pts], int(cls))
    return lab


def coco_to_labelme(coco_json, out_dir) -> int:
    """Write one LabelMe JSON per COCO image (segmentation polygons only)."""
    coco = json.load(open(coco_json))
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    by_img: Dict[int, List] = {}
    for a in coco["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    out_dir = Path(out_dir)
    for img in coco["images"]:
        shapes = []
        for a in by_img.get(img["id"], []):
            for poly in a.get("segmentation", []):
                pts = np.asarray(poly, float).reshape(-1, 2).tolist()
                shapes.append({"label": cats[a["category_id"]], "points": pts,
                               "shape_type": "polygon"})
        stem = Path(img["file_name"]).stem
        json.dump({"shapes": shapes, "imagePath": img["file_name"],
                   "imageHeight": img["height"], "imageWidth": img["width"]},
                  open(out_dir / f"{stem}.json", "w"))
    return len(coco["images"])


def list_annotated(ann_root, video_stem: str) -> List[Tuple[Path, Path]]:
    d = Path(ann_root) / video_stem
    return [(p.with_suffix(".png"), p) for p in sorted(d.glob("f*.json"))
            if p.with_suffix(".png").exists()]


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


# ------------------------------------------------------------ Droplet Mask Studio (RLE) labels
SPLIT_SEP = "__"


def split_stem(video_stem: str, part: str) -> str:
    """Annotation folder of one part ('train' / 'val') of a single labelled video."""
    return f"{video_stem}{SPLIT_SEP}{part}"


def base_stem(stem: str) -> str:
    """Video a (possibly split) annotation folder belongs to: 'X__val' -> 'X'."""
    return stem.rsplit(SPLIT_SEP, 1)[0] if SPLIT_SEP in stem else stem


def rle_decode(rle: Union[str, Sequence[int]], w: int, h: int) -> np.ndarray:
    """Row-major run lengths, starting with background -> bool mask (h, w).

    Runs alternate background, foreground, background, ...; a mask whose first pixel is
    foreground therefore starts with a run of 0. `rle` is a comma-separated string or a
    sequence of ints. Raises ValueError unless the runs are non-negative and sum to w * h.
    """
    if isinstance(rle, str):
        rle = [int(r) for r in rle.split(",") if r.strip() != ""]
    runs = np.asarray(rle, dtype=np.int64).ravel()
    if (runs < 0).any():
        raise ValueError("negative run length")
    if int(runs.sum()) != w * h:
        raise ValueError(f"run lengths sum to {int(runs.sum())}, expected w*h = {w}*{h} = {w * h}")
    values = (np.arange(len(runs)) % 2).astype(bool)
    return np.repeat(values, runs).reshape(h, w)


def rle_encode(mask: np.ndarray) -> List[int]:
    """Inverse of `rle_decode` (same convention)."""
    flat = np.asarray(mask, bool).ravel()
    if flat.size == 0:
        return []
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    runs = np.diff(np.concatenate([[0], change, [flat.size]])).tolist()
    return ([0] + runs) if flat[0] else runs


def to_pipeline_roi(mask: np.ndarray, src_roi: Sequence[int], dst_origin: Sequence[int],
                    dst_size: int) -> Tuple[np.ndarray, int]:
    """Paste a mask drawn in the labelling ROI into the pipeline ROI.

    src_roi = [x0, y0, w, h] and dst_origin = [x0, y0] are full-frame pixel coordinates; the
    pipeline ROI is dst_size x dst_size. Returns (mask in the pipeline ROI, number of
    foreground pixels that fell outside it and were cut off).
    """
    mask = np.asarray(mask, bool)
    sx, sy, sw, sh = (int(v) for v in src_roi)
    if mask.shape != (sh, sw):
        raise ValueError(f"mask shape {mask.shape} does not match the label ROI {(sh, sw)}")
    dx, dy = sx - int(dst_origin[0]), sy - int(dst_origin[1])   # label ROI origin in the dst ROI
    out = np.zeros((dst_size, dst_size), bool)
    x0, y0 = max(dx, 0), max(dy, 0)
    x1, y1 = min(dx + sw, dst_size), min(dy + sh, dst_size)
    if x1 > x0 and y1 > y0:
        out[y0:y1, x0:x1] = mask[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
    return out, int(mask.sum() - out.sum())


def mask_to_labelme(mask: np.ndarray, image_name: Optional[str] = None, label: str = "droplet") -> Dict:
    """Bool mask -> LabelMe dict with one polygon per connected component.

    The polygon is the full boundary-pixel chain, which `labelme_to_label` (cv2.fillPoly) turns
    back into the same pixels. Holes are not represented (they come back filled), and
    components of fewer than 3 boundary pixels are dropped because a polygon needs 3 points.
    """
    m = np.asarray(mask).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    shapes = [{"label": label, "points": c[:, 0, :].astype(float).tolist(),
               "shape_type": "polygon"} for c in cnts if len(c) >= 3]
    return {"version": "5.0.0", "flags": {}, "shapes": shapes, "imagePath": image_name,
            "imageData": None, "imageHeight": int(m.shape[0]), "imageWidth": int(m.shape[1])}


def is_manual(label: Dict) -> bool:
    """Hand-drawn mask: `auto` false or absent (the studio omits the key on manual labels)."""
    return not label.get("auto", False)


def is_review(label: Dict) -> bool:
    return bool(label.get("review", False))


def split_train_val(labels: Sequence[Dict], n_frames: int, val_frac: float = 0.25,
                    purge: int = 60, use: str = "trusted", every: int = 1
                    ) -> Tuple[List[int], List[int]]:
    """U-Net frames of ONE labelled video -> (train frames, val frames), two contiguous blocks.

    cut = round(n_frames * (1 - val_frac))
    train: frames <  cut - purge   that are selected by `use`
    val:   frames >= cut           hand-drawn masks only, so the score is measured against the
                                   operator and not against another automatic method
    The `purge` frames before the cut are in neither block, so near-identical neighbouring
    frames cannot end up on both sides.
    use = 'manual'  : hand-drawn masks only
          'trusted' : + automatic masks that are not flagged for review
          'all'     : every mask
    Hand-drawn masks are always selected; `every` keeps every n-th automatic frame.
    """
    if use not in ("manual", "trusted", "all"):
        raise ValueError(use)
    cut = int(round(n_frames * (1.0 - val_frac)))

    def selected(l):
        if is_manual(l):
            return True
        if use == "manual" or (use == "trusted" and is_review(l)):
            return False
        return int(l["frame"]) % every == 0

    train = sorted(int(l["frame"]) for l in labels if l["frame"] < cut - purge and selected(l))
    val = sorted(int(l["frame"]) for l in labels if l["frame"] >= cut and is_manual(l))
    return train, val
