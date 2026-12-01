"""Check a trained U-Net by eye: run it over a whole video and write an overlay video.

    python scripts/export_detection_video.py VIDEO --ckpt checkpoints/unet.pt \
        [--labels data/labels/droplet_labels_auto_v8_all.json] [--device cuda]

Writes outputs/detection/<stem>_detect.mp4, <stem>_detect.json and <stem>_detect.csv (one row per
frame: IoU and mask area). Without --labels there is no IoU: the video is then the check.

Every frame shows the wire-tip ROI twice (enlarged): the raw image on the left, and on the right
the same image with
    red    the U-Net droplet mask (filled, with its outline)
    green  the outline of the label mask of that frame, when --labels is given
and a text line with the frame number, the real time, the IoU against the label and the role of
the frame for this checkpoint:
    VAL     in data/annotations/<stem>__val   -> not seen in training (hand-drawn masks only)
    TRAIN   in data/annotations/<stem>__train -> seen in training
    other   labelled but in neither folder (purge gap, frames left out by --use / --every)
The JSON holds the mean / median IoU per role. Only VAL says anything about unseen frames, and
those are still frames of the same video.
"""
import argparse
import json

import _common  # noqa: F401
import cv2
import numpy as np

from droplet.config import capture_fps, geometry_for, load_config, stem
from droplet.io import iter_frames
from droplet.stage1.annotations import (iou, is_manual, is_review, rle_decode, split_stem,
                                        to_pipeline_roi)
from droplet.stage1.extract import median_roi
from droplet.stage1.unet import UNetSegmenter

RED, GREEN, WHITE = (0, 0, 255), (0, 255, 0), (255, 255, 255)


def load_label_masks(path, geom):
    """{frame: (mask in the pipeline ROI, label dict)} from a Droplet Mask Studio export."""
    J = json.load(open(path))
    out = {}
    for l in J["labels"]:
        w, h = int(l["w"]), int(l["h"])
        m = rle_decode(l["rle"], w, h) if not l.get("none") else np.zeros((h, w), bool)
        out[int(l["frame"])] = (to_pipeline_roi(m, [*J["roi"][:2], w, h], geom.roi_origin,
                                                geom.roi_size)[0], l)
    return out


def annotated_frames(ann_root, video_stem, part):
    d = ann_root / split_stem(video_stem, part)
    return {int(p.stem[1:]) for p in d.glob("f*.json")} if d.exists() else set()


def outline(img, mask, colour, thickness=1):
    cnt, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, cnt, -1, colour, thickness)


def render(roi, pred, label, scale, text):
    """Two enlarged panels side by side with a text bar on top."""
    big = lambda a, interp: cv2.resize(a, None, fx=scale, fy=scale, interpolation=interp)
    left = cv2.cvtColor(big(roi, cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
    right = left.copy()
    p = big(pred.astype(np.uint8), cv2.INTER_NEAREST) > 0
    right[p] = (0.65 * right[p] + 0.35 * np.array(RED)).astype(np.uint8)
    outline(right, p, RED)
    if label is not None:
        outline(right, big(label.astype(np.uint8), cv2.INTER_NEAREST) > 0, GREEN)
    frame = np.hstack([left, right])
    bar = np.zeros((34, frame.shape[1], 3), np.uint8)
    cv2.putText(bar, text, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)
    return np.vstack([bar, frame])


def summarise(rows):
    out = {}
    for role in sorted({r["role"] for r in rows}):
        v = np.array([r["iou"] for r in rows if r["role"] == role and r["iou"] is not None])
        if len(v):
            out[role] = {"frames": int(len(v)), "iou_mean": float(v.mean()),
                         "iou_median": float(np.median(v)), "iou_p10": float(np.percentile(v, 10)),
                         "frac_iou_below_0.5": float((v < 0.5).mean())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--ckpt", default="checkpoints/unet.pt")
    ap.add_argument("--labels", help="Droplet Mask Studio JSON to compare with (optional)")
    ap.add_argument("--config")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", help="output .mp4 (default outputs/detection/<stem>_detect.mp4)")
    ap.add_argument("--scale", type=int, default=3, help="enlargement of the ROI")
    ap.add_argument("--fps", type=float, default=30.0, help="playback rate of the written video")
    ap.add_argument("--max-frames", type=int, help="stop after this many frames (quick check)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    s = stem(args.video)
    geom = geometry_for(cfg, s)
    seg = UNetSegmenter(_common.ROOT / args.ckpt, geom, median_roi(args.video, geom), args.device)
    labels = load_label_masks(args.labels, geom) if args.labels else {}
    ann = _common.ROOT / "data" / "annotations"
    in_val, in_train = annotated_frames(ann, s, "val"), annotated_frames(ann, s, "train")
    out = (_common.ROOT / args.out) if args.out else (
        _common.ROOT / cfg["paths"]["outputs"] / "detection" / f"{s}_detect.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)

    fps_real, writer, rows = capture_fps(cfg), None, []
    for i, _, roi in iter_frames(args.video, geom.roi_box):
        if args.max_frames is not None and i >= args.max_frames:
            break
        pred, _ = seg(roi)
        lab, meta = labels.get(i, (None, None))
        role = "VAL" if i in in_val else "TRAIN" if i in in_train else "other" if lab is not None else "unlabelled"
        # empty label and empty prediction agree -> IoU 1
        score = None if lab is None else (1.0 if not lab.any() and not pred.any() else iou(pred, lab))
        kind = "" if meta is None else ("manual" if is_manual(meta) else "review" if is_review(meta) else "auto")
        text = (f"frame {i:4d}  t = {1000 * i / fps_real:7.2f} ms  {role:5s} {kind:6s}  "
                + (f"IoU {score:.2f}" if score is not None else "no label")
                + "   red = U-Net, green = label")
        img = render(roi, pred, lab, args.scale, text)
        if writer is None:
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
                                     (img.shape[1], img.shape[0]))
            if not writer.isOpened():
                raise SystemExit(f"cannot open a video writer for {out}")
        writer.write(img)
        rows.append({"frame": i, "role": role, "label_kind": kind, "iou": score,
                     "pred_area_px": int(pred.sum())})
    if writer is None:
        raise SystemExit(f"no frames read from {args.video}")
    writer.release()

    area = np.array([r["pred_area_px"] for r in rows], float)
    with open(out.with_suffix(".csv"), "w") as f:
        f.write("frame,t_s,role,label_kind,iou,pred_area_px\n")
        for r in rows:
            f.write(f"{r['frame']},{r['frame'] / fps_real:.6f},{r['role']},{r['label_kind']},"
                    f"{'' if r['iou'] is None else round(r['iou'], 4)},{r['pred_area_px']}\n")
    report = {"video": s, "checkpoint": str(args.ckpt), "frames": len(rows),
              "labels_file": args.labels, "iou_by_role": summarise(rows),
              "iou_manual_masks_only": summarise(
                  [{**r, "role": r["role"] + "/manual"} for r in rows if r["label_kind"] == "manual"]),
              "frames_without_detection": int(sum(r["pred_area_px"] == 0 for r in rows)),
              "pred_area_px": {k: float(f(area)) for k, f in (("min", np.min), ("median", np.median),
                                                              ("max", np.max))},
              # frame-to-frame jumps of the mask area: a rough sign of unstable detection
              "area_jump_over_30pct_frames": int((np.abs(np.diff(area)) > 0.3 * np.maximum(area[:-1], 1)).sum()),
              "worst_frames": [{"frame": r["frame"], "role": r["role"], "iou": round(r["iou"], 3)}
                               for r in sorted((r for r in rows if r["iou"] is not None),
                                               key=lambda r: r["iou"])[:20]],
              "note": "VAL = frames of the same video that were not trained on: within-video IoU only"}
    json.dump(report, open(out.with_suffix(".json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "worst_frames"}, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
