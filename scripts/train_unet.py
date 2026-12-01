"""Train the compact U-Net on manual masks; split by video, never by frame.

    python scripts/train_unet.py --train "No 26 ..." "No 27 ..." --val "No 30 ..."

With labels from a single video (scripts/import_rle_labels.py) the two purged parts of that
video can be used; the validation IoU is then within-video only:

    python scripts/train_unet.py --train "No 26 ...__train" --val "No 26 ...__val"
"""
import argparse
import json

import _common  # noqa: F401

from droplet.config import load_config
from droplet.stage1.annotations import base_stem
from droplet.stage1.unet import train_unet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True, help="annotation folders (video stems)")
    ap.add_argument("--val", nargs="+", required=True,
                    help="annotation folders of unseen videos, or '<stem>__val' of a training video")
    ap.add_argument("--config")
    ap.add_argument("--out", default="checkpoints/unet.pt")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    same = set(args.train) & set(args.val)
    if same:
        raise SystemExit(f"the same annotation folder is in --train and --val: {sorted(same)}")
    shared = sorted({base_stem(s) for s in args.train} & {base_stem(s) for s in args.val})
    if shared:
        print(f"WARNING: --val uses frames of training video(s) {shared}. The reported IoU is "
              "WITHIN-VIDEO only (same wire, lighting and process condition); it does not show "
              "that the segmenter transfers to an unseen video.")
    c = load_config(args.config)["segmentation"]["unet"]
    out = _common.ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    best = train_unet(_common.ROOT / "data" / "annotations", args.train, args.val, out,
                      epochs=c["epochs"], batch_size=c["batch_size"], lr=c["lr"],
                      base=c["base_channels"], device=args.device)
    best["val_scope"] = "within-video" if shared else "unseen-video"
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
