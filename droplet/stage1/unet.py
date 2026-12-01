"""Compact U-Net for droplet/wire segmentation on the 256x256 wire-tip ROI.

Built from the blocks of milesial/Pytorch-UNet (third_party/Pytorch-UNet/unet/unet_parts.py);
the only change is a width parameter (`base`) so the network is ~2 M instead of ~31 M parameters,
which suits <500 masks and keeps the per-frame cost small.

Input channels: [frame ROI, temporal-median ROI of the same video] -- the median channel tells
the network what is static (wire shadow, pool rim) versus the moving droplet.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import Geometry
from ..thirdparty import add as _add_third_party
from .annotations import iou, labelme_to_label, list_annotated

_add_third_party("Pytorch-UNet")
from unet.unet_parts import DoubleConv, Down, OutConv, Up  # noqa: E402  (third-party)


class CompactUNet(nn.Module):
    def __init__(self, n_channels: int = 2, n_classes: int = 3, base: int = 16,
                 bilinear: bool = True):
        super().__init__()
        c, f = base, (2 if bilinear else 1)
        self.n_channels, self.n_classes = n_channels, n_classes
        self.inc = DoubleConv(n_channels, c)
        self.down1, self.down2 = Down(c, 2 * c), Down(2 * c, 4 * c)
        self.down3, self.down4 = Down(4 * c, 8 * c), Down(8 * c, 16 * c // f)
        self.up1, self.up2 = Up(16 * c, 8 * c // f, bilinear), Up(8 * c, 4 * c // f, bilinear)
        self.up3, self.up4 = Up(4 * c, 2 * c // f, bilinear), Up(2 * c, c, bilinear)
        self.outc = OutConv(c, n_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


def to_input(roi: np.ndarray, median: np.ndarray) -> torch.Tensor:
    x = np.stack([roi, median]).astype(np.float32) / 255.0
    return torch.from_numpy((x - 0.5) / 0.25)


# ------------------------------------------------------------------------------------ data
class MaskDataset(torch.utils.data.Dataset):
    def __init__(self, ann_root, video_stems: Sequence[str], augment: bool = False):
        self.items: List[Tuple[Path, Path, np.ndarray]] = []
        for s in video_stems:
            med_path = Path(ann_root) / s / "_median.png"
            med = cv2.imread(str(med_path), cv2.IMREAD_GRAYSCALE)
            if med is None:
                raise FileNotFoundError(med_path)
            for img, js in list_annotated(ann_root, s):
                self.items.append((img, js, med))
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img_p, js_p, med = self.items[i]
        img = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
        lab = labelme_to_label(js_p, img.shape)
        med = med.copy()
        if self.augment:
            img, med, lab = _augment(img, med, lab)
        return to_input(img, med), torch.from_numpy(lab.astype(np.int64))


def _augment(img, med, lab):
    # photometric (frame only): gain/offset/gamma and sensor noise -> plume brightness varies
    # with current; geometric (all): small shift/rotation -> wire-tip position varies per video
    g = img.astype(np.float32) / 255.0
    g = np.clip(g ** random.uniform(0.7, 1.4) * random.uniform(0.8, 1.25)
                + random.uniform(-0.08, 0.08), 0, 1)
    g = g + np.random.normal(0, random.uniform(0, 0.03), g.shape)
    img = np.clip(g * 255, 0, 255).astype(np.uint8)
    h, w = img.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-8, 8), 1.0)
    M[:, 2] += np.random.uniform(-12, 12, 2)
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    med = cv2.warpAffine(med, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    lab = cv2.warpAffine(lab, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    return img, med, lab


# -------------------------------------------------------------------------------- training
def dice_loss(logits, target, cls: int = 1, eps: float = 1.0):
    p = logits.softmax(1)[:, cls]
    t = (target == cls).float()
    inter = (p * t).sum((1, 2))
    return (1 - (2 * inter + eps) / (p.sum((1, 2)) + t.sum((1, 2)) + eps)).mean()


def train_unet(ann_root, train_stems, val_stems, out_path, epochs: int = 60,
               batch_size: int = 8, lr: float = 1e-3, base: int = 16, seed: int = 0,
               device: str = "cpu", log=print) -> Dict:
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    tr = MaskDataset(ann_root, train_stems, augment=True)
    va = MaskDataset(ann_root, val_stems, augment=False)
    if len(tr) == 0:
        raise RuntimeError("No annotated frames found for training videos")
    dl = torch.utils.data.DataLoader(tr, batch_size=batch_size, shuffle=True, drop_last=False)
    model = CompactUNet(base=base).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best = {"val_iou_droplet": -1.0}
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits, y) + dice_loss(logits, y, 1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(x)
        sched.step()
        res = evaluate_unet(model, va, device) if len(va) else {"iou_droplet": float("nan")}
        log(f"epoch {ep:3d} loss {tot / len(tr):.4f} val IoU droplet {res['iou_droplet']:.3f}")
        # no usable validation IoU (no val frames / none with a droplet) -> keep the last epoch
        if not np.isfinite(res["iou_droplet"]) or res["iou_droplet"] > best["val_iou_droplet"]:
            best = {"epoch": ep, "val_iou_droplet": res["iou_droplet"], **res}
            torch.save({"state_dict": model.state_dict(), "base": base}, out_path)
    return best


@torch.no_grad()
def evaluate_unet(model, ds: MaskDataset, device="cpu") -> Dict:
    """Mean per-frame IoU of every class that is annotated in `ds`.

    A class with no labelled pixel in the whole set (e.g. 'wire' when only droplet masks were
    imported) has no IoU: its key is left out instead of being reported as NaN. `iou_droplet`
    is always present (NaN if no frame has a droplet) because model selection uses it.
    """
    model.eval()
    ious = {1: [], 2: []}
    for i in range(len(ds)):
        x, y = ds[i]
        pred = model(x[None].to(device)).argmax(1)[0].cpu().numpy()
        y = y.numpy()
        for c in ious:
            if (y == c).any():
                ious[c].append(iou(pred == c, y == c))
    res = {"iou_droplet": float(np.mean(ious[1])) if ious[1] else float("nan")}
    if ious[2]:
        res["iou_wire"] = float(np.mean(ious[2]))
    res.update(n=len(ds), n_droplet=len(ious[1]), n_wire=len(ious[2]))
    return res


# ------------------------------------------------------------------------------- inference
class UNetSegmenter:
    def __init__(self, ckpt, geom: Geometry, median_roi: np.ndarray, device: str = "cpu"):
        state = torch.load(ckpt, map_location=device)
        self.model = CompactUNet(base=state.get("base", 16)).to(device).eval()
        self.model.load_state_dict(state["state_dict"])
        self.geom, self.median, self.device = geom, median_roi, device
        along, perp = geom.axis_coords()
        self.dist_to_tip = np.hypot(along, perp)

    @torch.no_grad()
    def __call__(self, roi: np.ndarray):
        x = to_input(roi, self.median)[None].to(self.device)
        prob = self.model(x).softmax(1)[0, 1].cpu().numpy()
        m = (prob > 0.5).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
        extra = {"spatter_blobs": 0, "prob": prob}
        if n < 2:
            return np.zeros(m.shape, bool), extra
        best = min(range(1, n), key=lambda k: self.dist_to_tip[lab == k].min())
        a = stats[best, cv2.CC_STAT_AREA]
        extra["spatter_blobs"] = int(sum(1 for k in range(1, n)
                                         if k != best and stats[k, cv2.CC_STAT_AREA] < 0.1 * a))
        return lab == best, extra
