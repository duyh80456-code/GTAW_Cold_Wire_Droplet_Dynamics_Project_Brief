"""SAM 2 mask propagation through a video from an automatic wire-tip prompt (optional).

Requires the official repo (scripts/fetch_third_party.sh --with-sam2; pip install -e
third_party/sam2), torch >= 2.5 and preferably a CUDA GPU; it does not run on the project's
reference Intel-Mac CPU environment. Uses the public video-predictor API of
facebookresearch/sam2 (build_sam2_video_predictor / init_state / add_new_points_or_box /
propagate_in_video). Fine-tuning SAM 2 on the manual masks should follow the repo's
`training/` recipe; this module covers zero-shot / fine-tuned inference.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

from ..config import Geometry
from ..io import iter_frames


def export_roi_jpegs(video, geom: Geometry, out_dir) -> int:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for i, _, g in iter_frames(video, geom.roi_box):
        cv2.imwrite(str(out_dir / f"{i:05d}.jpg"), g, [cv2.IMWRITE_JPEG_QUALITY, 95])
        n += 1
    return n


def propagate(video, geom: Geometry, model_cfg: str, checkpoint: str,
              prompt_offset_px: float = 15.0, reprompt_every: Optional[int] = 60,
              device: str = "cuda") -> Dict[int, np.ndarray]:
    """Return {frame_index: droplet mask (bool, ROI)}.

    Positive point: just ahead of / below the wire tip (inside the pendant droplet);
    negative point: on the solid wire well behind the tip. The prompt is repeated every
    `reprompt_every` frames because transfers make the droplet disappear and re-form.
    """
    import torch
    from sam2.build_sam import build_sam2_video_predictor

    pos = geom.tip - prompt_offset_px * geom.wire_dir + 0.5 * prompt_offset_px * np.array([0, 1])
    neg = geom.tip + 4 * prompt_offset_px * geom.wire_dir
    points = np.array([pos, neg], np.float32)
    labels = np.array([1, 0], np.int32)

    predictor = build_sam2_video_predictor(model_cfg, checkpoint, device=device)
    masks: Dict[int, np.ndarray] = {}
    with tempfile.TemporaryDirectory() as tmp:
        n = export_roi_jpegs(video, geom, tmp)
        with torch.inference_mode():
            state = predictor.init_state(video_path=tmp)
            for f in range(0, n, reprompt_every or n):
                predictor.add_new_points_or_box(inference_state=state, frame_idx=f, obj_id=1,
                                                points=points, labels=labels)
            for f, obj_ids, logits in predictor.propagate_in_video(state):
                masks[f] = (logits[0, 0] > 0).cpu().numpy()
    return masks
