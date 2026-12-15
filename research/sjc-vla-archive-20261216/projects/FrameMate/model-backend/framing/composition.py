"""Run UNIC once per preview and express its recommendation in upload coordinates."""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from .alignment import aligned_box
from .ranking import CENTER_TOLERANCE, box_guidance, select_index


ASSETS = Path(__file__).resolve().parents[1] / "artifacts" / "unic"
# The score ranks aesthetic proposals; it is not a calibrated probability.
MIN_SCORE = 0.25


def load_unic(assets, device):
    """Build the pinned architecture offline and strictly load the complete checkpoint."""
    upstream = str(assets / "upstream")
    if upstream not in sys.path:
        sys.path.insert(0, upstream)
    from models import build_model

    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(
            assets / "checkpoint.pth", map_location="cpu", weights_only=True, mmap=True
        )
    args = checkpoint["args"]
    args.device = "cpu"
    args.distributed = False
    # The checkpoint already includes ResNet; skip the upstream ImageNet download.
    with patch("models.backbone.is_main_process", return_value=False):
        model, _, postprocessors = build_model(args)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval().to(device), postprocessors["bbox"], 16 if args.dilation else 32


def normalize_frame(resized):
    return TF.normalize(TF.to_tensor(resized), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def uploaded_proposals(boxes, scores, feature_hw):
    """Map ranked unit-canvas XYXY proposals back to normalized, unmirrored JPEG space."""
    height, width = feature_hw
    pad_x, pad_y = round(width * 0.2), round(height * 0.2)
    canvas_w, canvas_h = width + 2 * pad_x, height + 2 * pad_y
    proposals = []
    for (x0, y0, x1, y1), score in zip(boxes, scores, strict=True):
        if not math.isfinite(score) or score < MIN_SCORE:
            continue
        left = (x0 * canvas_w - pad_x) / width
        right = (x1 * canvas_w - pad_x) / width
        top = (y0 * canvas_h - pad_y) / height
        bottom = (y1 * canvas_h - pad_y) / height
        if not all(math.isfinite(v) for v in (left, top, right, bottom)):
            continue
        if max(left, 0) >= min(right, 1) or max(top, 0) >= min(bottom, 1):
            continue

        proposals.append(((left, top, right, bottom), score))
    return proposals


def select_guidance(boxes, scores, feature_hw):
    proposals = uploaded_proposals(boxes, scores, feature_hw)
    return box_guidance(proposals[0][0]) if proposals else None


class CompositionModel:
    def __init__(self, assets=ASSETS, alignment_path=None, ranker=None):
        if alignment_path is None:
            alignment_path = os.environ.get("FRAMEMATE_ALIGNMENT_CALIBRATION", "baseline")
        self.alignment = None
        if alignment_path != "baseline":
            self.alignment = json.loads(Path(alignment_path).read_text())
        if ranker is None:
            ranker = os.environ.get("FRAMEMATE_COMPOSITION_RANKER", "baseline")
        self.selector = ranker if ranker in ("baseline", "simple", "stop_vote") else "learned"
        self.ranking_weights = None
        if self.selector != "baseline" and self.alignment is not None:
            raise ValueError("Run proposal ranking and B05 alignment in separate evaluations")
        if self.selector == "learned":
            self.ranking_weights = json.loads(Path(ranker).read_text())
        self.device = torch.device("cuda:0")
        if not torch.cuda.is_available():
            raise RuntimeError("UNIC requires the DSW PPU")
        torch.set_num_threads(2)
        self.model, self.postprocess, self.stride = load_unic(assets, self.device)
        # Unit target size with zero origin asks the author's top-five postprocessor
        # for the complete boxes on its expanded canvas, without pixel clipping.
        self.unit_size = torch.ones((1, 2), device=self.device)
        self.origin = torch.zeros((1, 4), device=self.device)

    @torch.inference_mode()
    def predict(self, rgb: np.ndarray, spatial=False):
        height, width = rgb.shape[:2]
        # Bound attention memory for panoramic inputs. The upstream implementation
        # requires at least one outpaint cell at both ends of each spatial axis.
        if min(height, width) * 1280 < max(height, width) * 3 * self.stride:
            return [], None
        # Training labels use whole 32-pixel ResNet cells. Match the official
        # resize grid on non-standard aspects too, retaining each axis's scale.
        scale = min(864 / min(height, width), 1280 / max(height, width))
        new_h, new_w = (round(n * scale / self.stride) * self.stride for n in (height, width))
        resized = TF.resize(Image.fromarray(rgb), [new_h, new_w])
        frame = normalize_frame(resized).to(self.device)
        outputs = self.model([frame], True, "soft")
        ranked = self.postprocess(outputs, self.unit_size, self.origin)[0]
        feature_hw = (new_h // self.stride, new_w // self.stride)
        proposals = uploaded_proposals(ranked["boxes"].tolist(), ranked["scores"].tolist(), feature_hw)
        grid = None
        if spatial and proposals:
            fh, fw = feature_hw
            ph, pw = round(fh * .2), round(fw * .2)
            visible = outputs["memory"][0][:, :, ph:ph + fh, pw:pw + fw]
            grid = torch.nn.functional.adaptive_avg_pool2d(visible, (3, 3))[0].cpu().numpy()
        return proposals, grid

    def __call__(self, rgb: np.ndarray, preferred_direction=None) -> dict | None:
        proposals, grid = self.predict(rgb, spatial=self.alignment is not None)
        index = select_index(proposals, self.selector, self.ranking_weights)
        if index is None:
            return None
        if preferred_direction is not None:
            for candidate, _ in proposals:
                guide = box_guidance(candidate)
                if guide["direction"] == preferred_direction:
                    return guide
            # UNIC may not propose the needed side. Move the current field of view
            # one small step, retaining its size and the unbounded v1 coordinates.
            dx, dy = {"left": (-.10, 0), "right": (.10, 0), "up": (0, -.10),
                      "down": (0, .10), "hold": (0, 0)}[preferred_direction]
            return box_guidance((dx, dy, 1 + dx, 1 + dy))
        box = proposals[index][0]
        if self.alignment is not None:
            box = aligned_box(proposals, rgb, grid, self.alignment, CENTER_TOLERANCE)
        return box_guidance(box)
