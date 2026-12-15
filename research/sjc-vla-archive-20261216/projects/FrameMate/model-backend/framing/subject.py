"""Single-frame subject-boundary evidence for portrait and macro framing."""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DIRECTIONS = ("left", "right", "up", "down")
DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "subject_edges.pt"


def contrast_direction(rgb):
    """Estimate foreground from its colour distance to the four background corners."""
    lab = cv2.cvtColor(cv2.resize(rgb, (80, 80)), cv2.COLOR_RGB2LAB).astype(np.float32)
    corners = [
        np.median(lab[y : y + 8, x : x + 8].reshape(-1, 3), axis=0)
        for x, y in ((0, 0), (72, 0), (0, 72), (72, 72))
    ]
    distance = np.min([np.linalg.norm(lab - c, axis=2) for c in corners], axis=0)
    fg = (distance > max(24, np.percentile(distance, 62))).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    )
    if count == 1:
        return None
    idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    if stats[idx, cv2.CC_STAT_AREA] < 0.09 * fg.size:
        return None
    m = labels == idx
    contact = np.array(
        [m[:, :3].mean(), m[:, -3:].mean(), m[:3, :].mean(), m[-3:, :].mean()]
    )
    if contact.max() < 0.04:
        return "hold"
    return DIRECTIONS[contact.argmax()] if contact.max() > 0.20 else None


class EdgeHead(nn.Module):
    """One logit per cut edge; the spatial features are from frozen CLIP patches."""

    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(
            nn.Conv2d(768, 48, 1),
            nn.GroupNorm(6, 48),
            nn.GELU(),
            nn.Conv2d(48, 32, 3, padding=1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
        )
        self.edge = nn.Sequential(
            nn.Linear(32 * 4 + 4, 48), nn.GELU(), nn.Dropout(0.12), nn.Linear(48, 1)
        )

    def forward(self, patches):
        features = self.project(patches)
        sides = (
            features[:, :, :, :2],
            features[:, :, :, -2:],
            features[:, :, :2, :],
            features[:, :, -2:, :],
        )
        global_mean = features.mean((2, 3))
        global_max = features.amax((2, 3))
        onehot = torch.eye(4, device=features.device)
        pooled = [
            torch.cat(
                [
                    s.mean((2, 3)),
                    s.amax((2, 3)),
                    global_mean,
                    global_max,
                    onehot[i].expand(len(s), -1),
                ],
                dim=1,
            )
            for i, s in enumerate(sides)
        ]
        return self.edge(torch.stack(pooled, dim=1)).squeeze(-1)


@torch.inference_mode()
def patches(scene, batch, resolution=224):
    # Stretch to the fixed patch grid so each outer strip always describes the
    # corresponding camera border. The existing scene classifier keeps its letterboxing.
    images = np.stack(
        [
            cv2.resize(rgb, (resolution, resolution), interpolation=cv2.INTER_AREA)
            for rgb in batch
        ]
    )
    pixels = (images.astype(np.float32) / 255 - scene.mean) / scene.std
    pixels = torch.from_numpy(pixels).permute(0, 3, 1, 2).to(scene.device)
    tokens = scene.vision(
        pixel_values=pixels, interpolate_pos_encoding=resolution != 224
    ).last_hidden_state[:, 1:]
    return (
        F.layer_norm(tokens, (tokens.shape[-1],))
        .transpose(1, 2)
        .reshape(len(batch), 768, resolution // 16, resolution // 16)
    )


class SubjectGuide:
    def __init__(self, mode, scene):
        self.scene = scene
        self.head = None
        if mode != "contrast":
            data = torch.load(
                DEFAULT_WEIGHTS if mode == "subject" else mode,
                map_location="cpu",
                weights_only=True,
            )
            self.head = EdgeHead().to(scene.device).eval()
            self.head.load_state_dict(data["state"])
            self.resolution = data.get("resolution", 224)
            self.cut = data["cut"]
            self.clear = data["clear"]

    @torch.inference_mode()
    def __call__(self, rgb):
        if self.head is None:
            return contrast_direction(rgb)
        scores = self.head(patches(self.scene, [rgb], self.resolution)).sigmoid()[0]
        value, index = scores.max(0)
        if value.item() >= self.cut:
            return DIRECTIONS[index.item()]
        return "hold" if value.item() <= self.clear else None
