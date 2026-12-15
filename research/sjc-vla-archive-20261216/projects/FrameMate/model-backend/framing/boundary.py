"""Single-frame subject localization and safety-margin guidance for B10."""

from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file

from .subject import DIRECTIONS

ASSETS = Path(__file__).resolve().parents[1] / "artifacts/reliable/model.safetensors"
WEIGHTS = Path(__file__).with_name("boundary.pt")
GRID = 24
RESOLUTION = 14 * GRID


class SpatialEncoder:
    def __init__(self, device="cuda"):
        import timm

        self.device = torch.device(device)
        self.model = timm.create_model(
            "vit_small_patch14_reg4_dinov2", pretrained=False, num_classes=0
        )
        self.model.load_state_dict(load_file(str(ASSETS)))
        self.model.set_input_size(img_size=RESOLUTION)
        self.model.eval().to(self.device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def __call__(self, images):
        a = np.stack(
            [
                cv2.resize(im, (RESOLUTION, RESOLUTION), interpolation=cv2.INTER_AREA)
                for im in images
            ]
        )
        x = torch.from_numpy(a).to(self.device).permute(0, 3, 1, 2).float() / 255
        tokens = self.model.forward_features((x - self.mean) / self.std)
        return tokens[:, self.model.num_prefix_tokens :].transpose(1, 2).reshape(
            len(a), 384, GRID, GRID
        ), tokens[:, 0]


class BoundaryHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Sequential(
            nn.Conv2d(384, 64, 1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 48, 3, padding=1),
            nn.GroupNorm(6, 48),
            nn.GELU(),
        )
        self.inside = nn.Conv2d(48, 1, 1)
        self.strip = nn.Sequential(
            nn.Conv1d(97, 48, 3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(8),
            nn.Flatten(),
        )
        self.side = nn.Sequential(
            nn.Linear(48 * 8 + 4, 80), nn.GELU(), nn.Dropout(0.12), nn.Linear(80, 2)
        )
        self.scope = nn.Sequential(
            nn.LayerNorm(384),
            nn.Linear(384, 96),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(96, 3),
        )

    def forward(self, patches, cls):
        f = self.visual(patches)
        inside = self.inside(f)
        axes = [
            torch.cat([f.mean(i), f.amax(i), inside.sigmoid().mean(i)], dim=1)
            for i in (2, 3)
        ]
        strips = torch.stack(
            (axes[0], axes[0].flip(-1), axes[1], axes[1].flip(-1)), dim=1
        )
        desc = self.strip(strips.flatten(0, 1)).reshape(len(f), 4, -1)
        side_id = torch.eye(4, device=f.device).expand(len(f), 4, 4)
        out = self.side(torch.cat([desc, side_id], dim=2))
        return out[:, :, 0], out[:, :, 1], inside[:, 0], self.scope(cls)


def edge_direction(scores, margins, foreground, threshold):
    """Only move towards an edge with evidence that the primary subject crosses it."""
    count, _, stats, _ = cv2.connectedComponentsWithStats(foreground.astype(np.uint8))
    clearance = np.ones(4)
    if count > 1:
        x, y, w, h, _ = stats[1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])]
        height, width = foreground.shape
        clearance = np.array(
            [x / width, (width - x - w) / width, y / height, (height - y - h) / height]
        )
    crossing = (clearance == 0) | (margins < 0)
    # Moving the window consumes one 10% step on the opposite side.
    # Allow a one-cell localization error when comparing mask and margin.
    opposite = [1, 0, 3, 2]
    step = 0.10
    opposite_margin = margins[opposite]
    room = (
        (clearance[opposite] >= step)
        | (opposite_margin >= step + 1 / GRID)
        | ((margins < -step / 2) & (opposite_margin >= step))
    )
    supported = np.where(crossing & room, scores, 0)
    index = int(supported.argmax())
    return DIRECTIONS[index] if supported[index] >= threshold else "hold"


class BoundaryGuide:
    def __init__(self, path=WEIGHTS):
        self.encoder = SpatialEncoder()
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.head = BoundaryHead().cuda().eval()
        self.head.load_state_dict(state["state"])
        self.move_threshold = state["move_threshold"]
        self.scope_threshold = state["scope_threshold"]

    @torch.inference_mode()
    def predict(self, rgb):
        edge, margins, inside, scope = self.head(*self.encoder([rgb]))
        p, cls = scope.softmax(-1)[0].max(0)
        scene = ("other", "portrait", "macro")[int(cls)]
        direction = edge_direction(
            edge[0].sigmoid().cpu().numpy(),
            margins[0].cpu().numpy(),
            (inside[0] > 0).cpu().numpy(),
            self.move_threshold,
        )
        return scene, float(p), direction
