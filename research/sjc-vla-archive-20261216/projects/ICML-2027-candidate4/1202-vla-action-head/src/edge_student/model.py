"""Same-observation Edge trajectory and static-candidate baselines."""

import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from action_head import mlp, motion_features
from direct_actor import DirectActor, trajectory_loss
from matched_data import eligible_actions


METHODS = ("bc", "drivor-v1", "static-components", "static-total")
CANDIDATE_METHODS = METHODS[2:]
SLOTS, FEATURE_WIDTH, AUX_WIDTH, MENU_SIZE = 132, 2048, 24, 128
STATE_SCALE = (12., 3., .5, 8., 2., .4, 5., 1., .2, 1., 1., 1.,
               1., 1., 1., 1., 10., 2., 3., 3., 1., 1., 1., 1.)


class SceneEncoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("state_scale", torch.tensor(STATE_SCALE))
        self.image = nn.Sequential(nn.LayerNorm(FEATURE_WIDTH), nn.Linear(FEATURE_WIDTH, width))
        self.query = nn.Sequential(nn.LayerNorm(FEATURE_WIDTH), nn.Linear(FEATURE_WIDTH, width))
        self.state = nn.Sequential(mlp(AUX_WIDTH, width, width), nn.LayerNorm(width))
        self.position = nn.Parameter(torch.randn(1, SLOTS, width) * .02)
        self.time = nn.Parameter(torch.randn(1, 8, width) * .10)
        self.read = nn.MultiheadAttention(width, 4, batch_first=True)
        self.read_norm = nn.LayerNorm(width)
        self.temporal = nn.ModuleList(
            nn.TransformerEncoderLayer(width, 4, 3 * width, dropout=0., activation="gelu",
                                       batch_first=True, norm_first=True)
            for _ in range(2)
        )

    def forward(self, z, query, aux):
        if z.shape[1:] != (SLOTS, FEATURE_WIDTH) or query.shape != (len(z), FEATURE_WIDTH):
            raise ValueError("Expected one Edge query and 132 Edge spatial tokens per scene")
        if aux.shape != (len(z), AUX_WIDTH):
            raise ValueError("Expected same-scene 24-dimensional past ego state")
        visual = self.image(z.float()) + self.position
        history = self.state((aux / self.state_scale).clamp(-8., 8.))
        slots = self.time + (self.query(query.float()) + history)[:, None]
        slots = self.read_norm(slots + self.read(slots, visual, visual, need_weights=False)[0])
        for layer in self.temporal:
            slots = layer(slots)
        return slots


class TrajectoryHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.scene = SceneEncoder(width)
        self.control = nn.Sequential(nn.LayerNorm(width), mlp(width, width, 2))
        nn.init.normal_(self.control[-1][-1].weight, std=.005)
        nn.init.zeros_(self.control[-1][-1].bias)

    def forward(self, z, query, aux):
        controls = self.control(self.scene(z, query, aux)).float()
        return DirectActor.integrate(aux, controls)


class CandidateHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.scene = SceneEncoder(width)
        self.motion = nn.Sequential(mlp(8 * 9, 2 * width, width), nn.LayerNorm(width))
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.output = mlp(3 * width, 2 * width, 6)
        self.scale = math.sqrt(width)

    def forward(self, z, query, aux, poses):
        if poses.ndim != 4 or poses.shape[0] != len(z) or poses.shape[2:] != (8, 3):
            raise ValueError("Expected an eight-pose candidate menu per scene")
        slots = self.scene(z, query, aux)
        action = self.motion(motion_features(poses.float()))
        attention = (self.query(action) @ self.key(slots).transpose(-2, -1) / self.scale).softmax(dim=-1)
        context = attention @ self.value(slots)
        return self.output(torch.cat((action, context, action * context), dim=-1)).float()


def make_head(method, width=192):
    if method in CANDIDATE_METHODS:
        return CandidateHead(width)
    if method in METHODS:
        return TrajectoryHead(width)
    raise ValueError(f"Unknown method {method}")


def candidate_values(method, logits):
    if method == "static-total":
        return logits[..., 5].sigmoid()
    if method != "static-components":
        raise ValueError(f"Not a candidate scoring method: {method}")
    nc, dac, progress, ttc, comfort = logits[..., :5].sigmoid().unbind(-1)
    return nc * dac * (5 * progress + 5 * ttc + 2 * comfort) / 12


def training_loss(method, model, batch):
    args = (batch["z"], batch["query"], batch["aux"])
    if method in CANDIDATE_METHODS:
        logits = model(*args, batch["poses"])
        targets = batch["final_scores"]
        values = candidate_values(method, logits)
        ranking = -((targets / .15).softmax(-1) * (values / .15).log_softmax(-1)).sum(-1).mean()
        components = F.binary_cross_entropy_with_logits(logits[..., :5], batch["components"])
        if method == "static-total":
            return .5 * components + ranking + F.smooth_l1_loss(values, targets, beta=.10)
        return components + ranking
    prediction = model(*args)
    imitation = trajectory_loss(prediction, batch["gt"])
    if method == "drivor-v1":
        return .20 * imitation + .80 * trajectory_loss(prediction, batch["teacher"])
    return imitation


def select_menu(aux, bank):
    return eligible_actions(np.asarray(aux, dtype=np.float32), bank, MENU_SIZE)


@torch.inference_mode()
def predict(method, model, z, query, aux, bank=None):
    """Return a single trajectory using observations and, for candidate heads, a static asset."""
    if method not in CANDIDATE_METHODS:
        return model(z, query, aux), None
    ids = select_menu(aux.detach().cpu().numpy(), bank)
    poses = torch.from_numpy(bank[ids]).to(device=z.device)
    values = candidate_values(method, model(z, query, aux, poses))
    picked = values.argmax(dim=-1)
    rows = torch.arange(len(z), device=z.device)
    return poses[rows, picked], torch.from_numpy(ids).to(device=z.device)[rows, picked]
