"""ActionHead with shared multi-resolution InternViT input and controlled sampling."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from action_head import ActionHead
from spatial_vlm import CHANNELS, GRID, corridor_points, sampling_grid


MODES = ('projected', 'global', 'mirrored')


@dataclass
class SpatialFrame:
    prefix: torch.Tensor
    grid: torch.Tensor
    calibration: torch.Tensor


class SpatialActionHead(ActionHead):
    def __init__(self, cfg, cells, table, device, mode='projected'):
        if mode not in MODES or cfg.geometry != 'executed' or cfg.ego_only or cfg.loss != 'joint':
            raise ValueError('Spatial controls use the tracked geometry and one declared visual read')
        super().__init__(cfg, cells, table, device)
        self.mode = mode
        width = cfg.width
        self.patch_project = nn.Sequential(nn.LayerNorm(CHANNELS), nn.Linear(CHANNELS, width))
        self.patch_pos = nn.Parameter(torch.randn(1, *GRID, width) * .02)
        self.global_attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.global_norm = nn.LayerNorm(width)
        self.local_query = nn.Linear(width, width, bias=False)
        self.local_key = nn.Linear(width, width, bias=False)
        self.local_value = nn.Linear(width, width)
        self.local_norm = nn.LayerNorm(width)
        x = ((torch.arange(6, dtype=torch.float32) + .5) / 6) * 2 - 1
        y = ((torch.arange(4, dtype=torch.float32) + .5) / 4) * 2 - 1
        y, x = torch.meshgrid(y, x, indexing='ij')
        self.register_buffer('global_sample', torch.stack((x, y), dim=-1).reshape(1, 1, 24, 2), persistent=False)
        self.to(device)

    def scene(self, frame, aux):
        scene = self.project_visual(frame.prefix.to(self.project_visual[1].weight.dtype)) + self.position
        state = self.project_state((aux / self.state_scale).clamp(-12., 12.))
        tokens = torch.cat((scene, state[:, None]), dim=1)
        queries = self.slot + state[:, None]
        slots = self.compress(queries, tokens, tokens, need_weights=False)[0] + queries
        slots = self.scene_norm(slots + self.slot_mlp(slots))
        features = self.patch_project(frame.grid.to(self.patch_project[1].weight.dtype))
        features = (features + self.patch_pos).permute(0, 3, 1, 2).contiguous()
        low_resolution = F.avg_pool2d(features, 2, 2).flatten(2).transpose(1, 2)
        visual = self.global_attention(slots, low_resolution, low_resolution, need_weights=False)[0]
        slots = self.global_norm(slots + visual)
        summary = self.scene_summary(torch.cat((slots.mean(1), scene[:,64], scene[:,66], state), dim=-1))
        coarse = self.coarse(summary).reshape(len(aux), self.n_actions, 3)
        return (slots, features, frame.calibration), summary, coarse

    def forward(self, frame, aux, labels, metrics):
        return self.losses(frame, aux, labels, metrics)[0]

    def spatial_read(self, query, features, calibration, executed):
        points = corridor_points(executed)
        sample, visible = sampling_grid(points, calibration)
        sample = sample.flatten(2, 3)
        visible = visible.flatten(2, 3)
        if self.mode == 'mirrored':
            sample = sample * sample.new_tensor([-1., 1.])
        elif self.mode == 'global':
            sample = self.global_sample.expand_as(sample)
            visible = torch.ones_like(visible)
        read = F.grid_sample(features, sample, align_corners=False).permute(0, 2, 3, 1)
        key = self.local_key(read)
        relevance = (self.local_query(query)[:, :, None] * key).sum(-1).float() / key.shape[-1]**.5
        weights = relevance.masked_fill(~visible, -1e4).softmax(dim=-1) * visible
        return (self.local_value(read) * weights[..., None]).sum(2)

    def fine_scores(self, spatial, summary, aux, ids):
        slots, features, calibration = spatial
        commands = self.poses[ids]
        executed = self.tracker(aux[:, 16], aux[:, 18], ids)
        motion = torch.cat([self.geometry_features(commands), self.geometry_features(executed)], dim=-1)
        action = self.action_embed(motion.flatten(2))
        attended = self.norm1(action + self.cross1(action, slots, slots, need_weights=False)[0])
        evidence = self.spatial_read(attended, features, calibration, executed)
        attended = self.local_norm(attended + evidence)
        return self.fine(torch.cat([attended, summary[:, None].expand(-1, ids.shape[1], -1)], dim=-1))
