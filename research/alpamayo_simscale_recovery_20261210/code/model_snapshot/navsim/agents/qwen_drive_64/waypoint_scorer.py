"""Score native64 proposals with observation attention at each waypoint."""
from copy import deepcopy

import torch
from torch import nn

from navsim.agents.qwen_drive_64.model import wrap_angle


class WaypointScorerQwenDrive64Heads(nn.Module):
    def __init__(self, heads):
        super().__init__()
        self.heads = heads
        c = heads.config
        if c.scorer_aggregation != 'direct':
            raise ValueError('waypoint scorer requires the direct learned total head')
        self.point_encoder = nn.Sequential(nn.Linear(10, c.hidden_dim), nn.GELU(),
                                           nn.Linear(c.hidden_dim, c.hidden_dim))
        self.point_time = nn.Embedding(c.num_poses, c.hidden_dim)
        nn.init.normal_(self.point_time.weight, std=.02)
        self.point_cross = deepcopy(heads.scorer[-1])
        self.point_fusion = nn.Sequential(nn.Linear(c.num_poses * c.hidden_dim, c.hidden_dim),
                                          nn.GELU(), nn.Linear(c.hidden_dim, c.hidden_dim))
        nn.init.zeros_(self.point_fusion[-1].weight)
        nn.init.zeros_(self.point_fusion[-1].bias)

    @property
    def config(self): return self.heads.config

    def configuration(self): return self.heads.configuration()

    def set_scorer_training(self):
        self.train()
        self.heads.set_phase('scorer')

    def point_features(self, trajectories, ego):
        tau = trajectories.detach().float()
        b, k, t, _ = tau.shape
        xy = torch.cat([torch.zeros_like(tau[:, :, :1, :2]), tau[..., :2]], dim=-2)
        velocity = torch.diff(xy, dim=-2) / self.config.interval
        initial = ego[:, None, None, :2].expand(b, k, 1, 2).float()
        acceleration = torch.diff(torch.cat([initial, velocity], dim=-2), dim=-2) / self.config.interval
        yaw = tau[..., 2]
        yaw_rate = wrap_angle(torch.diff(torch.cat([torch.zeros_like(yaw[..., :1]), yaw], dim=-1), dim=-1)) / self.config.interval
        time = torch.arange(1, t + 1, device=tau.device, dtype=tau.dtype).view(1, 1, t, 1).expand(b, k, t, 1) * self.config.interval
        return torch.cat([tau[..., :2] / 50., yaw.sin()[..., None], yaw.cos()[..., None],
                          velocity / 20., acceleration / 10., yaw_rate[..., None], time / 4.], dim=-1)

    def score_trajectories(self, batch, trajectories):
        memory, mask = self.heads._scene(self.heads.scorer_scene, batch)
        h = self.heads.coordinate_encoder(trajectories, batch['ego'])
        for block in self.heads.scorer:
            h = block(h, memory, mask)
        b, k, dim = h.shape
        points = self.point_encoder(self.point_features(trajectories, batch['ego']))
        points = points + self.point_time.weight.to(points.dtype)[None, None]
        query = (h[:, :, None] + points).reshape(b, k * self.config.num_poses, dim)
        observed = self.point_cross(query, memory, mask) - query
        delta = self.point_fusion(observed.reshape(b, k, self.config.num_poses * dim))
        self.last_branch_update_rms = delta.detach().float().square().mean().sqrt()
        self.last_global_query_rms = h.detach().float().square().mean().sqrt()
        h = self.heads.scorer_norm(h + delta)
        if self.config.scorer_head_fp32:
            with torch.autocast(device_type=h.device.type, enabled=False):
                total = self.heads.total_head(h.float()).squeeze(-1)
        else:
            total = self.heads.total_head(h).squeeze(-1)
        return dict(score_logits=total, scores=total.sigmoid(),
                    component_logits=self.heads.component_head(h), risk_logits=self.heads.risk_head(h))

    def forward(self, batch, selection='scorer'):
        if selection != 'scorer':
            raise ValueError('waypoint model deploys its learned scorer')
        outputs = ({'trajectories': batch['candidate_trajectories'].detach()}
                   if 'candidate_trajectories' in batch else self.heads.generate(batch))
        outputs.update(self.score_trajectories(batch, outputs['trajectories']))
        index = outputs['scores'].argmax(-1)
        outputs['selected_index'] = index
        outputs['trajectory'] = outputs['trajectories'][torch.arange(len(index), device=index.device), index]
        return outputs
