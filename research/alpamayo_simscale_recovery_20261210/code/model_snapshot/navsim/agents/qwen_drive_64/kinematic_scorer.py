"""Explicit candidate motion features for the otherwise unchanged scorer."""
import torch
from torch import nn

from navsim.agents.qwen_drive_64.model import wrap_angle


FEATURE_SPEC = 'candidate_motion_summary128_curvature_jerk_ego_command_v1'


def candidate_motion_features(trajectories, ego, interval=.5):
    """Use predicted coordinates and observed ego only; output[B,K,128]."""
    with torch.autocast(trajectories.device.type, enabled=False):
        tau = trajectories.detach().float()
        ego = ego.float()
        xy = torch.cat([torch.zeros_like(tau[:, :, :1, :2]), tau[..., :2]], -2)
        velocity = torch.diff(xy, dim=-2) / interval
        initial_v = ego[:, None, None, :2].expand(*velocity.shape[:2], 1, 2)
        acceleration = torch.diff(torch.cat([initial_v, velocity], -2), dim=-2) / interval
        initial_a = ego[:, None, None, 2:4].expand(*velocity.shape[:2], 1, 2)
        jerk = torch.diff(torch.cat([initial_a, acceleration], -2), dim=-2) / interval
        yaw = tau[..., 2]
        yaw_rate = wrap_angle(torch.diff(torch.cat([torch.zeros_like(yaw[..., :1]), yaw], -1), dim=-1)) / interval
        heading = torch.stack([yaw.cos(), yaw.sin()], -1)
        normal = torch.stack([-yaw.sin(), yaw.cos()], -1)
        speed = velocity.norm(dim=-1)
        curvature = yaw_rate / speed.clamp_min(1.)
        along_v = (velocity * heading).sum(-1)
        across_v = (velocity * normal).sum(-1)
        along_a = (acceleration * heading).sum(-1)
        across_a = (acceleration * normal).sum(-1)
        along_j = (jerk * heading).sum(-1)
        across_j = (jerk * normal).sum(-1)
        point = torch.stack([along_v / 20., across_v / 20., speed / 20.,
                             along_a / 10., across_a / 10., curvature / .2,
                             speed * yaw_rate / 10., along_j / 20., across_j / 20.,
                             yaw_rate / 1.5], -1).flatten(-2)
        acceleration_norm = acceleration.norm(dim=-1)
        jerk_norm = jerk.norm(dim=-1)
        summary = torch.stack([
            speed.mean(-1) / 20., speed.amax(-1) / 20., speed.amin(-1) / 20., speed[..., -1] / 20.,
            acceleration_norm.mean(-1) / 10., acceleration_norm.amax(-1) / 10.,
            jerk_norm.mean(-1) / 20., jerk_norm.amax(-1) / 20.,
            curvature.abs().mean(-1) / .2, curvature.abs().amax(-1) / .2,
            (speed * interval).sum(-1) / 80.,
            (along_v < -.2).float().mean(-1), (speed < .2).float().mean(-1),
            yaw[..., -1].sin(), yaw[..., -1].cos(),
            across_a.abs().amax(-1) / 10.], -1)
        # Interactions remain learned; no hand-coded left/right convention.
        route_interaction = (summary[..., :8, None] * ego[:, None, None, 4:8]).flatten(-2)
        return torch.cat([point, summary, route_interaction], -1)


class KinematicScorerQwenDrive64Heads(nn.Module):
    def __init__(self, heads):
        super().__init__()
        self.heads = heads
        c = heads.config
        self.local_geometry = nn.Sequential(nn.Linear(128, c.hidden_dim), nn.GELU(),
                                             nn.Linear(c.hidden_dim, c.hidden_dim))
        nn.init.zeros_(self.local_geometry[-1].weight)
        nn.init.zeros_(self.local_geometry[-1].bias)

    @property
    def config(self):
        return self.heads.config

    def configuration(self):
        return self.heads.configuration()

    def set_scorer_training(self):
        self.train(); self.heads.set_phase('scorer')
        self.local_geometry.requires_grad_(True)

    def score_trajectories(self, batch, trajectories):
        memory, mask = self.heads._scene(self.heads.scorer_scene, batch)
        h = self.heads.coordinate_encoder(trajectories, batch['ego'])
        features = candidate_motion_features(trajectories, batch['ego'], self.config.interval)
        update = self.local_geometry(features)
        self.last_branch_update_rms = update.detach().float().square().mean().sqrt()
        self.last_global_query_rms = h.detach().float().square().mean().sqrt()
        h = h + update
        for layer in self.heads.scorer:
            h = layer(h, memory, mask)
        h = self.heads.scorer_norm(h)
        if self.config.scorer_head_fp32:
            with torch.autocast(h.device.type, enabled=False):
                total = self.heads.total_head(h.float()).squeeze(-1)
        else:
            total = self.heads.total_head(h).squeeze(-1)
        return dict(score_logits=total, scores=total.sigmoid(),
                    component_logits=self.heads.component_head(h), risk_logits=self.heads.risk_head(h))

    def forward(self, batch, selection='scorer'):
        if selection != 'scorer':
            raise ValueError('the augmented scorer deploys its learned selection')
        outputs = ({'trajectories': batch['candidate_trajectories'].detach()}
                   if 'candidate_trajectories' in batch else self.heads.generate(batch))
        outputs.update(self.score_trajectories(batch, outputs['trajectories']))
        index = outputs['scores'].argmax(-1)
        outputs['selected_index'] = index
        outputs['trajectory'] = outputs['trajectories'][torch.arange(len(index), device=index.device), index]
        return outputs
