"""Read current native visual evidence separately at every predicted waypoint."""
from copy import deepcopy

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .model import wrap_angle


def waypoint_motion_features(trajectories, ego, interval):
    tau = trajectories.detach().float()
    b, k, t, _ = tau.shape
    xy = torch.cat((torch.zeros_like(tau[:, :, :1, :2]), tau[..., :2]), -2)
    velocity = torch.diff(xy, dim=-2)/interval
    initial = ego[:, None, None, :2].expand(b, k, 1, 2).float()
    acceleration = torch.diff(torch.cat((initial, velocity), -2), dim=-2)/interval
    yaw = tau[..., 2]
    rate = wrap_angle(torch.diff(torch.cat((torch.zeros_like(yaw[..., :1]), yaw), -1), dim=-1))/interval
    times = torch.arange(1, t+1, device=tau.device, dtype=tau.dtype).view(1, 1, t, 1)
    times = times.expand(b, k, t, 1)*interval
    return torch.cat((tau[..., :2]/50., yaw.sin()[..., None], yaw.cos()[..., None],
                      velocity/20., acceleration/10., rate[..., None], times/4.), -1)


class WaypointVisualRefinement(nn.Module):
    def __init__(self, config, source_block, mode, geometry_mode=None):
        super().__init__()
        if mode not in ('actual', 'zero'):
            raise ValueError('waypoint visual mode must be actual or zero-information')
        self.mode, self.config = mode, config
        width = config.hidden_dim
        self.point_encoder = nn.Sequential(nn.Linear(10, width), nn.GELU(), nn.Linear(width, width))
        self.point_time = nn.Embedding(config.num_poses, width)
        nn.init.normal_(self.point_time.weight, std=.02)
        self.point_cross = deepcopy(source_block)
        self.point_fusion = nn.Sequential(nn.Linear(config.num_poses*width, width), nn.GELU(),
                                           nn.Linear(width, width))
        nn.init.zeros_(self.point_fusion[-1].weight)
        nn.init.zeros_(self.point_fusion[-1].bias)
        self.geometry_mode = None
        if geometry_mode is not None:
            self.enable_geometry(geometry_mode)

    def enable_geometry(self, mode):
        if mode not in ('actual', 'zero') or self.geometry_mode is not None:
            raise ValueError('Preserve an existing geometry prior; use actual or zero')
        self.geometry_mode = mode
        self.geometry_bias = nn.Parameter(torch.zeros(self.config.num_heads))

    def forward(self, hidden, trajectories, ego, visual_memory, camera_calibrations=None):
        b, k, width = hidden.shape
        points = self.point_encoder(waypoint_motion_features(
            trajectories, ego, self.config.interval))
        points = points+self.point_time.weight.to(points.dtype)[None, None]
        query = (hidden[:, :, None]+points).reshape(b, k*self.config.num_poses, width)
        mask = torch.ones(visual_memory.shape[:2], dtype=torch.bool, device=hidden.device)
        point_mask = None
        if self.geometry_mode == 'actual':
            if camera_calibrations is None:
                raise ValueError('point geometry needs observed camera calibration')
            from tools.qwen_drive_64.waypoint_visual_geometry import batch_waypoint_volume_masks
            point_mask = torch.from_numpy(batch_waypoint_volume_masks(
                trajectories.detach().float().cpu().numpy(), camera_calibrations)).to(hidden.device)
            point_mask = point_mask.reshape(b, k*self.config.num_poses, -1)
        elif self.geometry_mode == 'zero':
            point_mask = torch.zeros((b, k*self.config.num_poses, visual_memory.shape[1]),
                                     dtype=torch.bool, device=hidden.device)
        if point_mask is not None:
            self.last_projected_query_fraction = point_mask.any(-1).detach().float().mean()
            self.last_projected_tokens_per_query = point_mask.sum(-1).detach().float().mean()

        def read_visual(q, memory):
            if point_mask is not None:
                # All image tokens remain accessible. Only a learned bounded
                # logit bias uses the projected nominal vehicle region.
                bias = 4.*self.geometry_bias.tanh()
                attention_bias = (point_mask[:, None].to(q.dtype)*bias[None, :, None, None])
                attention_bias = attention_bias.reshape(b*self.config.num_heads, q.shape[1], memory.shape[1])
                block = self.point_cross
                memory = block.norm_scene(memory)
                delta = block.drop(block.cross(block.norm_q(q), memory, memory,
                    attn_mask=attention_bias, need_weights=False)[0])
                value = q+delta
                return value+block.drop(block.ff(block.norm_ff(value)))-q
            return self.point_cross(q, memory, mask)-q

        # Recompute this larger attention block during backward rather than
        # retaining a64x8 query attention map for every training scene.
        observed = (checkpoint(read_visual, query, visual_memory, use_reentrant=False)
                    if self.training and torch.is_grad_enabled()
                    else read_visual(query, visual_memory))
        update = self.point_fusion(observed.reshape(b, k, self.config.num_poses*width))
        self.last_update_rms = update.detach().float().square().mean().sqrt()
        return hidden+update
