"""A learned EC scorer conditioned on the policy's previous actual plan."""
import torch
from torch import nn
from torch.nn import functional as F

from .v2_supervised_scorer import V2SupervisedScorerHeads
from .model import wrap_angle


SCHEMA = 'qwendrive64_causal_plan_scorer_inference_v1'
PREVIOUS_INPUT_KEYS = ('previous_trajectory', 'previous_ego', 'previous_origin',
                       'plan_delta_seconds', 'previous_plan_valid')


def motion_channels(poses, ego):
    xy = torch.cat([torch.zeros_like(poses[..., :1, :2]), poses[..., :2]], -2)
    velocity = torch.diff(xy, dim=-2)/.5
    initial_v = ego[..., None, :2].expand(*velocity.shape[:-2], 1, 2)
    acceleration = torch.diff(torch.cat([initial_v, velocity], -2), dim=-2)/.5
    yaw = torch.cat([torch.zeros_like(poses[..., :1, 2]), poses[..., 2]], -1)
    yaw_rate = wrap_angle(torch.diff(yaw, dim=-1))/.5
    return torch.cat([poses[..., :2]/50., poses[..., 2:3].sin(), poses[..., 2:3].cos(),
                      velocity/20., acceleration/10., yaw_rate[..., None],
                      torch.ones_like(yaw_rate[..., None])], -1)


def aligned_previous(previous, origin, delta):
    """Resample only the old model plan, then express it in the current frame."""
    knots = torch.cat([torch.zeros_like(previous[:, :1]), previous], 1)
    yaw_steps = wrap_angle(torch.diff(knots[..., 2], dim=-1))
    yaw = torch.cat([torch.zeros_like(yaw_steps[:, :1]), yaw_steps.cumsum(-1)], -1)
    knots = torch.cat([knots[..., :2], yaw[..., None]], -1)
    # Current0..3.5 seconds overlaps previous(delta)..(delta+3.5).
    u = (torch.arange(8, device=previous.device)[None]*.5+delta[:, None])/.5
    index = u.floor().long().clamp(0, 7)
    alpha = (u-index).clamp(0, 1)[..., None]
    lo = torch.gather(knots, 1, index[..., None].expand(-1, -1, 3))
    hi = torch.gather(knots, 1, (index+1)[..., None].expand(-1, -1, 3))
    interpolated = lo+(hi-lo)*alpha
    c, s = origin[:, 2].cos()[:, None], origin[:, 2].sin()[:, None]
    x, y = interpolated[..., 0], interpolated[..., 1]
    return torch.stack([c*x-s*y+origin[:, None, 0], s*x+c*y+origin[:, None, 1],
                        wrap_angle(interpolated[..., 2]+origin[:, None, 2])], -1)


class CausalPlanScorerHeads(V2SupervisedScorerHeads):
    def __init__(self, base, previous_information=True):
        super().__init__(base, 'v2_single_frame')
        self.previous_information = previous_information
        # Current and previous80-channel geometry, overlap32, ego8+8,
        # old origin3, time1, availability1 =213.
        self.context = nn.Sequential(nn.LayerNorm(base.config.hidden_dim+213),
            nn.Linear(base.config.hidden_dim+213, 256), nn.GELU(), nn.Linear(256, 128),
            nn.GELU(), nn.Linear(128, 1))
        self.safety_head = nn.Linear(base.config.hidden_dim, 1)
        nn.init.zeros_(self.context[-1].weight)
        nn.init.zeros_(self.context[-1].bias)
        nn.init.zeros_(self.safety_head.weight)
        nn.init.constant_(self.safety_head.bias, 3.)

    def set_scorer_training(self, use_v2=True):
        super().set_scorer_training(use_v2)
        self.v2_temporal_head.requires_grad_(False)
        self.v2_comfort_head.requires_grad_(False)
        for module in (self.base.heads.total_head, self.base.heads.component_head,
                       self.base.heads.risk_head):
            module.requires_grad_(False)
        for module in (self.context, self.safety_head):
            module.train().requires_grad_(True)

    def condition(self, output, batch, trajectories):
        hidden = output['v2_hidden'].float()
        b, k = trajectories.shape[:2]
        poses = trajectories.detach().float()
        ego = batch['ego'].float()
        current = motion_channels(poses, ego[:, None].expand(-1, k, -1)).flatten(-2)
        previous = batch['previous_trajectory'].detach().float()
        previous_ego = batch['previous_ego'].float()
        origin = batch['previous_origin'].float()
        delta = batch['plan_delta_seconds'].float().flatten()
        valid = batch['previous_plan_valid'].bool().flatten()
        old_geometry = motion_channels(previous, previous_ego).flatten(-2)
        aligned = aligned_previous(previous, origin, delta)
        now = torch.cat([torch.zeros_like(poses[..., :1, :]), poses], -2)[..., :8, :]
        difference_xy = (now[..., :2]-aligned[:, None, :, :2])/5.
        dyaw = wrap_angle(now[..., 2]-aligned[:, None, :, 2])
        difference = torch.cat([difference_xy, dyaw.sin()[..., None],
                                (dyaw.cos()-1)[..., None]], -1).flatten(-2)
        ego_scale = torch.tensor([20., 20., 10., 10., 1., 1., 1., 1.], device=ego.device)
        previous_fields = torch.cat([old_geometry[:, None].expand(-1, k, -1), difference,
            (previous_ego/ego_scale)[:, None].expand(-1, k, -1),
            (origin/torch.tensor([50., 50., 1.], device=origin.device))[:, None].expand(-1, k, -1),
            delta[:, None, None].expand(-1, k, 1)], -1)
        previous_fields = previous_fields*valid[:, None, None]
        if not self.previous_information:
            previous_fields = torch.zeros_like(previous_fields)
        context = torch.cat([hidden, current, previous_fields,
                             (ego/ego_scale)[:, None].expand(-1, k, -1),
                             valid[:, None, None].expand(-1, k, 1).float()], -1)
        with torch.autocast(hidden.device.type, enabled=False):
            ec_logits = self.context(context).squeeze(-1)
            safe_logits = self.safety_head(hidden).squeeze(-1)
            single = output['v2_single_logits'].sigmoid()
            conditional = (14.*single+2.*safe_logits.sigmoid()*ec_logits.sigmoid())/16.
            scores = torch.where(valid[:, None], conditional, single)
        output.update(causal_ec_logits=ec_logits, causal_safety_logits=safe_logits,
                      scores=scores, score_logits=torch.logit(scores.clamp(1e-6, 1.-1e-6)))
        return output

    def score_trajectories(self, batch, trajectories):
        missing = set(PREVIOUS_INPUT_KEYS)-set(batch)
        if missing:
            raise ValueError('causal planner needs an explicit previous-plan state: '+str(sorted(missing)))
        output = super().score_trajectories(batch, trajectories, return_hidden=True)
        return self.condition(output, batch, trajectories)
