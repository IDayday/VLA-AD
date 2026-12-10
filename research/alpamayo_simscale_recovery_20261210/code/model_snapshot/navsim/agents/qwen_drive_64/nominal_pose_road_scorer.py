"""Auxiliary per-pose road knowledge with the deployed PDMS selector retained."""
import torch
from torch import nn
from torch.nn import functional as F

from .losses import masked_mean, scorer_loss


SCHEMA = 'qwendrive64_nominal_pose_road_scorer_inference_v1'


class NominalPoseRoadScorerHeads(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.road_head = nn.Linear(base.config.hidden_dim, base.config.num_poses)
        nn.init.zeros_(self.road_head.weight)
        nn.init.zeros_(self.road_head.bias)

    @property
    def config(self):
        return self.base.config

    def configuration(self):
        return self.base.configuration()

    def set_scorer_training(self):
        self.base.set_scorer_training()
        self.road_head.train().requires_grad_(True)

    def generate(self, batch):
        return self.base.generate(batch)

    def score_trajectories(self, batch, trajectories):
        result = self.base.score_trajectories(batch, trajectories, return_hidden=True)
        hidden = self.base.heads.scorer_norm(result.pop('coarse_hidden'))
        with torch.autocast(hidden.device.type, enabled=False):
            result['nominal_road_logits'] = self.road_head(hidden.float())
        return result

    def forward(self, batch, selection='scorer'):
        if selection == 'imitation':
            return self.base(batch, selection=selection)
        if selection != 'scorer':
            raise ValueError('unknown trajectory selector')
        outputs = ({'trajectories': batch['candidate_trajectories'].detach()}
                   if 'candidate_trajectories' in batch else self.generate(batch))
        outputs.update(self.score_trajectories(batch, outputs['trajectories']))
        index = outputs['scores'].argmax(-1)
        outputs['selected_index'] = index
        outputs['trajectory'] = outputs['trajectories'][torch.arange(len(index), device=index.device), index]
        return outputs


def nominal_pose_road_loss(outputs, batch, target, valid, scorer_weights, weight=.1,
                          balance='two_group_global_mean'):
    result = scorer_loss(outputs, batch, **scorer_weights)
    logits = outputs['nominal_road_logits'].float()
    raw = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
    if balance == 'two_group_global_mean':
        # Keep abundant fully-drivable poses from hiding the boundary signal.
        # The auxiliary output is not a deployed probability or ranking rule.
        positive, positive_count = masked_mean(raw, valid & (target == 1), return_count=True)
        boundary, boundary_count = masked_mean(raw, valid & (target < 1), return_count=True)
        active = torch.stack((positive_count, boundary_count)).gt(0).to(logits.dtype)
        auxiliary = (torch.stack((positive, boundary))*active).sum()/active.sum().clamp_min(1)
    elif balance == 'mean':
        auxiliary = masked_mean(raw, valid)
    else:
        raise ValueError('unknown nominal-road auxiliary normalization')
    result['loss'] = result['loss'] + weight * auxiliary
    result.update(nominal_road_BCE=auxiliary.detach(),
                  nominal_road_Brier=masked_mean((logits.sigmoid()-target).square(), valid).detach(),
                  nominal_road_valid_poses=int(valid.sum()))
    return result
