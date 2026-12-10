"""Jointly learn nonzero probability and conditional PDMS on native proposals."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .losses import masked_mean, scorer_loss


SCHEMA = 'qwendrive64_zero_inflated_scorer_inference_v1'


class ZeroInflatedScorerHeads(nn.Module):
    def __init__(self, base, initial_nonzero_probability=.99):
        super().__init__()
        self.base = base
        self.nonzero_head = nn.Linear(base.config.hidden_dim, 1)
        nn.init.zeros_(self.nonzero_head.weight)
        nn.init.constant_(self.nonzero_head.bias,
                          math.log(initial_nonzero_probability/(1-initial_nonzero_probability)))

    @property
    def config(self):
        return self.base.config

    def configuration(self):
        return self.base.configuration()

    def set_scorer_training(self):
        self.base.set_scorer_training()
        self.base.local_gate.requires_grad_(True)
        self.nonzero_head.train().requires_grad_(True)

    def generate(self, batch):
        return self.base.generate(batch)

    def score_trajectories(self, batch, trajectories):
        coarse = self.base.score_trajectories(batch, trajectories, return_hidden=True)
        hidden = self.base.heads.scorer_norm(coarse.pop('coarse_hidden'))
        with torch.autocast(hidden.device.type, enabled=False):
            nonzero_logits = self.nonzero_head(hidden.float()).squeeze(-1)
            conditional_logits = coarse['score_logits'].float()
            conditional_scores = conditional_logits.sigmoid()
            probability = nonzero_logits.sigmoid()
            expected = probability*conditional_scores
            # logit(sigmoid(a)*sigmoid(b)), including saturated probabilities.
            expected_logits = nonzero_logits+conditional_logits-torch.logsumexp(
                torch.stack((torch.zeros_like(nonzero_logits), nonzero_logits, conditional_logits)), dim=0)
        return dict(coarse, scores=expected, score_logits=expected_logits,
                    nonzero_logits=nonzero_logits, nonzero_probability=probability,
                    conditional_logits=conditional_logits, conditional_scores=conditional_scores)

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


def zero_inflated_loss(outputs, batch, scorer_weights, nonzero_weight=.1, conditional_weight=1.):
    result = scorer_loss(outputs, batch, **scorer_weights)
    valid = batch['score_mask'].bool()
    truth = torch.where(valid, batch['official_total'].float(), torch.zeros_like(outputs['scores']))
    positive = truth > 0
    gate = masked_mean(F.binary_cross_entropy_with_logits(
        outputs['nonzero_logits'].float(), positive.float(), reduction='none'), valid)
    conditional = masked_mean(F.smooth_l1_loss(
        outputs['conditional_scores'].float(), truth, reduction='none'), valid & positive)
    result['loss'] = result['loss']+nonzero_weight*gate+conditional_weight*conditional
    result.update(nonzero_BCE=gate.detach(), conditional_total=conditional.detach())
    return result
