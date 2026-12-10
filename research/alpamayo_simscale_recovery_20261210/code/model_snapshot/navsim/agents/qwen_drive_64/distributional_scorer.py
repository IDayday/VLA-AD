"""A residual PDMS distribution, supervised by the existing scalar labels."""
import torch
from torch import nn
from torch.nn import functional as F

from .losses import masked_mean, scorer_loss


SCHEMA = 'qwendrive64_distributional_scorer_inference_v1'


class DistributionalScorerHeads(nn.Module):
    def __init__(self, base, bins=21, prior_sigma=.1):
        super().__init__()
        if bins < 3 or prior_sigma <= 0:
            raise ValueError('PDMS distribution needs at least3 bins and apositive prior width')
        self.base = base
        self.prior_sigma = float(prior_sigma)
        self.distribution_head = nn.Linear(base.config.hidden_dim, bins)
        nn.init.zeros_(self.distribution_head.weight)
        nn.init.zeros_(self.distribution_head.bias)
        self.register_buffer('score_centers', torch.linspace(0., 1., bins))

    @property
    def config(self):
        return self.base.config

    def configuration(self):
        return self.base.configuration()

    def set_scorer_training(self):
        self.base.set_scorer_training()
        self.distribution_head.train().requires_grad_(True)

    def generate(self, batch):
        return self.base.generate(batch)

    def score_trajectories(self, batch, trajectories):
        result = self.base.score_trajectories(batch, trajectories, return_hidden=True)
        hidden = self.base.heads.scorer_norm(result.pop('coarse_hidden'))
        with torch.autocast(hidden.device.type, enabled=False):
            prior = -.5*((self.score_centers-result['scores'].float()[..., None])/self.prior_sigma).square()
            logits = prior+self.distribution_head(hidden.float())
            scores = (logits.softmax(-1)*self.score_centers).sum(-1)
        result.update(scores=scores, score_logits=torch.logit(scores.clamp(1e-6, 1-1e-6)),
                      distribution_logits=logits)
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


def distributional_scorer_loss(outputs, batch, scorer_weights, weight=.1):
    result = scorer_loss(outputs, batch, **scorer_weights)
    logits = outputs['distribution_logits'].float()
    valid = batch['score_mask'].bool()
    truth = torch.where(valid, batch['official_total'].float(), 0.).clamp(0., 1.)
    position = truth*(logits.shape[-1]-1)
    lower = position.floor().long()
    upper = (lower+1).clamp(max=logits.shape[-1]-1)
    fraction = position-lower
    log_probability = F.log_softmax(logits, dim=-1)
    low = log_probability.gather(-1, lower[..., None]).squeeze(-1)
    high = log_probability.gather(-1, upper[..., None]).squeeze(-1)
    cross_entropy = masked_mean(-((1-fraction)*low+fraction*high), valid)
    result['loss'] = result['loss']+weight*cross_entropy
    with torch.no_grad():
        probabilities = log_probability.exp()
        entropy = masked_mean(-(probabilities*log_probability).sum(-1), valid)
        zero_mass = masked_mean(probabilities[..., 0], valid)
    result.update(distribution_CE=cross_entropy.detach(),
                  distribution_entropy=entropy.detach(),
                  distribution_zero_bin_probability=zero_mass.detach())
    return result
