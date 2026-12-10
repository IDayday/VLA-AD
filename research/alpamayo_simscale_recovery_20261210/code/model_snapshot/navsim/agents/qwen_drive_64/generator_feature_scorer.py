"""Reuse the already computed driving-query features in the trajectory scorer."""
import torch
from torch import nn


SCHEMA = 'qwendrive64_generator_feature_scorer_inference_v1'
MODES = ('base', 'zero', 'global', 'aligned', 'query_zero', 'query_aligned')


class GeneratorFeatureScorer(nn.Module):
    def __init__(self, base, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError('Unknown generator-feature control')
        self.base, self.mode = base, mode
        width = base.config.hidden_dim
        self.generator_projection = nn.Sequential(nn.LayerNorm(2*width),
            nn.Linear(2*width, width), nn.GELU(), nn.Linear(width, width))
        nn.init.zeros_(self.generator_projection[-1].weight)
        nn.init.zeros_(self.generator_projection[-1].bias)
        self.set_scorer_training()

    @property
    def config(self):
        return self.base.config

    @property
    def heads(self):
        return self.base.heads

    def configuration(self):
        return self.base.configuration()

    def set_scorer_training(self):
        self.base.set_scorer_training()
        self.generator_projection.train().requires_grad_(self.mode != 'base')

    def generate(self, batch):
        return self.base.generate(batch, return_hidden=self.mode != 'base')

    def score_trajectories(self, batch, trajectories, return_hidden=False):
        update = None
        if self.mode != 'base':
            g = batch['generator_hidden'].detach()
            if g.shape[:2] != trajectories.shape[:2]:
                raise ValueError('generator features require aligned native candidate queries')
            global_g = g.mean(1, keepdim=True).expand_as(g)
            features = (torch.zeros_like(torch.cat([g, global_g], -1))
                        if self.mode in ('zero', 'query_zero')
                        else torch.cat([global_g, global_g], -1) if self.mode == 'global'
                        else torch.cat([g, global_g], -1))
            update = self.generator_projection(features)
            self.last_generator_feature_update_rms = update.detach().float().square().mean().sqrt()
        early = self.mode in ('query_zero', 'query_aligned')
        if early:
            # A detached driving-query feature changes what the scorer reads
            # from the observed scene. It never changes G or its coordinates.
            batch = dict(batch, scorer_query_residual=update)
        result = self.base.score_trajectories(batch, trajectories, return_hidden=True)
        hidden = result.pop('coarse_hidden')
        if update is not None and not early:
            hidden = hidden+update
            h = self.base.heads.scorer_norm(hidden)
            if self.config.scorer_head_fp32:
                with torch.autocast(h.device.type, enabled=False):
                    total = self.base.heads.total_head(h.float()).squeeze(-1)
            else:
                total = self.base.heads.total_head(h).squeeze(-1)
            result.update(score_logits=total, scores=total.sigmoid(),
                          component_logits=self.base.heads.component_head(h),
                          risk_logits=self.base.heads.risk_head(h))
        if return_hidden:
            result['coarse_hidden'] = hidden
        return result

    def forward(self, batch, selection='scorer'):
        if selection == 'imitation':
            return self.base(batch, selection=selection)
        if selection != 'scorer':
            raise ValueError('Unknown trajectory selector')
        if 'candidate_trajectories' in batch:
            output = dict(trajectories=batch['candidate_trajectories'].detach())
        else:
            output = self.generate(batch)
            if 'generator_hidden' in output:
                batch = dict(batch, generator_hidden=output.pop('generator_hidden'))
        output.update(self.score_trajectories(batch, output['trajectories']))
        index = output['scores'].argmax(-1)
        output['selected_index'] = index
        output['trajectory'] = output['trajectories'][torch.arange(len(index), device=index.device), index]
        return output
