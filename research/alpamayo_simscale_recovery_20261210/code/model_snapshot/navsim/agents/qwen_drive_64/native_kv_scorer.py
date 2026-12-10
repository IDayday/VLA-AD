"""Frozen-generator scorer controls for actual native VLM scene attention."""
import torch
from torch import nn

from .native_kv_mot import NativeKVJointBlock


SCHEMA = 'direct64_native_kv_scorer_inference_v1'
MODES = ('base', 'zero_scene', 'native_scene')


class NativeKVScorer(nn.Module):
    def __init__(self, base, config, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError('Unknown native scorer control')
        self.base, self.kv_config, self.mode = base, config, mode
        self.blocks = nn.ModuleList([NativeKVJointBlock(config) for _ in config.source_layers])
        # Each new block initially preserves the trained candidate features.
        for block in self.blocks:
            nn.init.zeros_(block.out.weight)
            nn.init.zeros_(block.ff[-1].weight)
            nn.init.zeros_(block.ff[-1].bias)
        self.set_scorer_training()

    @property
    def config(self):
        return self.base.config

    def configuration(self):
        return self.base.configuration()

    def set_scorer_training(self):
        self.base.set_scorer_training()
        self.blocks.train().requires_grad_(self.mode != 'base')

    def generate(self, batch):
        return self.base.generate(batch)

    def score_trajectories(self, batch, trajectories, return_hidden=False):
        result = self.base.score_trajectories(batch, trajectories, return_hidden=True)
        hidden = result.pop('coarse_hidden')
        if self.mode != 'base':
            mask = batch['native_prefix_mask']
            if self.mode == 'zero_scene':
                mask = torch.zeros_like(mask)
            for block, (key, value) in zip(self.blocks, batch['native_kv']):
                if self.mode == 'zero_scene':
                    key, value = torch.zeros_like(key), torch.zeros_like(value)
                hidden = block(hidden, key, value, mask,
                               batch['action_rope_cos'], batch['action_rope_sin'])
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
            raise ValueError('Unknown trajectory selection')
        output = ({'trajectories': batch['candidate_trajectories'].detach()}
                  if 'candidate_trajectories' in batch else self.generate(batch))
        output.update(self.score_trajectories(batch, output['trajectories']))
        index = output['scores'].argmax(-1)
        output['selected_index'] = index
        output['trajectory'] = output['trajectories'][torch.arange(len(index), device=index.device), index]
        return output
