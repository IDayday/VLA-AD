"""One parallel direct64 action expert reading frozen native VLM attention memory."""
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from navsim.agents.qwen_drive_64.model import wrap_angle


@dataclass
class NativeKVConfig:
    source_layers: tuple
    num_heads: int
    num_kv_heads: int
    head_dim: int
    hidden_dim: int = 512
    ff_dim: int = 1024
    dropout: float = .1
    qk_rms_norm: bool = False
    rms_norm_eps: float = 1e-6


def config_for_backbone(family):
    if family == 'qwen_drive':
        return NativeKVConfig((7, 19, 31), 8, 4, 256, qk_rms_norm=True)
    if family == 'alpamayo2_edge':
        return NativeKVConfig((6, 17, 27), 16, 8, 128)
    raise ValueError('Unknown driving backbone')


class RMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, value):
        dtype = value.dtype
        value = value.float()
        return (value*torch.rsqrt(value.square().mean(-1, keepdim=True)+self.eps)*self.weight).to(dtype)


def rotate(value, cos, sin):
    # Native Qwen uses partial RoPE; Cosmos uses the complete head dimension.
    width = cos.shape[-1]
    part, remainder = value[..., :width], value[..., width:]
    first, second = part.chunk(2, -1)
    rotated = part*cos[:, None]+torch.cat([-second, first], -1)*sin[:, None]
    return torch.cat([rotated, remainder], -1)


class NativeKVJointBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.norm = nn.LayerNorm(config.hidden_dim)
        self.q = nn.Linear(config.hidden_dim, config.num_heads*config.head_dim, bias=False)
        self.k = nn.Linear(config.hidden_dim, config.num_kv_heads*config.head_dim, bias=False)
        self.v = nn.Linear(config.hidden_dim, config.num_kv_heads*config.head_dim, bias=False)
        self.out = nn.Linear(config.num_heads*config.head_dim, config.hidden_dim, bias=False)
        self.q_norm = RMSNorm(config.head_dim, config.rms_norm_eps) if config.qk_rms_norm else nn.Identity()
        self.k_norm = RMSNorm(config.head_dim, config.rms_norm_eps) if config.qk_rms_norm else nn.Identity()
        self.norm_ff = nn.LayerNorm(config.hidden_dim)
        self.ff = nn.Sequential(nn.Linear(config.hidden_dim, config.ff_dim), nn.GELU(),
                                nn.Dropout(config.dropout), nn.Linear(config.ff_dim, config.hidden_dim))
        self.drop = nn.Dropout(config.dropout)

    def forward(self, hidden, scene_key, scene_value, mask, cos, sin):
        batch, length, _ = hidden.shape
        c = self.config
        value = self.norm(hidden)
        q = self.q_norm(self.q(value).view(batch, length, c.num_heads, c.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k(value).view(batch, length, c.num_kv_heads, c.head_dim)).transpose(1, 2)
        v = self.v(value).view(batch, length, c.num_kv_heads, c.head_dim).transpose(1, 2)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        keys = torch.cat([scene_key, k], dim=2)
        values = torch.cat([scene_value, v], dim=2)
        allowed = torch.cat([mask, mask.new_ones((batch, length))], dim=1)[:, None, None]
        attended = F.scaled_dot_product_attention(q, keys, values, attn_mask=allowed,
            dropout_p=c.dropout if self.training else 0., is_causal=False,
            enable_gqa=c.num_heads != c.num_kv_heads)
        hidden = hidden+self.drop(self.out(attended.transpose(1, 2).reshape(batch, length, -1)))
        return hidden+self.drop(self.ff(self.norm_ff(hidden)))


class NativeKVDirect64(nn.Module):
    """Reuse the direct output/scorer; replace G's interaction with layerwise MoT."""
    def __init__(self, base, config):
        super().__init__()
        self.base = base
        self.kv_config = config
        if base.config.hidden_dim != config.hidden_dim:
            raise ValueError('Direct queries and motion expert must use the same hidden width')
        self.blocks = nn.ModuleList([NativeKVJointBlock(config) for _ in config.source_layers])
        self.norm = nn.LayerNorm(config.hidden_dim)
        # These unused Query modules remain available for an explicit control;
        # they receive neither forward calls nor optimizer updates in MoT.
        self.base.heads.generator.requires_grad_(False)
        self.base.heads.generator_scene.requires_grad_(False)

    @property
    def config(self):
        return self.base.config

    def configuration(self):
        return self.base.configuration()

    def interaction_configuration(self):
        return asdict(self.kv_config)

    def generate(self, batch):
        heads = self.base.heads
        features = torch.cat([heads.anchors[..., :2]/50., heads.anchors[..., 2:3].sin(),
                              heads.anchors[..., 2:3].cos()], -1)
        hidden = heads.queries.weight+heads.anchor_encoder(features.flatten(-2))
        hidden = hidden[None]+heads.generator_ego(batch['ego'])[:, None]
        for block, (key, value) in zip(self.blocks, batch['native_kv']):
            hidden = block(hidden, key, value, batch['native_prefix_mask'],
                           batch['action_rope_cos'], batch['action_rope_sin'])
        hidden = self.norm(hidden)
        if self.base.generator_visual_fusion:
            hidden = self.base._generator_visual_update(hidden, batch)
        raw = heads.residual(hidden).view(len(hidden), self.config.num_candidates, self.config.num_poses, 3)
        residual = raw if self.config.residual_activation == 'linear' else raw.tanh()
        trajectories = heads.anchors[None]+residual*heads.residual_scales
        trajectories = torch.cat([trajectories[..., :2], wrap_angle(trajectories[..., 2:3])], -1)
        return dict(trajectories=trajectories, imitation_logits=heads.imitation(hidden).squeeze(-1),
                    residual_normalized_abs_mean=residual.detach().abs().mean())

    def forward(self, batch, selection='scorer'):
        output = self.generate(batch)
        if selection == 'scorer':
            output.update(self.base.score_trajectories(batch, output['trajectories']))
            index = output['scores'].argmax(-1)
        elif selection == 'imitation':
            index = output['imitation_logits'].argmax(-1)
        else:
            raise ValueError('Unknown trajectory selector')
        output['selected_index'] = index
        output['trajectory'] = output['trajectories'][torch.arange(len(index), device=index.device), index]
        return output
