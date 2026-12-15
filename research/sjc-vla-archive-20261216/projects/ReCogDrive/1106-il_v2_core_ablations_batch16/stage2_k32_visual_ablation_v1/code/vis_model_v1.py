"""Only the scoring branch changes; original G/A/library are never loaded here."""
from vis_common_v1 import *
import math
import torch


def pool_raw(raw):
    """Exact same fixed spatial rule for offline packing and live reuse."""
    if raw.dtype == torch.uint16:
        raw = raw.view(torch.bfloat16)
    assert tuple(raw.shape) == (9, 1024, 1024)
    cells = raw.float().reshape(9, 8, 4, 8, 4, 1024)
    # Fixed addition order makes CPU-packed and online GPU pooling agree;
    # avoid device-dependent parallel reductions at BF16 rounding boundaries.
    x = cells[:, :, 0, :, 0, :].clone()
    for y in range(4):
        for z in range(4):
            if y or z:
                x = x + cells[:, :, y, :, z, :]
    x = x * (1/16)
    return x.reshape(576, 1024).to(torch.bfloat16).contiguous()


class SceneAdapter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = torch.nn.LayerNorm(1024)
        self.projection = torch.nn.Linear(1024, 256)
        self.tile_position = torch.nn.Parameter(torch.randn(9, 1, 256) * .02)
        self.grid_position = torch.nn.Parameter(torch.randn(1, 64, 256) * .02)
        self.query = torch.nn.Parameter(torch.randn(1, 16, 256) * .02)
        self.attention = torch.nn.MultiheadAttention(256, 8, dropout=0., batch_first=True)
        self.output_norm = torch.nn.LayerNorm(256)
        self.ffn = torch.nn.Sequential(torch.nn.Linear(256, 512), torch.nn.GELU(), torch.nn.Linear(512, 256))
        self.ffn_norm = torch.nn.LayerNorm(256)

    def forward(self, raw):
        assert raw.shape[1:] == (576, 1024)
        h = self.projection(self.norm(raw.float())).reshape(-1, 9, 64, 256)
        h = (h + self.tile_position + self.grid_position).flatten(1, 2)
        q = self.query.expand(len(raw), -1, -1)
        x = self.output_norm(q + self.attention(q, h, h, need_weights=False)[0])
        return self.ffn_norm(x + self.ffn(x))


def proxy(logits):
    nc, dac, ttc, ep, ddc, hc = torch.nn.functional.logsigmoid(logits).unbind(-1)
    weighted = torch.logsumexp(torch.stack([ttc + math.log(14.), ep + math.log(15.), hc + math.log(2.)], -1), -1) - math.log(31.)
    return 10. * nc + 13. * dac + 6. * ddc + weighted


class Joint(torch.nn.Module):
    def __init__(self, parts, mode):
        super().__init__()
        from b8s2_model_v1 import KEYS
        assert mode in ['NO_DINO', 'REUSE_RCD', 'REF']
        self.keys = KEYS
        self.mode = mode
        self.attention = parts['attention'].requires_grad_(True)
        self.heads = parts['heads'].requires_grad_(True)
        # Initialize only after the native F is fully loaded, preserving its
        # parameter values independently of any additional adapter RNG draws.
        self.adapter = SceneAdapter() if mode == 'REUSE_RCD' else None

    def scene(self, query, scene=None):
        if self.mode == 'NO_DINO':
            return query.new_zeros((len(query), 16, 256))
        if self.mode == 'REUSE_RCD':
            return self.adapter(scene)
        return scene

    def forward(self, query, ego, scene=None):
        memory = self.scene(query, scene)
        h = self.attention(query, memory) + ego
        logits = torch.stack([self.heads[key](h).squeeze(-1) for key in self.keys], -1)
        return logits, proxy(logits)

    def optimizer_groups(self, cfg):
        groups = [dict(params=list(self.attention.parameters()), lr=cfg['attention_lr'], ratio=1/3),
                  dict(params=list(self.heads.parameters()), lr=cfg['heads_lr'], ratio=1.)]
        if self.adapter is not None:
            groups.append(dict(params=list(self.adapter.parameters()), lr=cfg['adapter_lr'], ratio=1/3))
        return groups
