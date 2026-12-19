"""Share the visual context over the queries of a single scene."""

import sys, time, json, os, contextlib
from pathlib import Path

HOME = Path(__file__).resolve().parent
ROOT = HOME.parent
sys.path[:0] = [str(ROOT / "whole15"), str(ROOT / "graphs15"), str(ROOT / "perf15")]
from model import *

from replay15 import simple

from navsim.agents.recogdrive.blocks.rope import rotate_half
from unittest.mock import patch
from torch.nn import functional as F


def cross(
    module,
    hidden_states,
    encoder_hidden_states=None,
    attention_mask=None,
    rotary_embedder=None,
):
    assert attention_mask is None and rotary_embedder is not None
    x, ctx = hidden_states, encoder_hidden_states
    n, t, _ = x.shape
    b = len(ctx)
    h, d = module.num_heads, module.head_dim
    assert n % b == 0 and t == 8 and (not module.training or module.to_out[1].p == 0)
    q = module.q_norm(module.to_q(x).view(n, t, h, d).transpose(1, 2))
    k = module.k_norm(module.to_k(ctx).view(b, -1, h, d).transpose(1, 2))
    v = module.to_v(ctx).view(b, -1, h, d).transpose(1, 2)
    cos, sin = rotary_embedder(x, torch.arange(t, device=x.device)[None])
    q = q * cos + rotate_half(q) * sin
    q = q.transpose(1, 2).reshape(b, -1, h, d).transpose(1, 2)
    y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
    return module.to_out(y.transpose(1, 2).reshape(n, t, h * d))


@contextlib.contextmanager
def share(m):
    assert m.model.interleave_attention and len(m.model.transformer_blocks) == 16
    with contextlib.ExitStack() as stack:
        for block in m.model.transformer_blocks[1::2]:
            att = block.attn
            stack.enter_context(patch.object(att, "forward", cross.__get__(att)))
        yield


def call(m, ctx, x, ts, idx, det=False):
    b = len(ctx[0])
    g = len(x) // b
    rep = lambda z: z.repeat_interleave(g, 0)
    y, lv, _ = m.p_mean_variance(
        x, ts, idx, ctx[0], rep(ctx[1]), rep(ctx[2]), det, context_mean=rep(ctx[3])
    )
    return y, lv
