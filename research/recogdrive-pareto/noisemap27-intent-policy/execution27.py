"""Optional execution residual for autonomous D0-200 decisions.

Use the same PYTHONPATH as table.load("D0") and solo.solve. Train with
AdamW(adapter.parameters(), ...) on denoise_loss(...). The target is a raw
[B,8,3] trajectory. D0 still samples the DDPM timestep and noise internally.
For one autonomous rollout, use the original noise stream, e.g.

    x = curve.read(row, token)
    tokens = x["last_hidden_state"]
    state = torch.cat((x["history_trajectory"].flatten(1),
                       x["status_feature"], x["high_command_one_hot"]), dim=1)
    z = torch.tensor([choice], device=tokens.device, dtype=torch.long)
    with torch.inference_mode(), adapted(agent, adapter.eval(), tokens, state, z):
        p = solo.solve(agent, x, eps, choice)

eps is [6,1,8,3]. For the paired control, or for ANY ordinary forced request,
call solo.solve directly outside this context. Use one agent per worker,
as in the original sampler. No sampling steps or intent weights are replaced.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import math

import torch
from torch import nn


def _check_input(tokens, state):
    if (tokens.ndim != 3 or not tokens.shape[0] or not tokens.shape[1]
            or tokens.shape[2] != 1536 or state.shape != (tokens.shape[0], 24)
            or tokens.device != state.device or not tokens.is_floating_point()
            or not state.is_floating_point()):
        raise ValueError("expected unpadded VLM tokens [B,L,1536] and state [B,24]")


def features(tokens, state):
    """Match curve.read. records.Frames already reordered small.dat for us."""
    _check_input(tokens, state)
    state = state.detach().float()
    return dict(last_hidden_state=tokens.detach().float(),
                history_trajectory=state[:, :12].reshape(-1, 4, 3),
                status_feature=state[:, 12:20],
                high_command_one_hot=state[:, 20:],
                valid_len=torch.full((len(state),), tokens.size(1),
                                     device=state.device, dtype=torch.long))


class Adapter(nn.Module):
    """Bound each added coordinate. max_abs=0.02 is an ablation choice.

    Optional quality is a desired level in [0,1] fixed before sampling.
    Never pass the realized PDMS of a deployment candidate.
    """
    def __init__(self, max_abs=0.02):
        super().__init__()
        if not math.isfinite(max_abs) or max_abs <= 0:
            raise ValueError("invalid residual bound")
        self.register_buffer("limit", torch.tensor(float(max_abs)))
        self.scene = nn.Sequential(nn.LayerNorm(1536), nn.Linear(1536, 128), nn.SiLU())
        self.ego = nn.Sequential(nn.Linear(24, 48), nn.SiLU())
        self.intent = nn.Embedding(8, 32)
        self.fuse = nn.Sequential(nn.Linear(128 + 48 + 32 + 2, 192), nn.SiLU())
        self.out = nn.Linear(192, 384)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, tokens, state, z, quality=None):
        _check_input(tokens, state)
        if (z.shape != (len(state),) or z.dtype != torch.long or z.device != state.device
                or not ((z >= 0) & (z < 8)).all()):
            raise ValueError("D0 requested intent must be LongTensor [B] in 0..7")
        q = state.new_zeros((len(state), 2), dtype=torch.float32)
        if quality is not None:
            if (quality.shape != z.shape or quality.device != z.device
                    or not ((quality >= 0) & (quality <= 1)).all()):
                raise ValueError("desired quality must be [B] in [0,1]")
            q[:, 0], q[:, 1] = quality.detach(), 1
        pooled = tokens.detach().mean(dim=1, dtype=torch.float32)
        hidden = torch.cat((self.scene(pooled), self.ego(state.detach().float()),
                            self.intent(z), q), dim=1)
        return self.limit * self.out(self.fuse(hidden)).tanh()


_current = ContextVar("active_execution27", default=None)


@contextmanager
def adapted(agent, adapter, tokens, state, z, quality=None):
    """Add one residual after D0's existing intent hook at every denoising step."""
    import intent_model

    if _current.get() is not None:
        raise RuntimeError("nested execution adapter")
    enc = agent.action_head.model.timestep_encoder
    if not hasattr(enc, "intent") or enc.intent.weight.shape != (9, 384):
        raise ValueError("expected intent_model.attach D0")
    delta = adapter(tokens, state, z, quality)
    scope = object()

    def inject(module, args, output):
        if _current.get() is not scope:
            return output
        active = intent_model.ACTIVE.get()
        # solo.solve nests its own request with an equivalent fresh tensor.
        if (active is None or not torch.is_tensor(active[0])
                or (active[0] is not z and not torch.equal(active[0], z))):
            raise ValueError("sampler request differs from adapter intent")
        if output.shape != delta.shape:
            raise ValueError("D0 timestep batch differs from adapter batch")
        return output + delta.to(dtype=output.dtype)

    key = _current.set(scope)
    try:
        with intent_model.request(z), enc.register_forward_hook(inject):
            yield
    finally:
        _current.reset(key)


def denoise_loss(agent, adapter, tokens, state, z, trajectory, quality=None):
    """Keep D0 frozen in eval mode. Only the residual has a gradient path."""
    if trajectory.shape != (len(state), 8, 3) or not torch.isfinite(trajectory).all():
        raise ValueError("expected finite raw teacher [B,8,3]")
    if not torch.is_grad_enabled():
        raise RuntimeError("adapter training requires autograd")
    agent.eval().requires_grad_(False)
    x = features(tokens, state)
    with adapted(agent, adapter, tokens, state, z, quality):
        result = agent(x, targets={"trajectory": trajectory.detach().float()})
    loss = result["diffusion_loss"]
    if loss.ndim != 0 or not loss.requires_grad:
        raise RuntimeError("missing gradient through frozen D0 diffusion head")
    return loss
