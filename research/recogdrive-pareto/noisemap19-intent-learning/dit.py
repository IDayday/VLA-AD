"""Frozen ReCogDrive C2. Run one planner per process, in eval mode.

ctx = dict(vl_features=h, action_input=a) with full cached tokens and BatchFeature.
One-hot maneuver or an all-zero null code. No target trajectory enters sample().
"""

from contextlib import contextmanager
from operator import index
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F


class Adapter(nn.Module):
    """Add a small residual to the input of the existing DiT AdaLN path."""

    def __init__(self, model):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 64), nn.SiLU(), nn.Linear(64, model.config.input_embedding_dim)
        )
        # Keep the first map live. Zeroing both maps blocks learning.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.to(device=model.ddpm_alphas_cumprod.device, dtype=torch.float32)

    def forward(self, z):
        return self.net(z.float())


def _inputs(model, ctx, z):
    if model.training or model.config.sampling_method != "ddim":
        raise ValueError("Expected a frozen C2 DDIM planner in eval mode")
    if any(getattr(model.config, k, False) for k in (
        "use_last_vla", "use_last_rd", "use_two_expert_slots", "use_expert_features",
        "last_vla_use_residual_diffusion",
    )):
        raise ValueError("This experiment uses plain C2 without other condition branches")
    if isinstance(ctx, tuple):
        from transformers.feature_extraction_utils import BatchFeature
        h, history, status = ctx
        a = BatchFeature(data={"his_traj": history, "status_feature": status})
    else:
        h, a = ctx["vl_features"], ctx["action_input"]
    n = h.shape[0]
    z = torch.as_tensor(z, device=h.device, dtype=torch.float32)
    if (h.ndim != 3 or not n or z.shape != (n, 8)
            or len(a.his_traj) != n or len(a.status_feature) != n):
        raise ValueError("Expected full [N,L,D] tokens and one [N,8] code per row")
    return h, a, z


@contextmanager
def _condition(model, adapter, z):
    if adapter is None:  # Unmodified frozen baseline on the same tape.
        yield
        return
    delta = adapter(z)
    calls = 0

    def inject(module, args, out):
        nonlocal calls
        calls += 1
        if out.shape != delta.shape:
            raise ValueError((out.shape, delta.shape))
        return out + delta.to(out)

    handle = model.ego_status_encoder.register_forward_hook(inject)
    try:
        yield
        if calls != 1:
            raise RuntimeError(f"Expected one ego encoding, observed {calls}")
    finally:
        handle.remove()


def _draw(seed, n, steps, num_times=None):
    """Local CPU generators. A vector of keys makes rows independent of batching."""
    def draw(key, count):
        g = torch.Generator(device="cpu").manual_seed(index(key))
        e = torch.randn((count, steps, 8, 3), generator=g, device="cpu", dtype=torch.float32)
        t = None if num_times is None else torch.randint(num_times, (count,), generator=g, device="cpu")
        return e, t

    try:
        key = index(seed)
    except TypeError:
        if len(seed) != n:
            raise ValueError(f"Expected one scalar key or {n} row keys")
        draws = [draw(key, 1) for key in seed]
        times = None if num_times is None else torch.cat([t for _, t in draws])
        return torch.cat([e for e, _ in draws]), times
    return draw(key, n)


def _shape(eps, code):
    _, loc, std = code
    m, s = [torch.as_tensor(a, device=eps.device, dtype=eps.dtype) for a in (loc, std)]
    if m.shape != eps.shape or s.shape != eps.shape:
        raise ValueError("Expected one source per trajectory")
    return m + s * eps


def loss(model, adapter, ctx, p, code, seed):
    """Use the same source law in noising and as the epsilon target."""
    h, a, z = _inputs(model, ctx, code[0])
    x0 = model.norm_odo(torch.as_tensor(p, device=h.device, dtype=torch.float32))
    if x0.shape != (len(z), 8, 3):
        raise ValueError("Training targets must be physical plans")
    raw, t = _draw(seed, len(z), 1, model.ddpm_num_train_timesteps)
    t = t.to(h.device)
    e = _shape(raw[:, 0].to(x0), code)
    xt = (model.extract(model.ddpm_sqrt_alphas_cumprod, t, x0.shape) * x0
          + model.extract(model.ddpm_sqrt_one_minus_alphas_cumprod, t, x0.shape) * e)
    dc = model._prepare_dit_context(
        h, a, training=False, noisy_actions=xt, diffusion_timestep=t, allow_target_tokens=False)
    with _condition(model, adapter, z):
        pred = model._denoise_model_output(xt.to(dc["context_tokens"]), t, dc, a).float()
    return F.mse_loss(pred, e)


@torch.no_grad()
def sample(model, adapter, ctx, code, seed):
    """Native stochastic DDIM. seed contains one key per request or a raw tape."""
    h, a, z = _inputs(model, ctx, code[0])
    n, steps = len(z), model.ddim_steps
    tape = seed if torch.is_tensor(seed) else _draw(seed, n, steps + 1)[0]
    if tape.shape != (n, steps + 1, 8, 3):
        raise ValueError("Invalid DDIM tape")
    tape = tape.to(h)
    used = 0

    def innovation(x, *args, **kw):
        nonlocal used
        if args or kw or x.shape != (n, 8, 3) or used >= steps:
            raise RuntimeError("Unexpected random draw in get_action")
        used += 1
        return tape[:, used].to(x).clone()  # get_action clips in place

    init = _shape(tape[:, 0], code)
    with _condition(model, adapter, z), patch.object(torch, "randn_like", innovation):
        out = model.get_action(h, a, init_actions=init, deterministic=False)
    if used != steps or out["pred_traj"].shape != (n, 8, 3):
        raise RuntimeError("C2 sampling path changed")
    return out["pred_traj"]


def smoke(model, ctx, p, neutral, conditional):
    h, a, _ = _inputs(model, ctx, neutral[0])
    if any(q.requires_grad for q in model.parameters()):
        raise ValueError("Expected frozen C2")
    recorded = []

    def capture(fn):
        def record(*args, **kw):
            draw = fn(*args, **kw)
            recorded.append(draw.clone())
            return draw
        return record

    adapter = Adapter(model)
    with torch.no_grad():
        with patch.object(torch, "randn", capture(torch.randn)), \
             patch.object(torch, "randn_like", capture(torch.randn_like)):
            native = model.get_action(h, a, deterministic=False)["pred_traj"]
        tape = torch.stack(recorded, 1)
        before = tape.clone()
        replay = sample(model, adapter, ctx, neutral, tape)
        torch.testing.assert_close(native, replay, atol=1e-5, rtol=1e-6)
        torch.testing.assert_close(tape, before, atol=0, rtol=0)
        first = sample(model, adapter, ctx, conditional, tape)
        second = sample(model, adapter, ctx, conditional, tape)
        torch.testing.assert_close(first, second, atol=1e-5, rtol=1e-6)
    val = loss(model, adapter, ctx, p, conditional, 133)
    grad = torch.autograd.grad(val, adapter.net[-1].weight)[0].norm()
    if not torch.isfinite(grad) or grad.item() <= 0:
        raise RuntimeError("No finite, nonzero gradient reached the intent adapter")
    return dict(draws=len(recorded), replay_max_error=(native - replay).abs().max().item(),
                source_repeat_max_error=(first - second).abs().max().item(),
                epsilon_mse=val.item(), grad_norm=grad.item(),
                parameters=sum(q.numel() for q in adapter.parameters()))
