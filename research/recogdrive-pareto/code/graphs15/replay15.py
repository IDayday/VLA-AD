"""Only replay a deterministic transformer call under no_grad. Leave the RNG and gradient computations in eager mode."""

import torch
from unittest.mock import patch
from contextlib import contextmanager


def make_device_timesteps(n, i, device):
    if torch.is_tensor(i):
        assert i.ndim == 0 and i.dtype == torch.long and i.device == device
        return i.expand(n).clone()
    return torch.full((n,), i, device=device, dtype=torch.long)


@contextmanager
def on_device(m):
    assert type(m.eta) is type(m.old_policy.eta)
    fixed = type(m.eta)
    for actor in (m, m.old_policy):
        e = actor.eta
        assert e.__class__.__name__ == "EtaFixed" and e.eta_logit.shape == (1,)
        assert (
            not e.eta_logit.requires_grad
            and e(torch.zeros(2, 1, device=e.eta_logit.device)).eq(1).all()
        )

    def constant(self, x):
        return torch.ones((len(x), 1), device=x.device, dtype=torch.float32)

    with (
        patch.object(fixed, "__call__", constant),
        patch.object(m, "make_timesteps", make_device_timesteps),
        patch.object(m.old_policy, "make_timesteps", make_device_timesteps),
    ):
        yield


import contextlib


def transformer_only(
    model,
    hidden_states,
    encoder_hidden_states,
    conditioning_features,
    timesteps,
    cot_condition_tokens=None,
):
    assert cot_condition_tokens is None
    x = hidden_states.contiguous()
    enc = encoder_hidden_states.contiguous()
    cond = model.timestep_encoder(timesteps) + conditioning_features.contiguous()
    for i, block in enumerate(model.transformer_blocks):
        x = block(
            x,
            conditioning=cond,
            encoder_hidden_states=None
            if not i % 2 and model.interleave_attention
            else enc,
            cot_condition_tokens=None,
            rotary_embedder=model.rotary_embedder,
        )
    out = model.final_layer(x, cond)
    model.last_cot_condition_delta_norm = out.new_zeros(())
    model.last_cot_branch_zero_init = out.new_ones(())
    return out


class Capture:
    def __init__(self, model):
        self.f = model.forward
        self.graphs = {}

    def __call__(self, *a, **kw):
        if torch.is_grad_enabled() or a or kw["hidden_states"].shape[0] not in (1, 12):
            return self.f(*a, **kw)
        assert all(v is None or torch.is_tensor(v) for v in kw.values())
        key = (
            self.f.__self__.training,
            tuple(
                (k, None if v is None else (v.shape, v.dtype, v.stride()))
                for k, v in kw.items()
            ),
        )
        if key not in self.graphs:
            if len(self.graphs) >= 3:
                return self.f(*a, **kw)
            reference = self.f(**kw)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                data = {k: v.clone() if v is not None else None for k, v in kw.items()}
                for _ in range(2):
                    self.f(**data)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=stream):
                    out = transformer_only(self.f.__self__, **data)
            torch.cuda.current_stream().wait_stream(stream)
            assert torch.is_tensor(out)
            g.replay()
            assert torch.equal(reference, out), "transformer graph changed output"
            self.graphs[key] = (g, data, out)
        g, data, out = self.graphs[key]
        for k, v in kw.items():
            if v is not None:
                data[k].copy_(v)
        g.replay()
        return out.clone()


def fixed_embedding(self, x, position_ids):
    n = x.shape[1]
    assert (
        position_ids.shape == (1, n)
        and n <= self.max_seq_len_cached
        and x.device == self.cos_cached.device
    )
    return self.cos_cached[:, :, :n, :].to(x.dtype), self.sin_cached[:, :, :n, :].to(
        x.dtype
    )


@contextlib.contextmanager
def simple(m):
    # The locked Attention.forward constructs arange(N_q).unsqueeze(0) at each call.
    with (
        on_device(m),
        patch.object(type(m.model.rotary_embedder), "forward", fixed_embedding),
    ):
        yield


@contextlib.contextmanager
def enabled(m, caches):
    assert not any(
        mod.training and mod.p > 0
        for mod in m.modules()
        if isinstance(mod, torch.nn.Dropout)
    )
    with (
        simple(m),
        patch.object(m.model, "forward", caches[0]),
        patch.object(m.old_policy.model, "forward", caches[1]),
    ):
        yield
