"""Shared per-scene context and explicit dynamic intent for the deterministic no-grad graph."""
import contextlib
from unittest.mock import patch
import torch
from torch.nn import functional as F
from torch.distributions import Normal
from intent_model import ACTIVE, request
from navsim.agents.recogdrive.blocks.rope import rotate_half


def cross(
    att,
    hidden_states,
    encoder_hidden_states=None,
    attention_mask=None,
    rotary_embedder=None,
):
    assert attention_mask is None and rotary_embedder is not None
    x, ctx = hidden_states, encoder_hidden_states
    n, t, _ = x.shape
    b = len(ctx)
    h, d = att.num_heads, att.head_dim
    assert n % b == 0 and t == 8 and (not att.training or att.to_out[1].p == 0)
    q = att.q_norm(att.to_q(x).view(n, t, h, d).transpose(1, 2))
    k = att.k_norm(att.to_k(ctx).view(b, -1, h, d).transpose(1, 2))
    v = att.to_v(ctx).view(b, -1, h, d).transpose(1, 2)
    cos, sin = rotary_embedder(x, torch.arange(t, device=x.device)[None])
    q = q * cos + rotate_half(q) * sin
    q = q.transpose(1, 2).reshape(b, -1, h, d).transpose(1, 2)
    result = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
    return att.to_out(result.transpose(1, 2).reshape(n, t, h * d))


def fixed_rope(obj, x, position_ids):
    t = x.shape[1]
    assert (
        position_ids.shape == (1, t)
        and t <= obj.max_seq_len_cached
        and x.device == obj.cos_cached.device
    )
    return obj.cos_cached[:, :, :t, :].to(x.dtype), obj.sin_cached[:, :, :t, :].to(
        x.dtype
    )


def transform(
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
    c = model.timestep_encoder(timesteps) + conditioning_features.contiguous()
    for i, b in enumerate(model.transformer_blocks):
        x = b(
            x,
            conditioning=c,
            encoder_hidden_states=None if i % 2 == 0 else enc,
            cot_condition_tokens=None,
            rotary_embedder=model.rotary_embedder,
        )
    return model.final_layer(x, c)


def bind(z):
    return request(z) if z is not None else contextlib.nullcontext()


class Replay:
    def __init__(self, model):
        self.model = model
        self.call = model.forward
        self.cache = {}
        self.used = 0

    def __call__(self, *args, **kwargs):
        if torch.is_grad_enabled() or args:
            return self.call(*args, **kwargs)
        q = ACTIVE.get()
        z = None if q is None else q[0]
        fields = {**kwargs, "z": z}
        key = (
            self.model.training,
            tuple(
                (k, None if v is None else (v.shape, v.dtype, v.stride()))
                for k, v in fields.items()
            ),
        )
        if key not in self.cache:
            raw = self.call(**kwargs)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                static = {
                    k: v.clone() if v is not None else None for k, v in fields.items()
                }
                values = {k: static[k] for k in kwargs}
                with bind(static["z"]):
                    for _ in range(2):
                        transform(self.model, **values)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=stream):
                        out = transform(self.model, **values)
            torch.cuda.current_stream().wait_stream(stream)
            g.replay()
            torch.testing.assert_close(out, raw, rtol=2e-5, atol=1e-5)
            self.cache[key] = (static, g, out)
        static, g, out = self.cache[key]
        for k, v in fields.items():
            if v is not None:
                static[k].copy_(v)
        g.replay()
        self.used += 1
        return out.clone()


@contextlib.contextmanager
def optimize(head, graph):
    assert not any(
        x.training and x.p > 0
        for x in head.modules()
        if isinstance(x, torch.nn.Dropout)
    )
    caches = []
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch.object(type(head.model.rotary_embedder), "forward", fixed_rope)
        )
        for m in [head, head.old_policy]:
            assert (
                len(m.model.transformer_blocks) == 16 and m.model.interleave_attention
            )
            assert (
                m.eta.__class__.__name__ == "EtaFixed"
                and not m.eta.eta_logit.requires_grad
            )
            assert m.eta(torch.zeros(2, 1, device=m.device)).eq(1).all()
            for b in m.model.transformer_blocks[1::2]:
                stack.enter_context(
                    patch.object(b.attn, "forward", cross.__get__(b.attn))
                )
            if graph:
                replay = Replay(m.model)
                stack.enter_context(patch.object(m.model, "forward", replay))
                caches.append(replay)
        yield caches


def context(m, x):
    assert m.config.sampling_method == "ddim" and len(m.ddim_t) == 5
    assert not any(
        (
            m.config.use_last_rd,
            m.config.use_last_vla,
            m.config.use_two_expert_slots,
            m.config.use_expert_features,
        )
    )
    c = m._prepare_dit_context(
        x["last_hidden_state"], None, training=m.training, allow_target_tokens=False
    )
    return (
        c["context_tokens"],
        m.his_traj_encoder(x["history_trajectory"].flatten(1).unsqueeze(1)).repeat(
            1, 8, 1
        ),
        m.ego_status_encoder(x["status_feature"]),
        c["context_mean"],
    )


def expanded(ctx, reps):
    return (ctx[0], *[x.repeat_interleave(reps, 0) for x in ctx[1:]])


def apply(m, c, x, t, k):
    mean, lv, _ = m.p_mean_variance(x, t, k, *c[:3], False, context_mean=c[3])
    return mean, (lv * 0.5).exp()


@torch.no_grad()
def sample(m, x, z, eps, deploy=False):
    b, g, st, h, d = eps.shape
    assert (st, h, d) == (6, 8, 3) and b == len(x["last_hidden_state"])
    c = expanded(context(m, x), g)
    v = eps[:, :, 0].reshape(b * g, 8, 3)
    floor = (
        m.eval_min_sampling_denoising_std if deploy else m.min_sampling_denoising_std
    )
    bound = m.eval_randn_clip_value if deploy else m.randn_clip_value
    frames = [v]
    with bind(z.repeat_interleave(g) if z is not None else None):
        for k in range(5):
            t = m.ddim_t[k].expand(b * g).contiguous()
            seq = torch.full_like(t, k)
            mean, sigma = apply(m, c, v, t, seq)
            noise = eps[:, :, 1 + k].reshape_as(v).clamp(-bound, bound)
            v = mean + sigma.clamp_min(floor) * noise
            if k == 4:
                v = v.clamp(-m.final_action_clip_value, m.final_action_clip_value)
            frames.append(v)
    return torch.stack(frames, 1).view(b, g, 6, h, d), m.denorm_odo(v).view(b, g, h, d)


def distribution(m, x, z, chain):
    b, g, k, h, d = chain.shape
    assert (k, h, d) == (6, 8, 3)
    c = expanded(context(m, x), 5 * g)
    t = m.ddim_t.repeat(b * g)
    seq = torch.arange(5, device=t.device).repeat(b * g)
    with bind(z.repeat_interleave(g * 5) if z is not None else None):
        mu, sigma = apply(m, c, chain[:, :, :-1].reshape(-1, h, d), t, seq)
    return Normal(mu, sigma.clamp_min(m.min_logprob_denoising_std), validate_args=False)
