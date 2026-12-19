"""The C2 planner is frozen. Training and sampling use the identical conditional hook."""
import torch
from torch import nn
from torch.nn import functional as F

import dit


class Conditional(nn.Module):
    def __init__(self, model, scene):
        super().__init__()
        self.shift = dit.Adapter(model)
        self.gate = None
        if scene:
            self.gate = nn.Sequential(nn.Linear(1536 + 20, 64), nn.SiLU(),
                                      nn.Linear(64, 64))
        self.to(device=model.ddim_t.device, dtype=torch.float32)

    def bind(self, ctx):
        if self.gate is None:
            def centered(z):
                return self.shift(z) - self.shift(torch.zeros_like(z))
            return centered
        a = ctx["action_input"]
        x = torch.cat([ctx["vl_features"].float().mean(1), a.his_traj.flatten(1),
                       a.status_feature.flatten(1)], dim=1)
        if x.shape[1] != 1556:
            raise ValueError("Expected pooled observation with 1536 + 12 + 8 fields")
        # Bound the gain. The final projection is bias-free on the difference.
        normed = torch.cat([F.layer_norm(v, (v.shape[1],)) for v in
                            (x[:, :1536], x[:, 1536:1548], x[:, 1548:])], 1)
        gain = 1 + torch.tanh(self.gate(normed))
        first, act, last = self.shift.net

        def gated(z):
            hidden = act(first(z)) - act(first(torch.zeros_like(z)))
            return F.linear(hidden * gain, last.weight)
        return gated


def retention(model, adapter, ctx, plans, labels, eligible, seed):
    """Match the frozen denoiser for the originally successful executed category.

    Same teacher plan, pre-action context, DDIM time and corruption on each side.
    Denominator is all training rows, independent of how many pass the teacher mask.
    """
    h, a = ctx["vl_features"], ctx["action_input"]
    z = F.one_hot(torch.as_tensor(labels, dtype=torch.long, device=h.device), 8).float()
    w = torch.as_tensor(eligible, dtype=torch.float32, device=h.device)
    with torch.no_grad():
        p = torch.as_tensor(plans, device=h.device, dtype=torch.float32)
        x0 = model.norm_odo(p)
        noise, tid = dit._draw(seed, len(z), 1, int(model.ddim_steps))
        t = model.ddim_t[tid.to(h.device)].long()
        xt = (model.extract(model.ddpm_sqrt_alphas_cumprod, t, x0.shape) * x0
              + model.extract(model.ddpm_sqrt_one_minus_alphas_cumprod, t, x0.shape)
              * noise[:, 0].to(x0))
        ctx_d = model._prepare_dit_context(h, a, training=False, noisy_actions=xt,
                                            diffusion_timestep=t, allow_target_tokens=False)
        xt = xt.to(ctx_d["context_tokens"])
        base = model._denoise_model_output(xt, t, ctx_d, a).float()
    with dit._condition(model, adapter, z):
        own = model._denoise_model_output(xt, t, ctx_d, a).float()
    return (w * (own - base).square().flatten(1).mean(1)).mean()
