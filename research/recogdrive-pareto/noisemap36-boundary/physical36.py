"""Training-only R36 probes. No NAVSIM gradient or modification of decoded plans.

Use h.eval() inside the R28 sharing.optimize(h, False) context. A surrounding
torch.no_grad() is fine. Do not use inference_mode, replay graphs, dropout or
cross-row operations. Keep the actor and conditioning fixed throughout a batch.

1. Construct r28_tail from eps0..eps3 and obtain independent pilot geometry.
2. Call sensitivity at (eps4, eps5) = (0, 0). Resolve invalid rows by the
   predeclared fallback BEFORE sampling any new suffix noise.
3. Freeze d = probe.direction. Draw w = g - d * <d,g> in 24-D per root.
   Use proxy at w before drawing either scalar. Never refit d at w.
4. For each leaf call tail.rollout(w + a*d, eps5). The common eps5 is a fresh
   standard normal independent of the fourth innovation in each marginal.
   Only these final rollouts supply training chains and simulator plans.
"""
from dataclasses import dataclass
import math

import torch


def _check_mode():
    if torch.is_inference_mode_enabled():
        raise RuntimeError("R36 needs input gradients; use no_grad instead of inference_mode")


def _batch(x, ref, *shape):
    """One fixed scalar/vector or one per root. Never broadcast a full plan."""
    v = torch.as_tensor(x, device=ref.device, dtype=ref.dtype).detach()
    if v.shape == shape and len(shape) <= 1:
        v = v.expand(len(ref), *shape)
    if v.shape != (len(ref), *shape) or not torch.isfinite(v).all().item():
        raise ValueError(f"expected finite data of shape {(len(ref), *shape)}")
    return v


def _step(head, context, state, k):
    import chain28
    t = head.ddim_t[k].expand(len(state)).contiguous()
    return chain28._law(head, context, state, t, torch.full_like(t, k))


class _R28Tail:
    def __init__(self, h, context, requests, frames, fourth, clip):
        self.h, self.context, self.requests = h, context, requests
        self.frames, self.clip = frames, clip
        self.mu, self.sigma = fourth.loc.detach(), fourth.scale.detach()
        self.template = torch.zeros_like(self.mu)

    def _finish(self, e4, e5):
        from sharing import bind
        if self.h.training:
            raise ValueError("keep h.eval() fixed across all probes and draws")
        for eps in (e4, e5):
            if (eps.shape != self.template.shape or eps.device != self.template.device
                    or eps.dtype != self.template.dtype):
                raise ValueError("supply standard innovations matching tail.template")
        v4 = self.mu + self.sigma * e4
        with bind(self.requests):
            fifth = _step(self.h, self.context, v4, 4)
            v5 = fifth.loc + fifth.scale * e5
        plans = self.h.denorm_odo(v5.clamp(-self.clip, self.clip)).reshape(-1, 8, 3)
        if not (torch.isfinite(v4).all() & torch.isfinite(v5).all()
                & torch.isfinite(plans).all()).item():
            raise FloatingPointError("nonfinite R28 suffix")
        return v4, v5, plans

    def __call__(self, e4, e5):
        """Differentiable plans [N,8,3]. Each row must depend only on its own noise."""
        return self._finish(e4, e5)[2]

    @torch.no_grad()
    def rollout(self, e4, e5):
        """Return unclipped [N,6,8,3] latent chain and R28 [N,8,3] physical plans."""
        v4, v5, plans = self._finish(e4, e5)
        return torch.stack((*self.frames, v4, v5), dim=1), plans


@torch.no_grad()
def r28_tail(h, x, z, prefix):
    """z [B,G] requests, prefix [B,G,4,8,3] standard draws eps0..eps3.

    G counts roots, independent of the final allocation. Flattened output
    rows are in scene-major order N=B*G. Reassemble all 16 leaves per scene
    with their matching requests before using chain28.terms.
    """
    import chain28
    from sharing import bind, context, expanded
    _check_mode()
    if h.training or chain28.K != 5 or len(h.ddim_t) != 5:
        raise ValueError("need h.eval() and the R28 five transitions")
    if not math.isclose(float(h.min_sampling_denoising_std), chain28.FLOOR, abs_tol=1e-7):
        raise ValueError("R28 training floor required")
    clip = float(h.final_action_clip_value)
    if not 0 < clip < math.inf:
        raise ValueError("invalid final clip")
    hidden = x["last_hidden_state"]
    if (z.ndim != 2 or not z.numel() or len(z) != len(hidden) or z.dtype != torch.long
            or z.device != hidden.device or not ((z >= 0) & (z < 8)).all().item()):
        raise ValueError("expected [B,G] integer requests 0..7 on the actor device")
    if (prefix.shape != (*z.shape, 4, 8, 3) or prefix.device != z.device
            or prefix.dtype != torch.float32 or not torch.isfinite(prefix).all().item()):
        raise ValueError("expected finite float32 [B,G,4,8,3] prefix on actor device")
    c = expanded(context(h, x), z.shape[1])
    requests = z.flatten().clone()
    eps = prefix.detach().reshape(-1, 4, 8, 3)
    frames = [eps[:, 0].clone()]
    with bind(requests):
        for k in range(3):
            law = _step(h, c, frames[-1], k)
            frames.append(law.loc + law.scale * eps[:, k + 1])
        fourth = _step(h, c, frames[-1], 3)
    if not torch.isfinite(torch.stack(frames)).all().item():
        raise FloatingPointError("nonfinite R28 prefix")
    return _R28Tail(h, c, requests, frames, fourth, clip)


def _angle(x):
    return torch.atan2(x.sin(), x.cos())


def _pose(plan, seconds):
    """Rear axle at t=0 is the local origin. Interpolate along the short yaw arc."""
    if not ((seconds >= 0) & (seconds <= 4)).all().item():
        raise ValueError("event time must be in [0,4] seconds")
    knots = torch.cat((torch.zeros_like(plan[:, :1]), plan), dim=1)
    i = (2 * seconds).floor().long().clamp_max(7)
    r = torch.arange(len(plan), device=plan.device)
    a, b = knots[r, i], knots[r, i + 1]
    delta = b - a
    step = torch.cat((delta[:, :2], _angle(delta[:, 2:])), dim=-1)
    return a + (2 * seconds - i)[:, None] * step


@dataclass(frozen=True)
class Probe:
    direction: torch.Tensor
    gain: torch.Tensor
    nominal: torch.Tensor
    valid: torch.Tensor
    seconds: torch.Tensor
    weights: torch.Tensor


def _vjp(value, noise, keep=False):
    # A sum gives per-root gradients only for a row-separable tail.
    grad, = torch.autograd.grad(value.sum(), noise, retain_graph=keep)
    if not torch.isfinite(grad).all().item():
        raise FloatingPointError("nonfinite physical sensitivity")
    return grad.flatten(1)


@torch.enable_grad()
def sensitivity(tail, template, event_s, normal_world, yaw0, *, lever_world=None, pre_s=None):
    """Nominal plan-space clearance VJP w.r.t. the *standard* fourth innovation.

    template gives [N,8,3] device/dtype only. normal_world is a unit world
    vector pointing toward increasing ego clearance. yaw0 is the initial
    world heading in radians. Optional lever_world is the world vector (m)
    from the pilot rear axle to its contact point at the event. Geometry is
    fixed, including the yaw coefficient n dot (-lever_y, lever_x).
    pre_s removes first-order change of this scalar at ONE earlier anchor.
    This does not constrain the full trajectory or differentiate the tracker.
    """
    _check_mode()
    if (template.ndim != 3 or template.shape[1:] != (8, 3) or not len(template)
            or template.dtype not in (torch.float32, torch.float64)):
        raise ValueError("expected float32/64 [N,8,3] template")
    t = _batch(event_s, template).clone()
    n, yaw = _batch(normal_world, template, 2), _batch(yaw0, template)
    if not ((n.norm(dim=-1) - 1).abs() <= 1e-5).all().item():
        raise ValueError("normal_world must have unit length")
    nx, ny = n.unbind(-1)
    c, s = yaw.cos(), yaw.sin()
    yaw_weight = torch.zeros_like(yaw)
    if lever_world is not None:
        lx, ly = _batch(lever_world, template, 2).unbind(-1)
        yaw_weight = ny * lx - nx * ly
    weights = torch.stack((c * nx + s * ny, -s * nx + c * ny, yaw_weight), dim=-1)
    eps = torch.zeros_like(template, requires_grad=True)
    plan = tail(eps, torch.zeros_like(eps))
    if plan.shape != template.shape or not torch.isfinite(plan).all().item():
        raise ValueError("tail must return finite [N,8,3] local plans")
    g = _vjp(_pose(plan, t) * weights, eps, keep=pre_s is not None).double()
    v = g
    if pre_s is not None:
        earlier = _batch(pre_s, template)
        if not (earlier < t).all().item():
            raise ValueError("pre_s must be earlier than event_s")
        a = _vjp(_pose(plan, earlier) * weights, eps).double()
        v = g - a * ((a * g).sum(1) / a.square().sum(1).clamp_min(1e-30))[:, None]
    norm = v.norm(dim=1)
    valid = norm > 1e-8 * g.norm(dim=1).clamp_min(1)
    d = torch.where(valid[:, None], v / norm.clamp_min(1e-12)[:, None], 0.)
    return Probe(d.to(template).reshape_as(template), (g * d).sum(1).to(template),
                 plan.detach(), valid, t, weights)


@torch.enable_grad()
def proxy(tail, probe, w, pilot_plan, pilot_margin, *, e5=None):
    """Return signed (m,s) in m and m per unit a, for c(w+a*d) ≈ m+s*a.

    Add projected plan change to the independent pilot's tracked margin.
    Use the same event, frame and object. eps5 defaults to zero here only.
    An optional shared eps5 must be independently drawn after freezing d.
    A change in the true active contact or tracking response can spoil this
    linearization. Check actual outcomes in replay.
    """
    _check_mode()
    d = probe.direction
    eps = _batch(w, d, 8, 3).clone().requires_grad_()
    if ((eps.detach() * d).sum((1, 2)).abs() > 1e-5).any().item():
        raise ValueError("expected orthogonal w before drawing either scalar")
    last = torch.zeros_like(eps) if e5 is None else _batch(e5, d, 8, 3)
    pilot = _batch(pilot_plan, d, 8, 3)
    delta = _pose(tail(eps, last), probe.seconds) - _pose(pilot, probe.seconds)
    change = torch.cat((delta[:, :2], _angle(delta[:, 2:])), dim=-1)
    margin = _batch(pilot_margin, d) + (change * probe.weights).sum(-1)
    slope = (_vjp(margin, eps) * d.flatten(1)).sum(-1)
    if not (torch.isfinite(margin).all() & torch.isfinite(slope).all()).item():
        raise FloatingPointError("nonfinite margin proxy")
    return margin.detach(), slope.detach()
