"""D0 Gaussian training law for allocated requests. Use within sharing.optimize(h,False).
Call h.eval() first. Keep gradients enabled for terms(). Do not reuse old clipped
rollouts. Inference still uses the original deployment sampler, not this training law.
"""
import torch
from torch.distributions import Normal, kl_divergence

FLOOR = 0.04
G = 16
K = 5


def _check(h, x, z, trajectory):
    b = len(x["last_hidden_state"])
    if h.training:
        raise ValueError("need h.eval() during sampling and log probability recomputation")
    if not b or z.shape != (b,G) or z.dtype != torch.long or z.device != trajectory.device:
        raise ValueError("expected [batch,16] requests on the chain device")
    if trajectory.shape != (b,G,K+1,8,3) or trajectory.dtype != torch.float32:
        raise ValueError("expected float32 [batch,16,6,8,3]")
    if not ((z>=0)&(z<8)).all().item():
        raise ValueError("D0 requests must be 0..7")
    if abs(float(h.min_sampling_denoising_std)-FLOOR)>1e-7:
        raise ValueError("this experiment requires 0.04 sampling floor")
    if not torch.isfinite(trajectory).all().item():
        raise ValueError("nonfinite chain or innovations")
    return b


def _law(h, context, v, t, k):
    from sharing import apply
    mu, sigma = apply(h, context, v, t, k)
    return Normal(mu.float(), sigma.float().clamp_min(FLOOR), validate_args=False)


@torch.no_grad()
def sample(h, x, z, eps):
    """Each slot uses one initial noise and five unclipped Gaussian innovations."""
    from sharing import context, expanded, bind
    b = _check(h,x,z,eps)
    c = expanded(context(h,x),G)
    frames = [eps[:,:,0].reshape(-1,8,3)]
    with bind(z.reshape(-1)):
        for k in range(K):
            t = h.ddim_t[k].expand(b*G).contiguous()
            law = _law(h,c,frames[-1],t,torch.full_like(t,k))
            frames.append(law.loc + law.scale*eps[:,:,k+1].reshape(-1,8,3))
    chain = torch.stack(frames,1).reshape(b,G,K+1,8,3)
    # The simulator receives clipped actions. The continuous latent retains its density.
    clip = float(h.final_action_clip_value)
    if not 0 < clip < float("inf"):
        raise ValueError("invalid D0 clip")
    plans = h.denorm_odo(frames[-1].clamp(-clip,clip)).reshape(b,G,8,3)
    if not (torch.isfinite(chain).all() & torch.isfinite(plans).all()).item():
        raise ValueError("invalid rollout")
    return chain,plans


def _recompute(h,x,z,chain):
    from sharing import context, expanded, bind
    c = expanded(context(h,x),G*K)
    t = h.ddim_t.repeat(z.numel())
    k = torch.arange(K,device=t.device).repeat(z.numel())
    state = chain[:,:,:-1].reshape(-1,8,3)
    with bind(z.reshape(-1).repeat_interleave(K)):
        return _law(h,c,state,t,k)


def terms(h,x,z,chain):
    """Score the recorded path, conditional on the observed initial noise and requests.
    The 120-coordinate sum excludes the parameter-independent N(0,I) initial law.
    KL is a mean conditional regularizer on sampled histories, not a joint KL gradient.
    """
    if not torch.is_grad_enabled():
        raise RuntimeError("enable gradients for terms()")
    frozen = h.old_policy
    b = _check(h,x,z,chain)
    if frozen.training or abs(float(frozen.min_sampling_denoising_std)-FLOOR)>1e-7:
        raise ValueError("reference must use eval and the same 0.04 sampling floor")
    chain = chain.detach()
    actor = _recompute(h,x,z,chain)
    with torch.no_grad():
        reference = _recompute(frozen,x,z,chain)
    action = chain[:,:,1:].reshape(-1,8,3)
    logp = actor.log_prob(action).reshape(b,G,K*8*3).sum(-1)
    kl = kl_divergence(actor,reference).reshape(b,G,K*8*3).mean(-1)
    if not logp.requires_grad or not (torch.isfinite(logp).all() & torch.isfinite(kl).all()).item():
        raise RuntimeError("invalid logp or KL, or actor gradients disconnected")
    return {"logp":logp,"kl":kl}
