"""One fresh on-policy score-function step for a stochastic intent and DiT policy.

Minimize out["loss"] once, or select a branch loss to isolate one term. Both
estimators target E_x sum_z pi(z|x) E[R|x,z]. They need independent chains
within each scene. A shared noise key can make another rollout's reward depend
on this chain's score. No group standardization, PPO, replay, or clipping here.

chain_logp must contain the conditional chain log-density only, summed over
coordinates and steps, including any *learned* initial distribution. Replay
detached sampled states at the generating weights with the exact sampling law.
For a Gaussian chain, retain raw pre-action-clipping states, avoid clipping
innovations, use identical std floors, and disable stochastic network layers.
Do not insert a clamped or averaged native GRPO log-probability proxy. The
caller must verify these conditions. A finite loss cannot check them.
"""
import torch


def _inputs(logits, chain_logp, returns):
    if logits.ndim != 2 or logits.shape[0] == 0 or logits.shape[1] != 8:
        raise ValueError("need [B,8] route logits")
    if returns.shape != chain_logp.shape or returns.shape[:1] != logits.shape[:1]:
        raise ValueError("chain_logp and returns must have matching rollout axes")
    tensors = (logits, chain_logp, returns)
    if any(v.device != logits.device or not v.is_floating_point() for v in tensors):
        raise ValueError("use floating tensors on one device")
    if any(not torch.isfinite(v).all().item() for v in tensors):
        raise ValueError("non-finite input")
    dtype = torch.float64 if any(v.dtype == torch.float64 for v in tensors) else torch.float32
    return logits.to(dtype), chain_logp.to(dtype), returns.detach().to(dtype)


def _result(route_loss, execution_loss, expected, advantage, baseline):
    return dict(loss=route_loss + execution_loss, route_loss=route_loss,
                execution_loss=execution_loss, expected=expected.detach(),
                advantage=advantage, baseline=baseline)


def stratified(logits, chain_logp, returns, *, within=1.0):
    """Exactly 2 independent draws per class. Shapes [B,8], [B,8,2], [B,8,2].

    within=0 uses the other 15 scores as an unweighted execution baseline.
    within=1 uses the sibling from the same class. A scalar or [B,8] mixture
    must be fixed before the draws, e.g. fitted on separate earlier batches.
    Choosing it after seeing these rewards breaks the independence argument.
    """
    l, lp, r = _inputs(logits, chain_logp, returns)
    if r.shape != (*l.shape, 2):
        raise ValueError("need two independent draws for each request")
    a = torch.as_tensor(within, dtype=l.dtype, device=l.device)
    if a.requires_grad or a.shape not in ((), l.shape) or not ((a >= 0) & (a <= 1)).all().item():
        raise ValueError("within must be a fixed scalar or [B,8] coefficient in [0,1]")
    pi = l.softmax(-1)
    expected = (pi * r.mean(-1)).sum(-1).mean()
    other = (r.sum((1, 2), keepdim=True) - r) / 15
    baseline = torch.lerp(other, r.flip(-1), a.unsqueeze(-1))
    adv = r - baseline
    execution = -(pi.detach() * (adv * lp).mean(-1)).sum(-1).mean()
    return _result(-expected, execution, expected, adv, baseline)


def iid(logits, requests, chain_logp, returns):
    """[B,8] logits and three [B,G] tensors for a matched-budget iid control.

    Draw G independent requests *with replacement* from softmax(logits), then
    one independent chain per request. Set G=16 to match stratified. Top-k,
    non-policy proposals and fixed quotas violate this estimator's contract.
    """
    l, lp, r = _inputs(logits, chain_logp, returns)
    if (r.ndim != 2 or r.shape[1] < 2 or requests.shape != r.shape
            or requests.dtype != torch.long or requests.device != l.device
            or not ((requests >= 0) & (requests < 8)).all().item()):
        raise ValueError("need [B,G] long requests in 0..7, G >= 2")
    baseline = (r.sum(-1, keepdim=True) - r) / (r.shape[1] - 1)
    adv = r - baseline
    route = -(l.log_softmax(-1).gather(1, requests) * adv).mean()
    return _result(route, -(lp * adv).mean(), r.mean(), adv, baseline)
