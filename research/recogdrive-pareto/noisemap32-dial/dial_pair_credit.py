"""A two-draw, route-aware group bonus for DIAL-style experiments.

python dial_pair_credit.py    # exact finite toy checks with NumPy
No simulator calls. No repository changes. The Torch wrapper is optional.
Contract: p[B,C] is softmax over commands *before* the draws. u[B,C,2]
is detached W * PDMS/100, or W (binary). All 2*C paths must be independent
conditional on scene. eligible[B] is fixed offline before sampling. For
held-out evaluation pass one-hot greedy p instead of the training soft p.
Never interpret c on a single sampled group as a population guarantee.
"""
import numpy as np


def terms(p, u, eligible, mode="pair"):
    """Numpy or Torch tensor arithmetic, with p and u treated as constants.

    Returns (per-scene estimate, per-route rewards, per-path coefficients).
    For log probabilities SUM over both path axes and MEAN over scenes.
    pair = primary twice and at least one other command twice
    repeat = primary twice, single = quality-adjusted primary mean
    set_only = at least two commands twice, no router dependence
    """
    if p.ndim != 2 or u.shape != (*p.shape, 2) or eligible.shape != (len(p),):
        raise ValueError("expected p[B,C], u[B,C,2], eligible[B]")
    tensor = not isinstance(p, np.ndarray)
    if tensor:
        import torch
        def stack(x):
            return torch.stack(x, dim=1)
    else:
        def stack(x):
            return np.stack(x, axis=1)
    n = p.shape[1]
    if n < 2:
        raise ValueError("need at least two request labels")
    mask = eligible.reshape(-1, 1)
    h = u[:, :, 0] * u[:, :, 1]
    if mode == "single":
        per = u.mean(-1) * mask
        return (p*per).sum(-1), per, 0.5*(p*mask)[:, :, None]*u
    if mode == "repeat":
        per = h * mask
        return (p*per).sum(-1), per, (p*per)[:, :, None]*(u*0+1)
    if mode not in ("pair", "set_only"):
        raise ValueError(mode)

    # For the set without i, recursively propagate probability of zero
    # and (optionally p-weighted) probability of exactly one success.
    # This avoids division by 1-h, including when a success is certain.
    zero = h[:, 0] * 0
    none, one = [], []
    for i in range(n):
        a, b = zero+1, zero
        for j in range(n):
            if i == j:
                continue
            hj = h[:, j]
            w = p[:, j] if mode == "pair" else 1.
            b = b*(1-hj) + a*w*hj
            a = a*(1-hj)
        none.append(a)
        one.append(b)
    if mode == "pair":
        backup = 1-stack(none)
        per = h*backup*mask
        coef = h*(p*backup + stack(one))*mask
        group = (p*per).sum(-1)
    else:
        a, b = zero+1, zero
        for j in range(n):
            hj = h[:, j]
            b = b*(1-hj) + a*hj
            a = a*(1-hj)
        group = (1-a-b)*eligible
        per = p*0  # no set-only route update
        coef = h*stack(one)*mask
    return group, per, coef[:, :, None]*(u*0+1)


def torch_bonus(logits, logp, u, eligible, mode="pair"):
    """Negative surrogate terms for minimization, before lambda and actor scaling.

    logp[B,8,2] contains conditional *path* log likelihoods, retaining the
    computation graph at the sampling weights. No PPO clipping or path reuse.
    Use route_bonus + actor_bonus/120 with the existing R28 scaling. Keep
    base PDMS loss and KL unchanged. For component gradient tests omit /120.
    """
    p = logits.float().softmax(-1)
    if logp.shape != u.shape:
        raise ValueError("logp and u must be [B,C,2]")
    g, per, coef = terms(p.detach(), u.detach().float(),
                         eligible.detach().float(), mode)
    return (-(p*per).sum(-1).mean(),
            -(logp.float()*coef).sum(-1).sum(-1).mean(), g.detach(), coef)


def _self_test():
    import itertools
    def soft(a):
        return np.exp(a-a.max()) / np.exp(a-a.max()).sum()
    def sig(a):
        return 1/(1+np.exp(-a))
    def diff(f, a):
        eye = np.eye(len(a))*1e-5
        return np.array([(f(a+d)-f(a-d))/2e-5 for d in eye])
    r = np.array([0.8, -0.6, 0.3])
    t = np.array([1.5, -0.1, 0.2])
    p, q = soft(r), sig(t)
    outcomes = np.array(list(itertools.product([0., 1.], repeat=6))).reshape(-1,3,2)
    mass = np.where(outcomes == 1, q[None,:,None], 1-q[None,:,None]).prod((1,2))
    eps = 0.
    for w in (np.ones(3), np.array([.81, .99, .78])):
        u = outcomes * w[None,:,None]
        for mode in ("pair", "set_only", "single", "repeat"):
            def value(a, b):
                v = np.repeat((sig(b)*w)[None,:,None], 2, axis=2)
                return terms(soft(a)[None], v, np.ones(1), mode)[0][0]
            g, per, coef = terms(np.broadcast_to(p, (len(mass),3)), u,
                                 np.ones_like(mass), mode)
            grad_t = (mass[:,None,None]*coef*(outcomes-q[None,:,None])).sum((0,2))
            grad_r = (mass[:,None]*p*(per-(p*per).sum(1,keepdims=True))).sum(0)
            eps = max(eps, abs(mass@g - value(r,t)),
                      abs(grad_t-diff(lambda b: value(r,b),t)).max(),
                      abs(grad_r-diff(lambda a: value(a,t),r)).max())
    assert eps < 1e-8
    a = np.full((1,2), .5)
    assert terms(a, a[:,:,None].repeat(2,2), np.ones(1))[0][0] == 1/16
    assert terms(a, np.ones((1,2,2)), np.ones(1))[0][0] == 1
    assert terms(a, np.ones((1,2,2)), np.zeros(1))[0][0] == 0
    p8 = np.full((1,8), 1/8)
    v8 = np.ones((1,8,2))
    assert np.allclose(terms(p8, v8, np.ones(1))[2], 1/8)
    print("NumPy exact enumeration and finite differences passed. Max error %.3g" % eps)


if __name__ == "__main__":
    _self_test()

