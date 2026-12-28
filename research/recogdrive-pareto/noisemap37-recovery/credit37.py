"""R37 allocation, coefficient diagnostics and the auxiliary two-action loss.

The first two helpers also run on CPU. No gradient from *cached* plans. In a live
batch pass differentiable current and recorded old log densities of v4 at v3.
"""
import numpy as np

MODES = ("gap", "std", "cap", "shortfall")


def utility(r, mode):
    if mode == "shortfall":
        return r - .5*np.maximum(.90-r, 0.)
    return r


def coefficient(parent, retry, mode="gap"):
    """Signed difference. 'std' matches max(std_population,1e-6) on a pair."""
    if mode not in MODES:
        raise ValueError(mode)
    r, s = np.asarray(parent, float), np.asarray(retry, float)
    g = utility(s, mode) - utility(r, mode)
    if mode == "std":
        return g/np.maximum(np.abs(g), 2e-6)
    if mode == "cap":
        return np.clip(g, -.20, .20)
    return g


def allocation(live, key, mode="uniform"):
    """Twelve roots include three blind attempts per top request.
    Of those six in [rank,draw] order, at most two per rank receive a retry.
    'blind' chooses two before seeing failures, recycling unused slots.
    'repeat' uses only the other two draws to prioritize repeated trouble.
    """
    live = np.asarray(live, bool).reshape(2, 3)
    priority = np.random.default_rng([370277, int(key)]).random((2, 3))
    if mode == "uniform":
        priority += live
    elif mode == "repeat":
        # Allocate four pooled slots only in the optional diagnostic.
        peers = live.sum(axis=1, keepdims=True) - live
        priority += live*(1.+peers)
        chosen = np.zeros_like(live)
        chosen.ravel()[np.argsort(-priority.ravel())[:4]] = True
        return chosen & live
    elif mode != "blind":
        raise ValueError(mode)
    chosen = np.argsort(np.argsort(-priority, axis=1), axis=1)<2
    return live & chosen


def auxiliary(log4, old4, delta, mask, *, slots=4):
    """Negative two-action expected gain, scaled so initial gradient is -delta*d(log odds).

    log4,old4 are [B,slots,2], columns parent and retry. The reference is the
    snapshot that generated THIS batch. Masked padding must be finite.
    The loss is for a conditional bandit with a fixed candidate pair, not PPO.
    """
    import torch
    if (log4.ndim != 3 or log4.shape[1:] != (slots, 2) or old4.shape != log4.shape or
            mask.shape != log4.shape[:2] or delta.shape != mask.shape or not log4.requires_grad):
        raise ValueError("need live B x slots x 2 fourth-step log densities")
    d = log4 - old4.detach()
    p = torch.sigmoid(d[..., 1]-d[..., 0])
    reward = delta.detach()*mask.detach().to(p)
    return -4.*((p-.5)*reward).sum(1).mean()/slots
