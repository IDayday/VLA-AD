"""R38 fixed allocation and conditional score terms. All PDMS values in [0,1]."""
import numpy as np

ARMS = tuple(f"C{i}" for i in range(18))
POOLED = ("C0", "C8")
REASONS = ("safety", "comfort", "progress", "other")
SCALE = {"C1": "sign", "C2": "sign", "C4": "cap", "C10": "by_reason"}


def choose(roots, top, keys, arm):
    """Return [B,4] parent, active, suffix, reason. No access to child outcomes."""
    b = len(keys)
    if roots.shape != (b, 12, 9) or top.shape != (b, 2):
        raise ValueError("need twelve observed roots and two requests per scene")
    # Six independent eligible parents: broad top two, two extra per top.
    idx = np.stack((top, np.tile([8, 10], (b, 1)), np.tile([9, 11], (b, 1))), -1)
    y = roots[np.arange(b)[:, None, None], idx]
    safety = (y[..., [1, 2, 4]] < 1.).any(-1)
    reason = np.select([safety, y[..., 5] < .999999,
                        (y[..., 3] < .999999) & (y[..., 6] >= .999999)], [0, 1, 2], 3)
    live = safety | (y[..., 0] < .90)
    if arm in ("C5","C13","C14","C15","C16","C17"):
        live &= reason < 2
    if arm == "C9":
        live[:] = False
    draws = np.stack([np.random.default_rng([380571, int(k)]).random((3, 2, 3)) for k in keys])
    priority = draws[:, 0] + (0 if arm == "C6" else live)
    order = np.argsort(-priority, axis=2)[:, :, :2]
    pick = lambda a: np.take_along_axis(a, order, axis=2).reshape(b, 4)
    active = (np.arange(2) < live.sum(2, keepdims=True)).reshape(b, 4)
    why = pick(reason)
    suffix = active.copy()
    if arm in ("C1", "C7","C13"):
        suffix[:] = False
    elif arm in ("C5","C16","C17"):
        suffix &= why == 1
    elif arm in ("C11","C15"):
        suffix &= draws[:, 1, :, :2].reshape(b, 4) < .5
    return pick(idx), active, suffix, why


class Weights:
    """Lagged cumulative RMS on active slots. No current-batch scale fitting."""
    def __init__(self, arm, saved=None):
        self.mode = SCALE.get(arm, "gap")
        n = 4 if self.mode == "by_reason" else 1
        # 64 pseudo-attempts with |gap|=.30 (cap=.20).
        self.num = np.full(n, 64 * .30**2)
        self.den = np.full(n, 64 * dict(cap=.20, gap=.30).get(self.mode, 1.)**2)
        if saved is not None:
            self.num, self.den = map(lambda a: np.array(a, dtype=float), saved)

    def state(self):
        return self.num.tolist(), self.den.tolist()

    def scale(self):
        return np.sqrt(self.num / self.den)

    def __call__(self, delta, active, why):
        g = np.where(active, delta, 0.).astype(np.float64)
        if self.mode == "gap":
            return g
        if self.mode == "cap":
            u = np.clip(g, -.2, .2)
        else:
            u = g / np.maximum(np.abs(g), 2.e-6)
        k = why if self.mode == "by_reason" else np.zeros_like(why)
        v = self.scale()[k] * u
        np.add.at(self.num, k.ravel(), (g*g).ravel())
        np.add.at(self.den, k.ravel(), (u*u).ravel())
        return v


def conditional_loss(log_steps, kl_steps, rewards, active, suffix, coef):
    """Only fresh transitions get score terms. Never charge a reused prefix twice."""
    import torch
    b = len(log_steps)
    if log_steps.shape != (b, 16, 5) or kl_steps.shape != log_steps.shape:
        raise ValueError("need five log densities and mean-coordinate KL per slot")
    ordinary = rewards.detach() - .8
    aux = torch.where(suffix, log_steps[:, 12:, 3:].sum(-1), log_steps[:, 12:].sum(-1))
    last = torch.where(active, coef.detach() * aux, ordinary[:, 12:] * aux)
    first = ordinary[:, :12] * log_steps[:, :12].sum(-1)
    kl = kl_steps[:, :12].mean()
    return -(first.sum() + last.sum())/(b * 16 * 120) + .02 * kl, kl


def terms(h, x, z, chain):
    """R28 on the stored unclipped chain, retaining the boundary between steps."""
    import torch
    import chain28
    from torch.distributions import kl_divergence
    chain = chain.detach()
    b = chain28._check(h, x, z, chain)
    now = chain28._recompute(h, x, z, chain)
    with torch.no_grad():
        ref = chain28._recompute(h.old_policy, x, z, chain)
    lp = now.log_prob(chain[:, :, 1:].reshape(-1, 8, 3)).reshape(b, 16, 5, 24).sum(-1)
    kl = kl_divergence(now, ref).reshape(b, 16, 5, 24).mean(-1)
    return lp, kl
