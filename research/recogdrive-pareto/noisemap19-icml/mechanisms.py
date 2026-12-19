"""CPU reference estimators, not a NAVSIM runner. All random inputs are exogenous."""
import numpy as np


def crossed(y, u):
    """Per-context estimates before log aggregation.

    y: (..., H, B, 2, 2), u: (..., H, B, 2, d), where H is the number
    of iid prefixes at one x, B independent blocks per prefix. Each 2x2
    rectangle crosses raw noise draws with two independent future seeds.
    Future seeds are shared across rows *inside* a rectangle only.
    """
    y, u = np.asarray(y, float), np.asarray(u, float)
    if (y.ndim < 4 or y.shape[-2:] != (2, 2) or u.shape[:-1] != y.shape[:-1]
            or u.shape[-1] < 1 or min(y.shape[-4:-2]) < 2):
        raise ValueError("need >=2 prefixes, >=2 blocks and two-by-two rectangles")
    if not (np.isfinite(y).all() and np.isfinite(u).all()):
        raise ValueError("non-finite data, handle attrition explicitly")
    d = y[..., 0, :] - y[..., 1, :]
    t = (d ** 2).sum(-1) / 4
    retained = d[..., 0] * d[..., 1] / 2
    m = (u[..., 0, :] - u[..., 1, :]) * d.sum(-1, keepdims=True) / 4

    def off_diag(a):
        n = a.shape[-2]
        return (((a.sum(-2) ** 2).sum(-1) - (a ** 2).sum((-2, -1)))
                / (n * (n - 1)))

    return dict(T=t.mean((-2, -1)), D=retained.mean((-2, -1)),
                interaction=(t - retained).mean((-2, -1)),
                C=off_diag(m).mean(-1), B=off_diag(m.mean(-2)))


def policy_density_ratio(raw, direction, alpha):
    """Relative density against a raw standard normal. Direction fixed before raw."""
    raw, direction = np.asarray(raw, float), np.asarray(direction, float)
    if not (0 <= alpha < 1 and np.isfinite(raw).all() and
            np.isfinite(direction).all() and
            np.all(np.linalg.norm(direction, axis=-1) > 0)):
        raise ValueError("invalid tilt")
    return 1 + alpha * np.sign((raw * direction).sum(-1))


def tilt_sample(raw, direction, alpha, uniform):
    """Pass independent U(0,1) per vector. Flip half-space without changing norm."""
    raw = np.asarray(raw, float)
    policy_density_ratio(raw, direction, alpha)
    z = np.asarray(uniform, float)
    if z.shape != raw.shape[:-1] or not np.all((z >= 0) & (z < 1)):
        raise ValueError("one uniform per vector")
    target_sign = np.where(z < (1 + alpha) / 2, 1, -1)
    flip = (raw * direction).sum(-1) * target_sign < 0
    return np.where(flip[..., None], -raw, raw)


def grid_types(raw, passed, baseline):
    """Four exhaustive classes on matched, fully observed finite paths only."""
    raw, passed = np.asarray(raw), np.asarray(passed)
    if (raw.dtype != bool or passed.dtype != bool or raw.shape != passed.shape
            or not 0 <= baseline < raw.shape[-1]):
        raise ValueError("use equally shaped booleans with gain on the last axis")
    joint = raw & passed
    return np.select([joint[..., baseline], joint.any(-1), raw.any(-1)],
                     ["base_success", "other_gain", "raw_only"], default="no_raw")


def certified_upper(g, margin, lipschitz):
    """Upper bound on continuous maximum over [g[0],g[-1]] given a VALID L.

    This function cannot verify L between observations. No threshold-only labels.
    """
    g, margin = np.asarray(g, float), np.asarray(margin, float)
    if (g.ndim != 1 or len(g) < 2 or margin.shape[-1] != len(g)
            or not np.all(np.diff(g) > 0) or not np.isfinite(g).all()
            or not np.isfinite(margin).all() or not np.isfinite(lipschitz)
            or lipschitz < 0):
        raise ValueError("invalid domain, slack or bound")
    widths = np.diff(g)
    if (np.abs(np.diff(margin, axis=-1)) > lipschitz * widths + 1e-10).any():
        raise ValueError("observed slopes already contradict the proposed L")
    return ((margin[..., 1:] + margin[..., :-1] + lipschitz * widths) / 2).max(-1)
