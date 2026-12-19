"""Conditional diagonal Gaussian in original pre-MGMP coordinates; all densities evaluated before quantization."""
from math import sqrt
import numpy as np
from route import A, N, K, LR, BASE, codes, take, distribution, gradient

STREAM = 802203
DM = 24
RATE_M = 0.2
RATE_S = 0.05
CAP_M = 1.0
CAP_S = 1.0 / sqrt(2)
SQ = sqrt(2.0)
LOGZ = DM * np.log(2.0 * np.pi)
MAX_KL = 0.5 + 0.5 * (np.e - 2.0)


def init():
    return np.zeros((A, 17, 8)), np.zeros((A, 8, 17, DM * 2))


def unit(x):
    v = np.linalg.norm(x, axis=-1, keepdims=True)
    assert np.all(v > 0)
    return x / v


def natural(h, x):
    y = np.einsum("nf,azfc->anzc", unit(x), h, optimize=False)
    return y[..., :DM], y[..., DM:] / SQ


def select(x, z):
    assert x.ndim == 4 and z.ndim == 3 and x.shape[:2] == z.shape[:2]
    return np.take_along_axis(x, z[..., None], axis=2)


def log_density(xi, m, l):
    t = (xi - m) * np.exp(-l)
    return -0.5 * ((t * t + 2.0 * l).sum(-1) + LOGZ)


def conditional_kl(m, l, m0=0.0, l0=0.0):
    # current to reference
    d = 2.0 * (l - l0)
    return 0.5 * (np.expm1(d) - d + (m - m0) ** 2 * np.exp(-2.0 * l0)).sum(-1)


def joint_kl(p, m, l, old_p, m0, l0):
    categorical = np.sum(p * (np.log(p) - np.log(old_p)), axis=2)
    conditional = conditional_kl(m, l, m0, l0)
    return categorical, (p * conditional).sum(2)


def draw(w, h, x, b, seed, step):
    p = distribution(w, x, b)
    u = np.empty((A, len(x), K))
    eta = np.empty((*u.shape, DM))
    for index in range(A):
        rng = np.random.default_rng([STREAM, seed, step, index])
        u[index] = rng.random((len(x), K))
        eta[index] = rng.standard_normal((len(x), K, DM))
    q, z, qs = codes(p, u)
    m, l = natural(h, x)
    picked_m, picked_l = select(m, z), select(l, z)
    xi = picked_m + eta * np.exp(picked_l)
    ll = log_density(xi, picked_m, picked_l)
    old = take(p, z)
    marginal = take(q, z)
    assert np.isfinite(ll).all() and np.all(qs > 0) and np.all(old > 0)
    return dict(
        u=u,
        z=z.astype("i1"),
        eta=eta,
        latent=xi,
        eps=xi.reshape(*z.shape, 8, 3).astype("f"),
        p=p,
        q=q,
        qslot=qs,
        iw=old / marginal,
        log_target=np.log(old) + ll,
        log_marginal=np.log(marginal) + ll,
        log_behavior=np.log(qs) + ll,
        log_init=np.log(take(np.exp(np.broadcast_to(b, p.shape)), z))
        + log_density(xi, 0.0, 0.0),
    )


def leave_out(z, r):
    masks = np.eye(8, dtype=float)[z]
    n = take(masks.sum(2), z) - 1.0
    other = take((masks * r[..., None]).sum(2), z) - r
    return np.where(n > 0, other / np.maximum(n, 1), BASE), n


def contraction(h, x, d, r, baseline):
    z, xi = d["z"], d["latent"]
    m, l = natural(h, x)
    m, l = select(m, z), select(l, z)
    alpha = (xi - m) * np.exp(-l)
    score = np.concatenate([alpha * np.exp(-l), (alpha * alpha - 1.0) / SQ], -1)
    weighted = d["iw"] * (r - baseline)
    # Sum within-frame contributions to each request before the feature outer product.
    u = np.zeros((len(h), len(x), 8, DM * 2))
    np.add.at(
        u,
        (np.arange(len(h))[:, None, None], np.arange(len(x))[None, :, None], z),
        score * weighted[..., None],
    )
    return np.einsum("nf,anzd->azfd", unit(x), u, optimize=False) / (K * len(x))


def apply(h, g):
    outputs = []
    events = []
    for sl, rate, cap in [
        (slice(0, DM), RATE_M, CAP_M),
        (slice(DM, None), RATE_S, CAP_S),
    ]:
        step = h[..., sl] + rate * g[..., sl]
        n = np.linalg.norm(step, axis=(2, 3), keepdims=True)
        events.append(n[..., 0, 0] > cap)
        outputs.append(step / np.maximum(1.0, n / cap))
    return np.concatenate(outputs, -1), np.stack(events, -1)


def update(w, h, x, b, d, metrics):
    r = metrics[..., 0] * metrics[..., 7]
    # Intention-independent baseline in the route loss, intention-specific in the conditional density only.
    g = gradient(x, d["p"], d["z"], d["iw"] * (r - BASE))
    baseline, n = leave_out(d["z"], r)
    gh = contraction(h, x, d, r, baseline)
    nxt = w + LR * g
    h2, projected = apply(h, gh)
    m, l = natural(h, x)
    m2, l2 = natural(h2, x)
    p2 = distribution(nxt, x, b)
    pi0 = np.exp(b)[None]
    step = joint_kl(p2, m2, l2, d["p"], m, l)
    origin = joint_kl(p2, m2, l2, pi0, 0.0, 0.0)
    assert conditional_kl(m2, l2).max() <= MAX_KL + 1.0e-10
    z = d["z"]
    lp = log_density(d["latent"], select(m2, z), select(l2, z)) + np.log(take(p2, z))
    ratio = np.exp(lp - d["log_target"])
    assert np.isfinite(ratio).all() and np.min(ratio) > 0
    d.update(
        baseline=baseline,
        other=n.astype("i1"),
        projected=projected,
        post_ratio=ratio,
        step_kl=np.stack(step, -1),
        base_kl=np.stack(origin, -1),
    )
    return nxt, h2, g, gh
