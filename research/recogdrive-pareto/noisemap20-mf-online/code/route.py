"""Fresh-sample estimators for a frozen one-step generator. No implicit transition ratio."""
import numpy as np
from router_lab import context, policy

ARMS = ("iid", "stratified", "mixture", "balanced")
SEEDS = (19, 37, 71)
CHECKS = (0, 50, 200, 400, 800, 1600)
N = 16
K = 16
A = 4
LR = 0.1
BASE = 0.7


def batches(seed, n=570):
    # Reproduce router_lab's frame schedule, without using its bank samples.
    g = np.random.default_rng(seed)
    batches = []
    for j in range(1600):
        batches.append(g.integers(n, size=N))
        g.random((N, K))
        g.integers(16, size=(N, K))
    return np.stack(batches)


def prepare(features):
    pi = features["logits"].softmax(-1).cpu().numpy().astype(np.float64)
    x, b = context({"pi": pi})
    assert x.shape == (len(pi), 17) and not np.isnan(x).any()
    return x, b


def distribution(w, x, b):
    logits = b[None] + np.einsum("nf,afz->anz", x, w)
    e = np.exp(logits - logits.max(2, keepdims=True))
    return e / e.sum(2, keepdims=True)


def take(a, z):
    return np.take_along_axis(a, z, axis=2)


def codes(p, u):
    # q is the law of a uniformly selected slot. The conditional stratum
    # probability is separately logged, never substituted for this mixture.
    q = p.copy()
    q[2] = 0.5 * p[2] + 0.5 / 8
    q[3] = 1.0 / 8
    v = u.copy()
    v[[1, 3]] = (v[[1, 3]] + np.arange(K)) / K
    cdf = q.cumsum(-1)
    cdf[..., -1] = 1.0
    z = (v[..., None] >= cdf[:, :, None, :]).sum(-1)
    preslot = np.concatenate([np.zeros_like(cdf[..., :1]), cdf[..., :-1]], axis=-1)
    intersection = np.maximum(
        0.0,
        np.minimum(take(cdf, z) * K, np.arange(1, K + 1))
        - np.maximum(take(preslot, z) * K, np.arange(K)),
    )
    qslot = take(q, z)
    qslot[[1, 3]] = intersection[[1, 3]]
    assert qslot.min() > 0 and qslot.max() <= 1 + 1.0e-10
    assert (z[3] == np.repeat(np.arange(8), 2)).all()
    return q, z, qslot


def draw(w, x, b, seed, step, mode="constant"):
    p = distribution(w, x, b)
    us, eps = [], []
    for a in range(A):
        g = np.random.default_rng([802003, seed, step, a])
        us.append(g.random((len(x), K)))
        eps.append(g.standard_normal((len(x), K, 8, 3), dtype=np.float32))
    u = np.stack(us)
    eps = np.stack(eps)
    q, z, qslot = codes(p, u)
    logxi = -0.5 * (np.square(eps.astype(float)).sum((-1, -2)) + 24 * np.log(2 * np.pi))
    log_target = logxi + np.log(take(p, z))
    log_behavior = logxi + np.log(qslot)
    log_marginal = logxi + np.log(take(q, z))
    iw = take(p, z) / take(q, z)
    assert np.max(iw) <= 8.00001
    return dict(
        p=p,
        q=q,
        u=u,
        z=z.astype(np.int8),
        eps=eps,
        qslot=qslot,
        log_target=log_target,
        log_behavior=log_behavior,
        log_marginal=log_marginal,
        iw=iw,
    )


def gradient(x, p, z, weighted):
    bins = np.zeros_like(p)
    np.add.at(
        bins,
        (np.arange(len(z))[:, None, None], np.arange(len(x))[None, :, None], z),
        weighted,
    )
    return np.einsum("nf,anz->afz", x, bins - p * bins.sum(-1, keepdims=True)) / (
        len(x) * K
    )


def update(x, b, w, d, metrics):
    r = metrics[..., 0] * metrics[..., 7]
    grad = gradient(x, d["p"], d["z"], d["iw"] * (r - BASE))
    after = w + LR * grad
    assert np.isfinite(after).all()
    return grad, after


def selftest():
    from router_lab import exact, estimate
    import json

    g = np.random.default_rng(773)
    x, b = context({"pi": g.dirichlet(np.ones(8), N)})
    w = g.normal(size=(A, 17, 8)) * 0.1
    d = draw(w, x, b, 19, 1)
    np.testing.assert_allclose(
        d["iw"], np.exp(d["log_target"] - d["log_marginal"]), atol=2.0e-10
    )
    assert np.all(d["qslot"][3] == 1)
    r = g.uniform(size=(N, 8, K))
    y = g.integers(8, size=r.shape)
    j = g.integers(K, size=(A, N, K))
    chosen = r[np.arange(N)[None, :, None], d["z"], j]
    ours = gradient(x, d["p"], d["z"], (chosen - BASE) * d["iw"])
    errors = []
    for a, name in enumerate(ARMS):
        ref = estimate(name, x, d["p"][a], r, y, d["u"][a], j[a], BASE)[0]
        errors.append(float(np.abs(ref - ours[a]).max()))
    assert max(errors) < 1e-12
    # Integrate each discrete slot analytically, including its behavior law.
    analytical = []
    for a, p in enumerate(d["p"]):
        q = d["q"][a]
        probabilities = np.broadcast_to(q[:, None, :], (N, K, 8))
        if a in (1, 3):
            hi = K * q.cumsum(1)[:, None, :]
            lo = hi - K * q[:, None, :]
            slot = np.arange(K)[None, :, None]
            probabilities = np.maximum(
                0, np.minimum(hi, slot + 1) - np.maximum(lo, slot)
            )
        np.testing.assert_allclose(probabilities.sum(2), 1.0, atol=1.0e-10)
        np.testing.assert_allclose(probabilities.mean(1), q, atol=1.0e-10)
        h = (r.mean(-1) - BASE) * p / q * probabilities.mean(1)
        true = x.T @ (h - p * h.sum(1, keepdims=True)) / N
        analytical.append(float(np.abs(true - exact(x, p, r)).max()))
    assert max(analytical) < 1e-12
    return dict(finite_equivalence=errors, integrated_errors=analytical)


if __name__ == "__main__":
    import json

    print(json.dumps(selftest(), allow_nan=False))
