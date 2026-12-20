"""New, independent latent queries with one group-relative gradient per fresh minibatch."""
import numpy as np
from route import A, N, K, LR, codes, take, distribution, gradient

STREAM = 802103
EPS = 1.0e-4
MINIMUM = 0.20


def draw(w, x, b, seed, step):
    p = distribution(w, x, b)
    u = np.empty((A, len(x), K))
    eps = np.empty((*u.shape, 8, 3), dtype=np.float32)
    for idx in range(A):
        gen = np.random.default_rng([STREAM, seed, step, idx])
        u[idx] = gen.random((len(x), K))
        eps[idx] = gen.standard_normal((len(x), K, 8, 3), dtype=np.float32)
    q, z, slot = codes(p, u)
    assert slot.min() > 0
    noise = -0.5 * (np.square(eps.astype(float)).sum((-1, -2)) + 24 * np.log(2 * np.pi))
    target = take(p, z)
    marginal = take(q, z)
    return dict(
        p=p,
        q=q,
        u=u,
        z=z.astype(np.int8),
        eps=eps,
        qslot=slot,
        iw=target / marginal,
        log_target=noise + np.log(target),
        log_behavior=noise + np.log(slot),
        log_marginal=noise + np.log(marginal),
    )


def update(x, b, w, d, metrics):
    R = metrics[..., 7] * metrics[..., 0]
    mean = R.mean(-1, keepdims=True)
    std = R.std(-1, keepdims=True)
    adv = (R - mean) / (np.maximum(std, MINIMUM) + EPS)
    g = gradient(x, d["p"], d["z"], d["iw"] * adv)
    after = w + LR * g
    assert np.isfinite(after).all()
    # Diagnostic ratio after the step; each action was used exactly once.
    post = take(distribution(after, x, b), d["z"])
    ratio = post / take(d["p"], d["z"])
    d.update(advantage=adv, post_ratio=ratio)
    return g, after


def tests():
    from route import draw as fixed
    from router_lab import context

    r = np.random.default_rng(1810)
    x, b = context(dict(pi=r.dirichlet(np.ones(8), size=N)))
    w = r.normal(size=(A, 17, 8)) * 0.2
    d = draw(w, x, b, 19, 50)
    old = fixed(w, x, b, 19, 50)
    assert (
        np.array_equal(old["p"], d["p"])
        and not np.array_equal(old["u"], d["u"])
        and not np.array_equal(old["eps"], d["eps"])
    )
    all_same = np.ones((A, N, K, 9))
    all_same[..., 0] = 0.75
    g, m = update(x, b, w, d, all_same)
    assert np.all(g == 0) and np.array_equal(w, m)
    assert np.all(d["advantage"] == 0) and np.all(d["post_ratio"] == 1)
    metrics = r.random((A, N, K, 9))
    metrics[..., 7] = metrics[..., 7] > 0.2
    g, m = update(x, b, w, d, metrics)
    assert d["post_ratio"].min() > 0
    np.testing.assert_allclose(d["advantage"].mean(-1), 0, atol=1.0e-10)
    np.testing.assert_allclose(
        d["iw"], np.exp(d["log_target"] - d["log_marginal"]), atol=1.0e-10
    )
    # Finite differences of the stopped-advantage objective on this fixed batch.
    def local_objective(t):
        p = take(distribution(t, x, b), d["z"])
        return (d["advantage"] * p / take(d["q"], d["z"])).mean((1, 2))

    v = r.normal(size=w.shape)
    h = 1.0e-5
    expected = (local_objective(w + h * v) - local_objective(w - h * v)) / (2 * h)
    actual = (v * g).sum((-1, -2))
    np.testing.assert_allclose(actual, expected, rtol=1.0e-6, atol=1.0e-9)
    return dict(
        gradient_max=float(abs(actual - expected).max()),
        same_group_zero=True,
        stream=STREAM,
        epsilon=EPS,
        minimum=MINIMUM,
    )


if __name__ == "__main__":
    print(tests())
