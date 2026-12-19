"""Scores at held latents, Gaussian support bounds, stopped-baseline moments, and policy score tests."""
import numpy as np
import os
from pathlib import Path
from router_lab import context
import noise_policy as g


def test():
    gen = np.random.default_rng(39157)
    x, b = context(dict(pi=gen.dirichlet(np.ones(8), 16)))
    w, h = g.init()
    init = g.draw(w, h, x, b, 19, 11)
    assert np.array_equal(init["latent"], init["eta"])
    np.testing.assert_allclose(init["log_target"], init["log_init"], atol=2.0e-12)
    w = gen.normal(0, 0.07, w.shape)
    h = gen.normal(0, 0.009, h.shape)
    d = g.draw(w, h, x, b, 19, 11)
    assert np.array_equal(d["eta"], init["eta"]) and np.array_equal(d["u"], init["u"])
    m, l = g.natural(h, x)
    xi = d["latent"]
    z = d["z"]
    np.testing.assert_allclose(
        xi, g.select(m, z) + np.exp(g.select(l, z)) * d["eta"], atol=2.0e-12
    )
    np.testing.assert_allclose(
        np.exp(d["log_target"] - d["log_marginal"]), d["iw"], atol=1.0e-10
    )
    np.testing.assert_array_equal(xi.astype("f").reshape(d["eps"].shape), d["eps"])
    score = gen.uniform(size=(*z.shape, 9))
    score[..., 7] = score[..., 7] > 0.35
    r = score[..., 7] * score[..., 0]
    nxt, h2, G, H = g.update(w, h, x, b, d, score)
    baseline = d["baseline"]
    fixed = 0
    loo = 0
    for i, a, j in np.ndindex(z.shape):
        mask = z[i, a] == z[i, a, j]
        mask[j] = False
        others = r[i, a, mask]
        target = others.mean() if len(others) else g.BASE
        assert len(others) == d["other"][i, a, j]
        np.testing.assert_allclose(baseline[i, a, j], target, atol=1.0e-12)
        fixed += int(len(others) == 0)
        loo += int(len(others) > 0)
    assert fixed > 0 and loo > 0 and np.all(d["other"][3] == 1)
    assert not d["projected"].any()
    np.testing.assert_allclose(nxt, w + g.LR * G)
    np.testing.assert_allclose(h2[..., :24], h[..., :24] + g.RATE_M * H[..., :24])
    np.testing.assert_allclose(h2[..., 24:], h[..., 24:] + g.RATE_S * H[..., 24:])
    # Derivatives must hold the latent and sampling law fixed.
    def categorical(a):
        return (
            (r - g.BASE) * g.take(g.distribution(a, x, b), z) / g.take(d["q"], z)
        ).mean((1, 2))

    def continuous(hh):
        mm, ll = g.natural(hh, x)
        logp = np.log(g.take(d["p"], z)) + g.log_density(
            xi, g.select(mm, z), g.select(ll, z)
        )
        return ((r - baseline) * np.exp(logp - d["log_marginal"])).mean((1, 2))

    errors = {}
    for name, v, grad, objective in [
        ("categorical", w, G, categorical),
        ("mean", h, H, continuous),
        ("scale", h, H, continuous),
    ]:
        direction = gen.normal(size=v.shape)
        if name == "mean":
            direction[..., 24:] = 0.0
        if name == "scale":
            direction[..., :24] = 0.0
        step = 2.0e-6
        truth = (objective(v + step * direction) - objective(v - step * direction)) / (
            2 * step
        )
        calculated = np.sum(grad * direction, axis=tuple(range(1, grad.ndim)))
        errors[name] = float(abs(truth - calculated).max())
        np.testing.assert_allclose(truth, calculated, atol=1.0e-8)
    # Independent analytical test of the KL orientation.
    m2, l2 = g.natural(h2, x)
    value = g.conditional_kl(m2, l2, m, l)
    exp = (l - l2 + 0.5 * ((np.exp(2 * l2) + (m - m2) ** 2) / np.exp(2 * l) - 1.0)).sum(
        -1
    )
    errors["gaussian_kl"] = float(abs(value - exp).max())
    np.testing.assert_allclose(value, exp, atol=1.0e-12)
    for k in range(30):
        v, p = g.apply(h, gen.normal(size=h.shape) * 10.0)
        assert p.all()
        x2 = gen.normal(size=x.shape) * gen.uniform(0.1, 100.0)
        mu, ls = g.natural(v, x2)
        assert np.max(np.linalg.norm(mu, axis=-1)) <= 1.0 + 1e-10
        assert np.max(np.linalg.norm(ls, axis=-1)) <= 0.5 + 1e-10
        assert np.max(g.conditional_kl(mu, ls)) < g.MAX_KL + 1.0e-10
    # Tight boundary on a one-axis command.
    u = np.zeros((1, 24))
    u[0, 5] = 1.0
    np.testing.assert_allclose(g.conditional_kl(u, u * 0.5), g.MAX_KL, atol=1.0e-12)
    return dict(max_error=errors, singleton=fixed, repeated=loo, bound=g.MAX_KL)


if __name__ == "__main__":
    print(test())
