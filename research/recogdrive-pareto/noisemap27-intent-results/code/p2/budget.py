"""Frozen D0 routing with a strict masked reward interface. Seed 19 only."""

import os
import sys
from pathlib import Path

import numpy as np

P = Path(os.environ["P"])
sys.path[:0] = [str(P / "noisemap21-direct-value"), str(P / "noisemap20-selector")]
from allocation import allocate

root = Path(os.environ["OUT"]) / "p2"
src = Path(os.environ["NEW"])
base = Path(os.environ["P1"]) / "design"
B = 32
eye = np.eye(8)
idx = np.arange(B)
arms = ["iid", "top3", "balanced", "P1", "P2", "P3", "P4", "temp"]
steps = (0, 8, 16, 24, 32, 40, 48, 56, 64)


def soft(a):
    z = np.exp(a - a.max(-1, keepdims=True))
    return z / z.sum(-1, keepdims=True)


def entropy(p):
    return -(p * np.log(p.clip(1e-300))).sum(1)


def power(logits, target):
    lo = np.zeros((B, 1))
    hi = lo + 1024
    for _ in range(36):
        mid = (lo + hi) / 2
        mask = (entropy(soft(logits * mid)) > target)[:, None]
        lo = np.where(mask, mid, lo)
        hi = np.where(mask, hi, mid)
    return soft(logits * hi)


def allocate_batch(a, rho):
    low = np.maximum(0.001, 1 - (1 - rho) ** (1 / 8))
    assert np.all(low.sum(1) <= 1)
    weights = np.sqrt(a)
    fixed = np.zeros_like(a, dtype=bool)
    for _ in range(8):
        rem = 1 - (low * fixed).sum(1, keepdims=True)
        w = weights * (~fixed)
        w = np.where(w.sum(1, keepdims=True) > 0, w, (~fixed).astype(float))
        ans = np.where(fixed, low, w * rem / w.sum(1, keepdims=True))
        if (ans >= low - 1e-14).all():
            return ans
        fixed |= ans < low
    raise AssertionError()


def draw(q, u):
    return (u[:, :, None] > q.cumsum(1)[:, None, :]).sum(-1).clip(max=q.shape[1] - 1)


def challengers(arm, pi, h, step):
    r = pi.argmax(1)
    z = np.array([np.delete(np.arange(8), a) for a in r])
    p = pi[idx[:, None], z]
    ones = np.ones_like(p)
    if arm == "P1" or not step:
        return r, z, ones / 7
    n, mu, m2 = [v[r[:, None], z] for v in h]
    # Four virtual zero-mean observations, second moment 1/4.
    second = (m2 + 1) / (n + 4)
    a = p**2 * (1 - 2 * p + (pi**2).sum(1, keepdims=True)) * second
    rho = ones * dict(P2=0.0, P3=0.5, P4=0.2, temp=0.5)[arm]
    if arm == "P4":
        mean = mu / (n + 4)
        priority = mean + np.sqrt(np.maximum(second - mean**2, 0) / (n + 4))
        rho[idx[:, None], priority.argsort(1)[:, -2:]] = 0.8
    q = allocate_batch(a, rho)
    if arm == "temp":
        q0 = q
        q = power(np.log(p), entropy(q0))
        assert np.max(np.abs(entropy(q) - entropy(q0))) < 1e-5
    return r, z, q


class Oracle:
    def __init__(self, y):
        self.y = y
        self.spent = np.zeros(len(y), int)

    def query(self, rows, keys, z):
        assert z.shape == keys.shape == (B, 16) and not self.spent[rows].any()
        assert len(set(rows)) == B and np.all(
            (keys >= 0) & (keys < 16) & (z >= 0) & (z < 8)
        )
        self.spent[rows] += 16
        return self.y[rows[:, None], keys, z]


def update(oracle, rows, pi, arm, shared, h, step, u):
    r = pi.argmax(1)
    z16 = np.tile(np.arange(16), (B, 1))
    logw = np.ones((B, 8))
    if arm in ("iid", "top3", "balanced"):
        q = pi.copy()
        if arm == "top3":
            q[idx[:, None], pi.argsort(1)[:, :5]] = 0
            q /= q.sum(1, keepdims=True)
        if arm == "balanced":
            z = np.tile(np.arange(8), (B, 2))
        else:
            z = draw(q, u)
        rew = oracle.query(rows, z16, z)
        if arm == "balanced":
            avg = rew.reshape(B, 2, 8).mean(1)
            grad = pi * (avg - (pi * avg).sum(1, keepdims=True))
            q = np.full_like(pi, 0.125)
        else:
            grad = (eye[z] * (rew - rew.mean(1, keepdims=True))[:, :, None]).sum(1) / 15
    else:
        r, c, q7 = challengers(arm, pi, h, step)
        q = np.zeros_like(pi)
        q[idx[:, None], c] = q7
        a = c[idx[:, None], draw(q7, u[:, :8])]
        z = np.column_stack((a, np.repeat(r[:, None], 8, 1)))
        if shared:
            z16[:, 8:] = z16[:, :8]
        rew = oracle.query(rows, z16, z)
        diff = rew[:, :8] - rew[:, 8:]
        logw = pi[idx[:, None], a] / q[idx[:, None], a]
        grad = ((eye[a] - pi[:, None, :]) * (diff * logw)[:, :, None]).mean(1)
        for mass, inc in zip(h, (np.ones_like(diff), diff, diff**2)):
            np.add.at(mass, (r[:, None], a), inc)
    return grad, (pi, q, r, z16, z, rew, logw, grad)


def optimize(arm, x, prior, oracle, shared):
    # Zero residual is exactly the D0 prior. No optimizer state is shared.
    h = np.zeros((3, 8, 8))
    w = np.zeros((x.shape[1], 8))
    moment = np.zeros_like(w)
    v = np.zeros_like(w)
    rng = np.random.default_rng(19)
    history = []
    states = [w.copy()]
    for j in range(64):
        rows = np.arange(j * B, (j + 1) * B)
        pi = soft(np.log(prior[rows]) + x[rows] @ w)
        grad, record = update(oracle, rows, pi, arm, shared, h, j, rng.random((B, 16)))
        history.append(record)
        g = x[rows].T @ grad / B
        moment = 0.9 * moment + 0.1 * g
        v = 0.999 * v + 0.001 * g**2
        w += (
            0.01
            * (moment / (1 - 0.9 ** (j + 1)))
            / (np.sqrt(v / (1 - 0.999 ** (j + 1))) + 1e-8)
        )
        if j + 1 in steps:
            states.append(w.copy())
    assert (oracle.spent == 16).all() and np.isfinite(w).all()
    return np.stack(states), dict(
        zip(
            ["pi", "q", "r", "keys", "z", "reward", "weight", "grad"],
            map(np.concatenate, zip(*history)),
        )
    )


def test():
    rng = np.random.default_rng(19)
    for mode in ("P2", "P3", "P4"):
        a = rng.random((B, 7)) ** 4
        rho = np.full_like(a, {"P2": 0, "P3": 0.5, "P4": 0.2}[mode])
        if mode == "P4":
            rho[:, :2] = 0.8
        q = allocate_batch(a, rho)
        np.testing.assert_allclose(q, [allocate(s, t, 8) for s, t in zip(a, rho)])
        assert (1 - (1 - q) ** 8 >= rho - 1e-10).all()
    pi = soft(rng.normal(size=(B, 8)))
    table = rng.random((B, 16, 8))
    for mode in arms[3:]:
        r, c, q = challengers(mode, pi, rng.random((3, 8, 8)), 1)
        d = table.mean(1)
        exact = pi * (d - (d * pi).sum(1, keepdims=True))
        delta = d[idx[:, None], c] - d[idx, r, None]
        weighted = pi[idx[:, None], c] / q * delta
        est = ((q * weighted)[..., None] * (eye[c] - pi[:, None])).sum(1)
        np.testing.assert_allclose(exact, est, atol=1e-12)
    print("PASS water filling, gradient identity and visit floors")


if __name__ == "__main__":
    test()
