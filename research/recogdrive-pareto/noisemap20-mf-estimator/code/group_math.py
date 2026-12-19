"""Exact finite check of group centering vs fixed and leave-one-out baselines."""
from itertools import product
import numpy as np
import json


def run():
    # Small illustrative bandit, independent conditional outcomes. Not driving data.
    K = 4
    p = np.array([0.72, 0.28])
    r = np.array([[0.85, 0.92], [0.0, 1.0]])
    s = np.eye(2) - p
    truth = (p * r.mean(1)) @ s
    outs = {}
    a = np.asarray(list(product(range(4), repeat=K)))
    z = a // 2
    values = r[z, a % 2]
    for label in ["iid", "stratified", "mixture", "balanced"]:
        q = (
            p
            if label in ("iid", "stratified")
            else 0.5 * p + 0.25
            if label == "mixture"
            else np.full_like(p, 0.5)
        )
        if label in ("iid", "mixture"):
            slots = np.tile(q, (K, 1))
        else:
            edge = np.r_[0.0, q.cumsum()]
            j = np.arange(K)[:, None]
            slots = np.maximum(
                0.0, np.minimum(K * edge[1:], j + 1) - np.maximum(K * edge[:-1], j)
            )
        np.testing.assert_allclose(slots.mean(0), q)
        w = (p / q)[:, None] * s
        mu = slots @ w
        b = slots @ r.mean(1)
        prob = np.prod(slots[np.arange(K), z] / 2, axis=1)
        np.testing.assert_allclose(prob.sum(), 1.0)

        def exact(adv):
            return np.einsum("b,bk,bkd->d", prob, adv, w[z]) / K

        center = values - values.mean(1, keepdims=True)
        fixed = exact(values - 0.7)
        centered = exact(center)
        loo = exact(center * K / (K - 1))
        normalized = exact(center / (values.std(1, keepdims=True) + 1.0e-4))
        theory = (1 - 1 / K) * truth + b @ mu / K**2
        np.testing.assert_allclose(fixed, truth, atol=1e-14)
        np.testing.assert_allclose(centered, theory, atol=1e-14)
        np.testing.assert_allclose(loo, truth + b @ mu / (K * (K - 1)), atol=1e-14)
        outs[label] = {
            name: float(t[0])
            for name, t in [
                ("fixed", fixed),
                ("centered", centered),
                ("loo", loo),
                ("normalized", normalized),
                ("predicted_centered", theory),
            ]
        }
    return dict(k=K, p=p.tolist(), reward=r.tolist(), exact=float(truth[0]), arms=outs)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
