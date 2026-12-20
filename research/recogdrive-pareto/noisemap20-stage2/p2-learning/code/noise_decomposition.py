"""Finite-bank variance split at a common policy. This is an explanatory diagnostic."""

import argparse
import json
from pathlib import Path
import numpy as np
from held_contrasts import MODELS, ARMS, SEEDS, policy
from router_lab import context
from route import K, N, BASE


def split(x, p, r):
    # x [frame, feature], p [frame, class], r [frame, class, replicate].
    # The conditional distribution is the uniform empirical law in each class.
    assert len(x) == len(r) == len(p)
    assert np.allclose(p.sum(-1), 1) and np.min(p) > 0 and p.shape[1] == 8
    y = r - BASE
    dev = np.eye(8)[None, :, :] - p[:, None, :]
    latent = (p * y.mean(2))[..., None] * dev
    mu = latent.sum(1)
    g = x[:, :, None] * mu[:, None, :]
    np.testing.assert_allclose(
        mu, p * (r.mean(-1) - (p * r.mean(-1)).sum(-1, keepdims=True)), atol=1e-12
    )
    between = float(g.var(0).sum()) / N
    mean_norm = float(np.square(g.mean(0)).sum())
    out = {}
    xn = np.square(x).sum(-1)
    full = np.square(dev).sum(-1)
    for name in ARMS:
        q = p
        if name == "balanced":
            q = np.full_like(p, 1 / 8)
        if name == "mixture":
            q = 0.5 * p + 0.5 / 8
        if name in ("balanced", "stratified"):
            cdf = np.cumsum(q, 1)
            lo = np.column_stack([np.zeros(len(p)), cdf[:, :-1]])
            a = np.arange(K)[None, :, None]
            u = np.maximum(
                0,
                np.minimum(cdf[:, None, :] * K, a + 1)
                - np.maximum(lo[:, None, :] * K, a),
            )
        else:
            u = np.broadcast_to(q[:, None, :], (len(p), K, 8))
        np.testing.assert_allclose(u.sum(-1), 1, atol=1e-12)
        np.testing.assert_allclose(u.mean(1), q, atol=1e-12)
        w = p / q
        # Exact law of total variance in each independent slot, including within-class noise.
        slot = np.einsum("fkj,fjv->fkv", u, latent / q[..., None])
        np.testing.assert_allclose(slot.mean(1), mu, atol=1e-12)
        within = (q * w * w * full * y.var(2)).sum(1)
        choice = (q * w * w * full * np.square(y.mean(2))).sum(1) - np.square(slot).sum(
            2
        ).mean(1)
        if name == "balanced":
            np.testing.assert_allclose(choice, 0, atol=1e-12)
        assert choice.min() > -1e-10
        choice = np.maximum(choice, 0)
        inner = float((within * xn).mean()) / (K * N)
        outer = float((choice * xn).mean()) / (K * N)
        out[name] = dict(
            frame=between,
            latent=inner,
            category=outer,
            conditional=inner + outer,
            total=between + inner + outer,
            g2=mean_norm,
            weight2=float((q * w * w).sum(1).mean()),
        )
    for row in out.values():
        row["total_ratio"] = row["total"] / out["iid"]["total"]
        row["conditional_ratio"] = row["conditional"] / out["iid"]["conditional"]
        row["frame_fraction"] = row["frame"] / row["total"]
    return out


def check():
    # Compare all four analytic traces against independent assignment simulations.
    from route import codes

    rng = np.random.default_rng(1066)
    x = rng.standard_normal((1, 5))
    p = rng.dirichlet(np.ones(8) * 0.9, size=1)
    r = rng.random((1, 8, 32))
    goal = split(x, p, r)
    trials = 20000
    all_g = []
    for k in range(0, trials, 1000):
        probs = np.broadcast_to(p, (4, 1000, 8))
        u = rng.random((4, 1000, K))
        q, z, _ = codes(probs, u)
        rew = r[0, z, rng.integers(32, size=z.shape)]
        ratios = np.take_along_axis(probs / q, z, axis=-1)
        grad = ((np.eye(8)[z] - p) * ((rew - BASE) * ratios)[..., None]).mean(2)
        all_g.append(grad)
    est = np.var(np.concatenate(all_g, 1), axis=1).sum(-1) * np.square(x).sum() / N
    err = {k: float(abs(v / goal[k]["conditional"] - 1)) for k, v in zip(ARMS, est)}
    assert max(err.values()) < 0.04
    return err


def load(bank, name, keys):
    with np.load(bank / name / "scored.npz") as a:
        j = np.flatnonzero(a["fold"] == 2)
        ix = j[np.argsort(a["idx"][j])]
        ix2 = np.isin(a["keys"], keys)
        r = a["score"][ix][:, ix2][..., 0] * a["F"][ix][:, ix2]
        assert r.shape == (256, len(keys), 8, 16)
        return a["idx"][ix], a["pi"][ix], r.transpose(0, 2, 1, 3).reshape(256, 8, -1)


def run(train, bank, limit):
    result = dict(test=check(), frames=256, batch=N, slots=K, base=BASE)
    for ks in ([91, 137], [239]):
        ids, pi, _ = load(bank, "D0", ks)
        x, _ = context({"pi": pi.astype(float)})
        by = {}
        for m in MODELS:
            ix, _, r = load(bank, m, ks)
            np.testing.assert_array_equal(ids, ix)
            rows = {}
            for t in (0, limit):
                # The different arms are evaluated at the same IID policy at each time.
                common = policy(train, m, t, pi)[:, 0]
                diag = [split(x, p, r) for p in common]
                avg = {
                    a: {k: float(np.mean([d[a][k] for d in diag])) for k in diag[0][a]}
                    for a in ARMS
                }
                rows[str(t)] = dict(
                    mean=avg, individual={str(s): v for s, v in zip(SEEDS, diag)}
                )
                if len(ks) == 2:
                    print(
                        m,
                        t,
                        "frame",
                        round(avg["iid"]["frame_fraction"], 3),
                        "ratio",
                        [
                            (
                                k,
                                round(v["conditional_ratio"], 3),
                                round(v["total_ratio"], 3),
                            )
                            for k, v in avg.items()
                        ],
                    )
            by[m] = rows
        result[str(ks[0])] = by
    (train / f"decomposition-{limit}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("train", type=Path)
    p.add_argument("bank", type=Path)
    p.add_argument("--limit", type=int, default=1600)
    a = p.parse_args()
    run(a.train, a.bank, a.limit)
