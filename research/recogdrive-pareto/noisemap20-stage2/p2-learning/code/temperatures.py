"""Separate sharpening of the old policy from changes in the order of requests."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from held_contrasts import ARMS, SEEDS, MODELS, ROOT, policy, bootstrap, measure
from router_lab import context


def entropy(p):
    return -np.sum(p * np.log(np.maximum(p, 1e-100)), axis=-1)


def sharper(b, a):
    v = b[None, None] * a[:, :, None, None]
    num = np.exp(v - v.max(-1, keepdims=True))
    return num / num.sum(-1, keepdims=True)


def observations(epoch):
    ids = []
    ps = []
    for i in range(16):
        with np.load(
            ROOT / "route-value" / str(epoch) / "full" / f"train-{i}.npz"
        ) as r:
            ids.append(r["row"])
            ps.append(r["pi"])
    idx = np.argsort(np.concatenate(ids))[
        np.random.default_rng(230719).choice(8192, 570, replace=False)
    ]
    pi = np.ascontiguousarray(np.concatenate(ps)[idx], dtype=float)
    return pi, hashlib.sha256(pi.tobytes()).hexdigest()


def inverse_temp(train, m, n, epoch):
    obs, checksum = observations(epoch)
    for seed in SEEDS:
        cfg = json.loads((train / m / str(seed) / "config.json").read_bytes())
        assert cfg["observations"] == checksum
    b = context(dict(pi=obs))[1]
    target = entropy(policy(train, m, n, obs)).mean(2)
    left = np.zeros_like(target)
    right = np.full_like(left, 256.0)
    for k in range(58):
        mid = (left + right) / 2
        above = entropy(sharper(b, mid)).mean(-1) > target
        left = np.where(above, mid, left)
        right = np.where(above, right, mid)
    val = (left + right) / 2
    np.testing.assert_allclose(entropy(sharper(b, val)).mean(2), target, atol=1.0e-12)
    return val, target


def analyze(train, bank, n, epoch):
    out = {}
    with np.load(bank / "D0" / "scored.npz") as d:
        prior = d["pi"][np.argsort(d["idx"])]
        ids = d["idx"][np.argsort(d["idx"])]
        held = d["fold"][np.argsort(d["idx"])] == 2
    group = np.load(ROOT / "design/group.npy")[ids[held]]
    _, ix = np.unique(group, return_inverse=True)
    assert len(ix) == 256 and ix.max() == 12
    means = np.eye(13)[ix] / np.bincount(ix)
    ci = bootstrap(13)
    for m in MODELS:
        temp, h = inverse_temp(train, m, n, epoch)
        pi = prior[held].astype(float)
        a = policy(train, m, 0, pi)
        b = policy(train, m, n, pi)
        q = sharper(context({"pi": pi})[1], temp)
        np.testing.assert_array_equal(a.argmax(-1), q.argmax(-1))
        with np.load(bank / m / "scored.npz") as d:
            order = np.argsort(d["idx"])
            np.testing.assert_array_equal(d["idx"][order], ids)
            table = measure(d, np.isin(d["keys"], [91, 137]))[order][held]

        def avg(p):
            return np.einsum("safz,fzm,fl->aslm", p, table, means, optimize=True)

        initial, learned, reference = map(avg, (a, b, q))
        top0, top1 = [avg(np.eye(8)[p.argmax(-1)]) for p in (a, b)]
        switch = np.einsum(
            "saf,fl->asl", (a.argmax(-1) != b.argmax(-1)).astype(float), means
        )
        data = {}
        for i, arm in enumerate(ARMS):
            data[arm] = dict(
                trained_minus_temperature=ci(learned[i] - reference[i]),
                temperature_minus_prior=ci(reference[i] - initial[i]),
                top_change=ci(top1[i] - top0[i]),
                trained_minus_prior=ci(learned[i] - initial[i]),
                top_flipped_pct=100 * float(switch[i].mean()),
                beta=temp[:, i].tolist(),
                entropy=h[:, i].tolist(),
            )
            if i in (0, 3):
                print(
                    m,
                    arm,
                    "flip",
                    round(data[arm]["top_flipped_pct"], 2),
                    "temp",
                    np.round(data[arm]["temperature_minus_prior"]["R"], 3),
                    "residual",
                    np.round(data[arm]["trained_minus_temperature"]["R"], 3),
                )
        out[m] = data
    (train / f"temperature-{n}.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("train", type=Path)
    p.add_argument("bank", type=Path)
    p.add_argument("--limit", type=int, default=1600)
    p.add_argument("--epoch", type=int, default=50)
    opt = p.parse_args()
    analyze(opt.train, opt.bank, opt.limit, opt.epoch)
