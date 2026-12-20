"""Crossed seed/log contrasts for a one-sample policy after allocation learning."""

import argparse
import os
import json
from pathlib import Path
import numpy as np
from route import distribution, ARMS, SEEDS, CHECKS
from router_lab import context

MODELS = ("D0", "neg")
READOUTS = ("sample", "top1")
METRICS = ("R", "PDMS", "F", "NC", "M", "MP", "F90", "progress", "same")
ROOT = Path(os.environ["P1"])


def weights(train, m, t):
    if t == 0:
        return np.zeros((3, 4, 17, 8))
    values = []
    for seed in SEEDS:
        with np.load(train / m / str(seed) / f"step-{t:04}.npz") as r:
            assert r["step"][-1] == t
            values.append(r["after"][-1])
    return np.stack(values)


def policy(train, m, t, pi):
    x, b = context(dict(pi=pi.astype(float)))
    w = weights(train, m, t)
    p = np.stack([distribution(z, x, b) for z in w])
    assert np.isfinite(p).all() and p.shape == (3, 4, len(pi), 8)
    return p


def bootstrap(n):
    rng = np.random.default_rng(97169)
    s = rng.integers(0, 3, (10000, 3))
    log_draw = rng.integers(0, n, (10000, n))
    sm = np.eye(3)[s].mean(1)
    lm = np.eye(n)[log_draw].mean(1)
    combo = (sm[:, :, None] * lm[:, None, :]).reshape(10000, 3 * n) / (1.0 / 100)

    def paired(x):
        assert x.shape == (3, n, len(METRICS))
        dist = combo @ x.reshape(n * 3, -1)
        lo, hi = np.quantile(dist, [0.025, 0.975], axis=0)
        return {
            name: [float(100 * v), float(a), float(b)]
            for name, v, a, b in zip(METRICS, x.mean((0, 1)), lo, hi)
        }

    return paired


def measure(raw, key_mask):
    table = raw["score"][:, key_mask]
    assert np.isfinite(table).all()
    f = raw["F"][:, key_mask]
    y = raw["y"][:, key_mask]
    np.testing.assert_array_equal(f, (table[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1))
    z = np.arange(8)[None, None, :, None]
    v, nc, ep = [table[..., k] for k in (0, 1, 3)]
    same = y == z
    values = np.stack(
        [v * f, v, f, nc, f * same, f * same * ep, f * (v >= 0.9), ep, same], -1
    )
    return values.mean(axis=(1, 3))


def curves(train, bank, limit, fold, keys, detail=False):
    steps = [t for t in CHECKS if t <= limit]
    assert steps[-1] == limit
    models = {}
    for m in MODELS:
        with np.load(bank / m / "scored.npz") as raw:
            order = np.argsort(raw["idx"])
            models[m] = dict(
                ids=raw["idx"][order],
                pi=raw["pi"][order],
                fold=raw["fold"][order],
                table=measure(raw, np.isin(raw["keys"], keys))[order],
            )
    ids = models["D0"]["ids"]
    np.testing.assert_array_equal(ids, models["neg"]["ids"])
    ref = models["D0"]
    mask = ref["fold"] == fold
    selected = ids[mask]
    assert len(selected) == {1: 128, 2: 256, 3: 620}[fold]
    prior = ref["pi"][mask]
    g = np.load(ROOT / "design/group.npy")
    split = np.load(ROOT / "design/split.npy")
    assert np.all(split[ids] == 1) and not set(g[ids]) & set(g[split == 0])
    logs, ix = np.unique(g[selected], return_inverse=True)
    n = len(logs)
    assert n == {1: 12, 2: 13, 3: 31}[fold]
    proj = np.eye(n)[ix]
    proj = proj / proj.sum(0, keepdims=True)
    full = {}
    for m in MODELS:
        u = models[m]["table"][mask]
        time = []
        for t in steps:
            p = policy(train, m, t, prior)
            selected_prob = np.stack((p, np.eye(8)[p.argmax(-1)]))
            result = np.einsum(
                "rsafm,fmk,fl->raslk", selected_prob, u, proj, optimize=True
            )
            time.append(result)
        full[m] = np.stack(time)
    a = np.stack([full[m] for m in MODELS], 1)
    if detail:
        return a, steps, n
    return summary(a, steps, n, len(selected), keys)


def summary(a, steps, n, frames, keys):
    ci = bootstrap(n)
    assert a.shape == (len(steps), 2, 2, 4, 3, n, len(METRICS))
    assert np.allclose(a[0], a[0, :, :, :1], atol=1e-13)
    mean = a.mean(axis=(4, 5)) * 100
    seeds = a.mean(axis=5) * 100
    main = {}
    for label, endpoint in [
        ("end", a[-1]),
        ("area", np.trapz(a, x=steps, axis=0) / steps[-1]),
    ]:
        effects = {}
        for j, mode in enumerate(READOUTS):
            delta = endpoint[:, j] - endpoint[:, j, :1]
            gain = endpoint[:, j] - a[0, :, j]
            result = {}
            for k, arm in enumerate(ARMS):
                result[arm] = dict(
                    interaction=ci(delta[0, k] - delta[1, k]),
                    between=ci(endpoint[0, j, k] - endpoint[1, j, k]),
                    D0_vs_iid=ci(delta[0, k]),
                    neg_vs_iid=ci(delta[1, k]),
                    D0_vs_start=ci(gain[0, k]),
                    neg_vs_start=ci(gain[1, k]),
                )
            effects[mode] = result
        main[label] = effects
    return dict(
        steps=steps,
        models=MODELS,
        readouts=READOUTS,
        arms=ARMS,
        metrics=METRICS,
        seeds=SEEDS,
        keys=keys,
        n=frames,
        logs=n,
        mean=mean.tolist(),
        seed_means=seeds.tolist(),
        contrasts=main,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("train", type=Path)
    p.add_argument("bank", type=Path)
    p.add_argument("limit", type=int)
    p.add_argument("--all", action="store_true")
    opt = p.parse_args()
    for fold, keys in (
        [(1, [91, 137]), (2, [239]), (2, [91, 137])] if opt.all else [(2, [91, 137])]
    ):
        r = curves(opt.train, opt.bank, opt.limit, fold, keys)
        file = opt.train / f"learn-{opt.limit}-{fold}-{keys[0]}.json"
        file.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
        print("fold", fold, "keys", keys)
        for ix, m in enumerate(MODELS):
            for j, k in enumerate(READOUTS):
                print(
                    m,
                    k,
                    "R",
                    np.round(np.asarray(r["mean"])[[0, -1], ix, j, :, 0], 3).tolist(),
                )
        x = r["contrasts"]["end"]["sample"]["balanced"]
        print({k: np.round(v["R"], 3).tolist() for k, v in x.items()})
