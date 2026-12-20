"""Finite-law diagnostic for the SAME policy under four 16-slot proposals.

Reward resampling from the held-out bank is for diagnosis only. No training
or choice of checkpoints uses this diagnostic. Norms use shared 17x8 weights.
"""

from pathlib import Path
import argparse
import json
import numpy as np
from noise_decomposition import load
from held_contrasts import MODELS, SEEDS, policy
from route import K, ARMS, codes
from router_lab import context

STAB = 0.0001


def expected(p, r):
    """Exact per-frame logit gradient before and after group centering."""
    avg = r.mean(-1)
    g = p * (avg - (p * avg).sum(-1, keepdims=True))
    angles = np.eye(8)[None] - p[:, None, :]
    estimates = []
    for arm in ARMS:
        q = p
        if arm == "mixture":
            q = 0.5 * p + 0.5 / 8
        elif arm == "balanced":
            q = np.full_like(p, 1 / 8)
        if arm in ("stratified", "balanced"):
            cdf = np.cumsum(q, -1)
            lo = np.column_stack([np.zeros(len(p)), cdf[:, :-1]])
            j = np.arange(K)[None, :, None]
            law = np.maximum(
                0.0,
                np.minimum(K * cdf[:, None], j + 1) - np.maximum(K * lo[:, None], j),
            )
        else:
            law = np.broadcast_to(q[:, None], (len(p), K, 8))
        np.testing.assert_allclose(law.mean(1), q, atol=1e-12)
        w = (p / q)[..., None] * angles
        mu = law @ w
        np.testing.assert_allclose(mu.sum(1), 0.0, atol=2e-12)
        b = law @ avg[..., None]
        centered = (1.0 - 1.0 / K) * g + (b * mu).sum(1) / (K * K)
        if arm != "stratified":
            np.testing.assert_allclose(
                centered, g if arm == "balanced" else (1.0 - 1.0 / K) * g, atol=1e-12
            )
        estimates.append(centered)
    return g, np.stack(estimates)


def simulate(p, r, seed, n, batch=16):
    assert n % batch == 0
    rng = np.random.default_rng(seed)
    count = len(p)
    sz = (len(ARMS), batch * count, K)
    prob = np.broadcast_to(np.tile(p, (batch, 1)), sz[:2] + (8,))
    slot = (np.arange(sz[0] * sz[1]) * 8).reshape(sz[:2] + (1,))
    order = np.arange(sz[1])[None, :, None] % count
    sums = np.zeros((4, 4, count, 8))
    constant = np.zeros(4)
    small = np.zeros(4)
    for _ in range(n // batch):
        q, z, _ = codes(prob, rng.random(sz))
        v = r[order, z, rng.integers(r.shape[-1], size=sz)].astype(float)
        adv = v - v.mean(-1, keepdims=True)
        sd = np.sqrt((adv * adv).mean(-1, keepdims=True))
        constant += (v.max(-1) == v.min(-1)).mean(1)
        small += (sd < 0.05).mean((1, 2))
        weighted = adv * np.take_along_axis(prob / q, z, axis=-1)
        bins = np.bincount(
            (slot + z).ravel(), weights=weighted.ravel(), minlength=prob.size
        ).reshape(prob.shape)
        grad = (bins - prob * bins.sum(-1, keepdims=True)) / K
        for j, a in enumerate(
            [
                grad,
                grad / (sd + STAB),
                grad / (np.maximum(sd, 0.05) + STAB),
                grad / (np.maximum(sd, 0.20) + STAB),
            ]
        ):
            sums[j] += a.reshape(4, batch, count, 8).sum(1)
    return sums / n, constant * batch / n, small * batch / n


def norm(g):
    return np.linalg.norm(g)


def stats(g, h):
    d = float((h * g).sum() / np.square(g).sum())
    return dict(
        cos=float((h * g).sum() / (norm(g) * norm(h))),
        projected=d,
        size=float(norm(h) / norm(g)),
        residual=float(norm(h - d * g) / norm(h)),
    )


def diagnose(x, p, r, seed, n):
    def full(g):
        return x.T @ g / len(p)

    truth, centered = expected(p, r.astype(float))
    gt = full(truth)
    a, ca, sa = simulate(p, r, [seed, 1], n // 2)
    b, cb, sb = simulate(p, r, [seed, 2], n // 2)
    frame_g, frame_n, floor05, floor20 = (a + b) / 2.0
    result = {}
    for i, k in enumerate(ARMS):
        c = centered[i]
        # Project each expected normalized update on its own EXACT centered
        # direction. Remaining parts within a frame have different directions.
        scale = (c * frame_n[i]).sum(-1) / np.maximum(np.square(c).sum(-1), 1e-24)
        para = scale[:, None] * c
        hn = full(frame_n[i])
        hc = full(c)
        ratio = float(norm(full(frame_g[i]) - hc) / norm(hc))
        half = float(norm(full(a[1, i] - b[1, i])) / (2 * norm(hn)))
        result[k] = dict(
            centered=stats(gt, hc),
            normalized=stats(gt, hn),
            by_frame=stats(gt, full(para)),
            floor05=stats(gt, full(floor05[i])),
            floor20=stats(gt, full(floor20[i])),
            constant=float((ca[i] + cb[i]) / 2),
            small_sd=float((sa[i] + sb[i]) / 2),
            centered_mc_error=ratio,
            within_frame_turn=float(norm(full(frame_n[i] - para)) / norm(hn)),
            normalized_mc_half=half,
        )
    return dict(truth_norm=float(norm(gt)), metrics=result)


def run(train, bank, step, n, replicate):
    keys = [239] if replicate else [91, 137]
    ids, pi, _ = load(bank, "D0", keys)
    x, _ = context(dict(pi=pi.astype(float)))
    result = dict(
        keys=keys,
        frames=len(x),
        replicates=n,
        slots=K,
        stabilizer=STAB,
        step=step,
        models={},
    )
    for m in MODELS:
        other, _, r = load(bank, m, keys)
        np.testing.assert_array_equal(ids, other)
        policies = policy(train, m, step, pi)[:, 0]
        if step == 0:
            np.testing.assert_array_equal(policies[0], policies[2])
            policies = policies[:1]
        rows = {}
        for j, p in enumerate(policies):
            v = diagnose(x, p, r, 34212 + j + 100 * int(replicate), n)
            rows[str(SEEDS[j]) if step else "shared"] = v
            print(
                m,
                step,
                j,
                [
                    (
                        a,
                        round(d["normalized"]["cos"], 4),
                        round(d["centered_mc_error"], 4),
                        round(d["normalized_mc_half"], 4),
                    )
                    for a, d in v["metrics"].items()
                ],
                flush=True,
            )
        result["models"][m] = rows
    (train / f"direction-{step}-{n}-{keys[0]}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("train", type=Path)
    parser.add_argument("bank", type=Path)
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--groups", type=int, default=2048)
    parser.add_argument("--replicate", action="store_true")
    a = parser.parse_args()
    run(a.train, a.bank, a.step, a.groups, a.replicate)
