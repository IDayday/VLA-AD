"""Exact finite-bank routing control for P2. No simulator or P1 weights used here.

The model sees only the public planner's pre-action route logits. The trainer
receives 16 scalar rewards per chosen scene per step. Full enumeration is
reserved for diagnostics. This is a contextual bandit, not denoising GRPO.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from p2_schedule import read

ARMS = ("iid", "stratified", "mixture", "balanced")


def context(bank):
    p = np.maximum(bank["pi"], 1e-5)
    logits = np.log(p / p.sum(1, keepdims=True))
    # Frozen prior plus linear residual on bounded observable features.
    x = np.column_stack([np.ones(len(p)), p, np.clip(logits, -8., 0.) / 8.])
    return x, logits


def policy(x, base, w):
    logits = base + x @ w
    exp = np.exp(logits - logits.max(1, keepdims=True))
    return exp / exp.sum(1, keepdims=True)


def exact(x, p, reward):
    v = reward.mean(2)
    return x.T @ (p * (v - (v*p).sum(1, keepdims=True))) / len(p)


def estimate(arm, x, p, rewards, labels, u, draw, baseline):
    """With-replacement draws from the finite conditional pool. No oracle baseline."""
    n, slots = u.shape
    if slots != 16 or arm not in ARMS:
        raise ValueError("Expected a 16-query protocol")
    q = p if arm in ("iid", "stratified") else (
        .5 * p + .5 / 8 if arm == "mixture" else np.full_like(p, 1./8))
    cdf = q.cumsum(1)
    cdf[:, -1] = 1.
    # Deterministic stratum order with independent uniforms. The average over
    # all strata has law q even when individual slots have different marginals.
    if arm in ("stratified", "balanced"):
        u = (np.arange(slots) + u) / slots
    k = (u[:, :, None] >= cdf[:, None]).sum(2)
    idx = np.arange(n)[:, None]
    r = rewards[idx, k, draw]
    y = labels[idx, k, draw]
    importance = p[idx, k] / q[idx, k]
    weight = importance * (r - baseline)
    suffix = np.zeros_like(p)
    np.add.at(suffix, (idx, k), weight)
    grad = x.T @ (suffix - p * suffix.sum(1, keepdims=True)) / (n * slots)
    useful = (r >= .90) & (k == y)
    seen = np.zeros_like(p, dtype=bool)
    seen[useful.nonzero()[0], k[useful]] = True
    return grad, np.array([r.max(1).mean(), seen.sum(1).mean(), np.mean(importance**2)])


def run(train, test, seed, steps, batch, rate, baseline, trials):
    if any(b["source"] != "ManeuverFlow" for b in (train, test)):
        raise ValueError("Require the public policy, not the archive positive control")
    for name in ("log", "token"):
        if set(train[name]) & set(test[name]):
            raise ValueError("No shared source logs or frames between folds")
    x, a = context(train)
    xt, at = context(test)
    r = np.where(train["F"], train["PDMS"], 0.)
    rt = np.where(test["F"], test["PDMS"], 0.)
    # Fixed task with an independent evaluation bank; exact conditional expectation.
    def eval_at(w, step):
        p = policy(xt, at, w)
        k = p.argmax(1)
        i = np.arange(len(p))
        def metrics(y):
            return [float((p*y.mean(2)).sum(1).mean()), float(y[i, k].mean())]
        return dict(updates=step, slots=step*batch*16,
                    expected_and_top1_reward=metrics(rt),
                    expected_and_top1_F=metrics(test["F"]),
                    expected_and_top1_NC=metrics(test["NC"]))

    out = {}
    for arm in ARMS:
        rng = np.random.default_rng(seed)
        w = np.zeros((x.shape[1], 8))
        curve = [eval_at(w, 0)]
        # Fixed-start gradient diagnostic at the same x, p, and estimand.
        fixed = np.random.default_rng(seed + 9301)
        idx = fixed.integers(len(x), size=batch)
        p = policy(x[idx], a[idx], w)
        ref = exact(x[idx], p, r[idx])
        def draw(generator, indices, probs):
            return estimate(arm, x[indices], probs, r[indices], train["label"][indices],
                            generator.random((batch, 16)), generator.integers(16, size=(batch, 16)),
                            baseline)
        estimates, costs = zip(*(draw(fixed, idx, p) for _ in range(trials)))
        gs = np.asarray(estimates)
        var = float(gs.var(axis=0, ddof=1).sum())
        # No exact gradients or held-out outcomes are used in training.
        for t in range(1, steps + 1):
            ix = rng.integers(len(x), size=batch)
            g, _ = draw(rng, ix, policy(x[ix], a[ix], w))
            w += rate * g
            if t in (1, 50, 200, 400, 800, 1600, steps) or t % max(1, steps//20) == 0:
                curve.append(eval_at(w, t))
        xx = np.array([v["updates"] for v in curve])
        yy = np.array([v["expected_and_top1_reward"] for v in curve])
        auc = (np.diff(xx) @ ((yy[:-1] + yy[1:]) / 2)) / steps
        out[arm] = dict(fixed_grad_sq=float((ref**2).sum()), fixed_variance=var,
                        mean_error_sq=float(((gs.mean(0)-ref)**2).sum()),
                        fixed_best_usefulClasses_meanSquaredWeight=np.mean(costs, 0).tolist(),
                        curve=curve, normalized_auc=auc.tolist())
    return out


def self_test():
    rng = np.random.default_rng(73)
    n = 10
    def dataset(fold):
        ids = np.asarray([fold+str(i) for i in range(n)])
        return dict(source="ManeuverFlow", token=ids, log=ids, pi=rng.dirichlet(np.ones(8), n),
                    PDMS=rng.random((n, 8, 16)), NC=np.ones((n,8,16)), F=np.ones((n, 8, 16), bool),
                    label=np.broadcast_to(np.arange(8)[None, :, None], (n, 8, 16)))
    a, b = dataset("t"), dataset("e")
    out = run(a, b, 12, 30, 6, .3, .5, 1500)
    for m in out.values():
        assert m["mean_error_sq"] < 12 * m["fixed_variance"] / 1500
        assert m["curve"][-1]["slots"] == 30*6*16
    y = run(a, dict(b, PDMS=np.zeros_like(b["PDMS"])), 12, 30, 6, .3, .5, 100)
    assert all(t["normalized_auc"] == [0., 0.] for t in y.values())
    try:
        run(a, a, 12, 1, 6, .3, .5, 10)
    except ValueError:
        print("Passed exact gradient, matched budget, held-out scoring and split checks")
        return
    raise AssertionError("log leakage")


def main():
    ap = argparse.ArgumentParser()
    for name in ("train", "test", "out"):
        ap.add_argument("--"+name, type=Path)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--trials", type=int, default=128)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--rate", type=float, default=.1)
    ap.add_argument("--baseline", type=float, default=.7)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if (not all([args.train, args.test, args.out]) or min(args.steps, args.batch) <= 0
            or args.trials < 2 or args.out.exists()):
        ap.error("Require positive budgets, train/test and a fresh output file")
    a, b = read(args.train), read(args.test)
    results = {str(seed): run(a, b, seed, args.steps, args.batch, args.rate,
                              args.baseline, args.trials) for seed in (19, 37, 71)}
    with args.out.open("x") as f:
        json.dump(dict(train_n=len(a["pi"]), test_n=len(b["pi"]), trials=args.trials,
                       rate=args.rate, baseline=args.baseline, batch=args.batch,
                       steps=args.steps, runs=results), f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
