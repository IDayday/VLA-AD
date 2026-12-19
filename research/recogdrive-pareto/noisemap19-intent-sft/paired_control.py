"""Audit controlled generations, one checkpoint and stratum per NPZ, no private IDs in JSON.

python -B paired_control.py private.npz > summary.json
NPZ: executed and F [scene,key,8], support [scene,8], group [scene].
Each key is an independent trial. Hold the scene AND base noise/innovations
fixed across its eight requests. Request order must be 0..7. F is the joint
feasibility gate after tracking. support is a reference witness mask, never
a planner input. group is the source log. Do not pool training seeds as keys.

Conditioned baselines uniformly rename witnessed requests within each scene,
using the same permutation for all its keys. No simulation is rerun. If n_c
requests feasibly execute c, the exact chance of a match is n_c/m and the
chance of matching distinct a,b is n_a*n_b/(m*(m-1)). Replacing n_c by
the count of requests executing c on ALL keys gives the stable analogue.
These are expectation baselines, not null-hypothesis significance tests.
"""
import argparse
import json
import numpy as np

IDS = np.arange(8)
OUTCOMES = ("both_correct", "unchanged_feasible", "changed_wrong", "any_failure")


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def report(executed, F, support, group):
    y, ok, w, logs = map(np.asarray, (executed, F, support, group))
    _check(y.ndim == 3 and y.shape[-1] == 8 and min(y.shape) > 0, "Need [scene,key,8]")
    n, keys, _ = y.shape
    _check(ok.shape == y.shape and w.shape == (n, 8) and logs.shape == (n,), "Wrong shapes")
    _check(logs.dtype.kind in "iuSU", "Use string or integer group IDs")
    _check(np.isin(ok, [0, 1]).all() and np.isin(w, [0, 1]).all(), "Masks must be binary")
    ok, w = ok.astype(bool), w.astype(bool)
    _check(np.isin(y, range(-1, 8)).all() and (y[ok] >= 0).all(), "Invalid executed label")
    g = np.unique(logs, return_inverse=True)[1].ravel()
    m = w.sum(1)
    multi = m >= 2
    hit = ok & (y == IDS)
    stable = hit.all(1)
    count = (stable & w).sum(1)

    def summary(use, stats):
        """Average over available frames within log, then equally over nonempty logs."""
        z = g[use]
        sizes = np.bincount(z)
        sel = sizes > 0
        result = dict(frames=int(len(z)), logs=int(sel.sum()))
        for name, v in stats.items():
            if not len(z) or v is None:
                result[name] = None
            else:
                total = np.bincount(z, weights=v[use])
                result[name] = float((total[sel] / sizes[sel]).mean())
        return result

    all_match = hit.mean((1, 2))
    chance = ok.mean((1, 2)) / 8
    out = dict(
        keys=keys, scenes=n, logs=int(g.max()+1), no_witness=int((m == 0).sum()),
        single_witness=int((m == 1).sum()), multi_witness=int(multi.sum()),
        aggregation="Equal keys and eligible requests or pairs per frame, then frames per log and logs.",
        null="All 8 for all_requests. Else uniformly permute witnessed requests, fixed across keys.",
        stable="Same request(s) correct on every independent key. Null for a single key.",
        all_requests=summary(np.ones(n, bool), dict(hit=all_match, permutation=chance,
                                                    excess=all_match-chance)),
        classes={}, directed={})
    # Count eligible request slots producing each witnessed class. A label
    # outside support remains a genuine feasible outcome but cannot be matched.
    hist = np.empty(y.shape, dtype=np.int16)
    sustained = np.empty((n, 8), dtype=np.int16)
    valid = ok & w[:, None]
    for c in IDS:
        same = valid & (y == c)
        hist[:, :, c] = same.sum(2)
        sustained[:, c] = same.all(1).sum(1)
        own = hit[:, :, c].mean(1)
        perm = hist[:, :, c].mean(1)/np.maximum(1, m)
        out["classes"][str(c)] = summary(w[:, c], dict(
            hit=own, permutation=perm, excess=own-perm,
            stable=stable[:, c] if keys > 1 else None,
            stable_permutation=sustained[:, c]/np.maximum(1, m) if keys > 1 else None))

    den = np.maximum(1, m*(m-1))
    pooled = {name: np.zeros(n) for name in (*OUTCOMES, "permutation",
                                               "stable_pair", "stable_permutation")}
    raw = {name: 0 for name in OUTCOMES}
    for a in IDS:
        for b in IDS:
            if a == b:
                continue
            use = w[:, a] & w[:, b]
            feasible = ok[:, :, a] & ok[:, :, b]
            correct = hit[:, :, a] & hit[:, :, b]
            unchanged = y[:, :, a] == y[:, :, b]
            parts = (correct, feasible & unchanged, feasible & ~unchanged & ~correct, ~feasible)
            stats = {name: v.mean(1) for name, v in zip(OUTCOMES, parts)}
            counts = {name: int(v[use].sum()) for name, v in zip(OUTCOMES, parts)}
            for name, number in counts.items():
                raw[name] += number
            stats.update(permutation=(hist[:, :, a]*hist[:, :, b]).mean(1)/den,
                         stable_pair=correct.all(1),
                         stable_permutation=sustained[:, a]*sustained[:, b]/den)
            for name, values in stats.items():
                pooled[name] += np.where(use, values, 0.)
            # The two-endpoint partition is symmetric. Directional hit rates
            # additionally show which instruction is too hard to execute.
            stats.update(from_hit=hit[:, :, a].mean(1), to_hit=hit[:, :, b].mean(1))
            if keys == 1:
                stats.update(stable_pair=None, stable_permutation=None)
            row = summary(use, stats)
            row.update(pair_trials=row["frames"]*keys, counts=counts)
            out["directed"][f"{a}->{b}"] = row
    stats = {name: values/den for name, values in pooled.items()}
    stats["excess"] = stats["both_correct"] - stats["permutation"]
    stats["stable_two"] = (count >= 2)
    if keys == 1:
        stats.update(stable_pair=None, stable_permutation=None, stable_two=None)
    result = out["paired"] = summary(multi, stats)
    result.update(pair_trials=int((m*(m-1)).sum())*keys, counts=raw,
                  stable_two_frames=int((count >= 2).sum()) if keys > 1 else None)
    _check(sum(raw.values()) == result["pair_trials"], "Partition lost or duplicated trials")
    return out


def self_test():
    w = np.zeros((5, 8), bool)
    w[:4, :2] = True
    w[4, 0] = True
    g = np.array(["privateA", "privateA", "privateB", "privateC", "privateD"])
    y = np.tile(IDS, (5, 2, 1))
    ok = np.ones_like(y, bool)
    y[1, :, 1] = 0
    y[2, :, :2] = [1, 0]
    ok[3, :, 0] = False
    y[3, :, 0] = -1
    r = report(y, ok, w, g)
    assert "private" not in json.dumps(r, allow_nan=False)
    assert r["paired"]["counts"] == dict.fromkeys(OUTCOMES, 4)
    assert r["paired"]["pair_trials"] == 16 and r["paired"]["stable_two_frames"] == 1
    np.testing.assert_allclose([r["paired"][k] for k in OUTCOMES], [1/6, 1/6, 1/3, 1/3])
    assert r["paired"]["permutation"] == .25 and r["paired"]["stable_permutation"] == .25
    assert r["directed"]["1->0"]["to_hit"] == r["directed"]["0->1"]["from_hit"]
    assert r["classes"]["2"]["hit"] is None
    w[:] = True
    ok[:] = True
    y[:] = IDS
    y[0, 1, :2] = [1, 0]
    t = report(y[:1], ok[:1], w[:1], g[:1])["paired"]
    np.testing.assert_allclose([t["stable_pair"], t["permutation"], t["stable_permutation"]],
                               [30/56, 1/56, 30/(56*56)])
    y[:] = 1
    t = report(y, ok, w, g)
    assert t["all_requests"]["excess"] == 0 and t["paired"]["unchanged_feasible"] == 1
    assert report(y[:, :1], ok[:, :1], w, g)["paired"]["stable_pair"] is None
    assert report(y, ok, ~w, g)["paired"]["frames"] == 0
    print("PASS: partition, log weights, permutation, stable pairs and empty strata")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("npz", nargs="?")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test and __debug__:
        self_test()
    elif args.npz and not args.self_test:
        with np.load(args.npz, allow_pickle=False) as f:
            print(json.dumps(report(f["executed"], f["F"], f["support"], f["group"]),
                             indent=2, allow_nan=False))
    else:
        parser.error("Provide an NPZ file, or run --self-test without -O")
