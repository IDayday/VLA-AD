"""Frozen execution-bank audit. NumPy + stdlib. No policy updates, no GT inputs.

Each private NPZ holds token, log [N] Unicode, pi [N,8], label/F/PDMS/NC
[N,8,16] (requested class, within-class draw), scalar seed and source.
Only realized outcomes enter scoring. No archive support mask is assumed.
The feedback baseline requires a replay evaluator after each request.
"""
import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ARMS = ("top1", "top3", "uniform", "feedback")
FIELDS = ("label", "F", "PDMS", "NC")
K = 16
C = 8
STEPS = (1, 2, 4, 8, 16)
TOL = 1.e-7  # Covers float32 score roundoff at inclusive boundaries.


def read(path):
    with np.load(path, allow_pickle=False) as f:
        a = {k: f[k] for k in ("token", "log", "seed", "source", "pi", *FIELDS)}
    for key, kind in (("seed", "iu"), ("source", "U")):
        if a[key].ndim or a[key].dtype.kind not in kind:
            raise ValueError("invalid scalar " + key)
        a[key] = a[key].item()
    if a["source"] not in ("archive", "ManeuverFlow"):
        raise ValueError("unknown source")
    n = a["token"].size
    for key in ("token", "log"):
        x = a[key]
        if (not n or x.shape != (n,) or x.dtype.kind != "U" or
                (np.char.str_len(np.char.strip(x)) == 0).any()):
            raise ValueError("invalid column " + key)
    if len(np.unique(a["token"])) != n:
        raise ValueError("duplicate token")
    for key in ("pi", *FIELDS):
        x = a[key]
        shape = (n, C) if key == "pi" else (n, C, K)
        if x.shape != shape or x.dtype.kind not in "biuf" or not np.isfinite(x).all():
            raise ValueError("invalid numeric field " + key)
        if key != "label" and ((x < 0).any() or (x > 1).any()):
            raise ValueError("out of range " + key)
    if not np.isin(a["F"], (0, 1)).all():
        raise ValueError("F is not binary")
    a["F"] = a["F"].astype(bool)
    if (a["label"].dtype.kind not in "iu" or not np.isin(a["label"], range(-1, C)).all()
            or (a["label"][a["F"]] < 0).any()):
        raise ValueError("invalid tracked labels")
    for key in ("pi", "PDMS", "NC"):
        a[key] = a[key].astype(float)
    if not np.allclose(a["pi"].sum(1), 1., atol=1e-5, rtol=0):
        raise ValueError("pi must be normalized")
    return a


def validate(banks):
    if len(banks) != 3 or len({b["seed"] for b in banks}) != 3:
        raise ValueError("three distinct generation seeds required")
    ref = banks[0]
    for x in banks[1:]:
        if x["source"] != ref["source"]:
            raise ValueError("cannot mix sources")
        for k in ("token", "log"):
            if not np.array_equal(ref[k], x[k]):
                raise ValueError("same ordered rows required: " + k)
        if not np.allclose(ref["pi"], x["pi"], rtol=0, atol=1.e-6):
            raise ValueError("router mismatch")


def static_requests(pi, arm):
    rank = np.argsort(-pi, kind="stable", axis=1)
    n = len(pi)
    if arm == "uniform":
        return np.tile(np.repeat(np.arange(C), 2), (n, 1))
    if arm == "top1":
        return np.repeat(rank[:, :1], K, axis=1)
    if arm != "top3":
        raise ValueError(arm)
    ids = rank[:, :3]
    mass = np.take_along_axis(pi, ids, axis=1)
    ideal = K * mass / mass.sum(1, keepdims=True)
    quota = np.floor(ideal).astype(int)
    # Equal fractions prefer higher pi then lower class id.
    order = np.argsort(-(ideal - quota), axis=1, kind="stable")
    quota += np.argsort(order, axis=1) < (K - quota.sum(1))[:, None]
    if not np.all(quota.sum(1) == K):
        raise ValueError("bad quota")
    return np.repeat(ids.ravel(), quota.ravel()).reshape(n, K)


def rollout(bank, arm, pi):
    """Read exactly one new entry per scene per iteration, in class-prefix order.

    Identical pi across arms and keys. No A measurements enter B/C scheduling.
    Offline feedback: retry a valid matched near-hit at most twice, else visit
    the next class cyclically in router order. No unselected score is consulted.
    """
    n = len(pi)
    rows = np.arange(n)
    fixed = static_requests(pi, arm) if arm != "feedback" else None
    rank = np.argsort(-pi, axis=1, kind="stable")
    pos = np.zeros(n, int)
    retries = np.zeros(n, int)
    counts = np.zeros((n, C), int)
    out = {k: np.empty((n, K), dtype=bank[k].dtype) for k in FIELDS}
    out["req"] = np.empty((n, K), int)
    for t in range(K):
        j = rank[rows, pos] if fixed is None else fixed[:, t]
        index = counts[rows, j]
        out["req"][:, t] = j
        for k in FIELDS:
            out[k][:, t] = bank[k][rows, j, index]
        counts[rows, j] += 1
        if fixed is None:
            s = out["PDMS"][:, t]
            retry = (out["F"][:, t] & (out["label"][:, t] == j)
                     & (s >= .80 - TOL) & (s <= .98 + TOL) & (retries < 2))
            retries = np.where(retry, retries + 1, 0)
            pos = np.where(retry, pos, (pos + 1) % C)
    if not np.all(counts.sum(1) == K):
        raise ValueError("budget mismatch")
    return out


def per_class(pool, mask):
    actual = pool["label"][:, :, None] == np.arange(C)
    return np.where(actual & mask[:, :, None], pool["PDMS"][:, :, None], -1.).max(1)


def measure(base, pool):
    """Known opportunities use A plus the selected pool only, never other arms."""
    known = base >= 0
    valid_ref = known.any(1)
    prev = base.max(1)
    ok, s = pool["F"], pool["PDMS"]
    best = per_class(pool, ok)
    match = ok & (s >= .90 - TOL) & (pool["req"] == pool["label"])
    eligible = per_class(pool, match) >= 0
    seen_best = np.maximum(prev, np.where(known, best, -1.).max(1))
    new = np.where(~known, best, -1.)
    extra = np.where(valid_ref, np.maximum(0., new.max(1) - seen_best), 0.)
    data = dict(
        requested_classes=(pool["req"][:, :, None] == np.arange(C)).any(1).sum(1),
        executed_classes=(best >= 0).sum(1), feasible_duplicates=ok.sum(1) - (best >= 0).sum(1),
        matched_classes=eligible.sum(1), matched_fraction=match.mean(1),
        attained_classes=(best >= .90 - TOL).sum(1), F=ok.mean(1), NC=pool["NC"].mean(1),
        mean_PDMS=s.mean(1), p05_PDMS=np.quantile(s, .05, axis=1),
        feasible_best_zero_empty=np.maximum(0., best.max(1)), valid=ok.any(1),
        rescue=~valid_ref & ok.any(1), both_empty=~valid_ref & ~ok.any(1),
        new_class=valid_ref & (new >= 0).any(1),
        within_gain=seen_best - prev, new_gain=extra,
        post_known_saturated=valid_ref & (seen_best > .98 + TOL))
    for gap, name in ((.01, "01"), (.02, "02")):
        data["within_" + name] = valid_ref & (seen_best >= np.maximum(.9, prev + gap) - TOL)
        strict = valid_ref[:, None] & (new >= np.maximum(.9, seen_best + gap)[:, None] - TOL)
        data["strict_" + name] = strict.any(1)
    # Default 0.02 is evaluated last.
    return data, dict(executed=best >= 0, matched=eligible, strict=strict)


def by_log(data, group):
    return np.bincount(group, weights=np.asarray(data, float)) / np.bincount(group)


def intervals(columns, weights):
    """Column arrays must be log means. Share one paired bootstrap draw matrix."""
    matrix = np.column_stack(list(columns.values()))
    if len(matrix) == 1:
        return {k: dict(mean=float(v[0]), ci95=None) for k, v in columns.items()}
    ci = np.quantile(weights @ matrix, [.025, .975], axis=0)
    return {k: dict(mean=float(v.mean()), ci95=ci[:, j].tolist())
            for j, (k, v) in enumerate(columns.items())}


def retry_diagnostics(b, c, pi, g, weights):
    """Post-hoc full-bank probes. No resubstitution into schedules.

    U(k) is at-least-one success for a uniformly sampled k-subset of 16,
    exact conditional on the finite bank. It estimates iid performance only
    under conditional iid draws. At k=2 a heterogeneous scene mix can explain
    a gap via Cov(rate_B,rate_C) when independent keys share latent rates.
    """
    def hits(x):
        return x["F"] & (x["PDMS"] >= .90 - TOL) & (x["label"] == np.arange(C)[None, :, None])
    h = np.stack([hits(b), hits(c)])  # keys x scenes x requests x draws
    s = h.sum(-1)
    p, q = s / K
    n = len(pi)
    prefix, u = {}, {}
    for k in STEPS:
        lut = np.array([1. - math.comb(K - j, k) / math.comb(K, k) for j in range(K + 1)])
        u[k] = lut[s].mean(0)
        prefix[k] = h[..., :k].any(-1).mean(0)
    pair_weights = np.broadcast_to((1. / np.bincount(g)[g])[:, None], (n, C))
    def describe(mask):
        w = pair_weights * mask
        if not w.sum():
            return None
        w /= w.sum()
        avg = lambda x: float(np.sum(w * x))
        pb, pc = avg(p), avg(q)
        # Cross-bank means: plug-in estimates depend on finite-bank noise.
        homogeneous = [.5 * (2. - (1 - pb)**k - (1 - pc)**k) for k in STEPS]
        across = avg(p*q)
        within = avg((s*(s-1)).mean(0) / (K*(K-1)))
        return dict(pairs=int(mask.sum()), logs=len(np.unique(g[mask.any(1)])),
                    mean_rate_B=pb, mean_rate_C=pc, mean_extrapolation=homogeneous,
                    observed_prefix=[avg(prefix[k]) for k in STEPS],
                    random_subset_U=[avg(u[k]) for k in STEPS],
                    cross_key_rate_covariance=across - pb*pc,
                    within_pair_minus_cross_key=within - across)
    cuts = [.02, .05, .1, .2, .35, .5]
    bin_id = np.searchsorted(cuts, pi, side="right")
    bins = {}
    for j in range(C):
        for k in np.unique(bin_id[:, j]):
            mask = (np.arange(C) == j) & (bin_id == k)
            bins[f"{j}/{k}"] = describe(mask)
    # Standardize class x confidence bins using the observed log-equal mix.
    denom = float(pair_weights.sum())
    pred = np.zeros(len(STEPS))
    for tag, row in bins.items():
        j, k = map(int, tag.split("/"))
        pred += pair_weights[bin_id[:, j] == k, j].sum() / denom * np.array(row["mean_extrapolation"])
    cols = {}
    for k in STEPS:
        cols[f"prefix_{k}"] = by_log(prefix[k].mean(1), g)
        cols[f"U_{k}"] = by_log(u[k].mean(1), g)
        cols[f"prefix_minus_U_{k}"] = cols[f"prefix_{k}"] - cols[f"U_{k}"]
    return dict(
        use="Post-hoc only. B and C each read 8 x 16 slots, never a 16-slot policy.",
        event="F and label equals requested class and PDMS >= 0.90",
        k=list(STEPS), bin_lower_inclusive=[0., *cuts], bin_keys="requested class / bin index",
        mixing="Equal logs, then frames, then requests. Conditional bin weights renormalize that mass.",
        all_pairs=describe(np.ones_like(pi, bool)), class_confidence_bins=bins,
        binned_mean_extrapolation=pred.tolist(), log_intervals=intervals(cols, weights),
        caveat="In-sample plug-ins are diagnostics, not forecasts. Within-bin heterogeneity, "
               "serial dependence and calibration noise cannot be equated. Covariance is signed.")


def analyze(a, b, c, bootstrap=4000):
    validate((a, b, c))
    if bootstrap < 1:
        raise ValueError("bootstrap count must be positive")
    logs, g = np.unique(a["log"], return_inverse=True)
    g = g.ravel()
    l = len(logs)
    weights = np.random.default_rng(191982).multinomial(l, np.full(l, 1/l), bootstrap) / l
    pi = b["pi"]
    # A is consulted only by the observer. No branch of rollout receives A as feedback.
    base = per_class((ref := rollout(a, "uniform", pi)), ref["F"])
    prev = base.max(1)
    empty, saturated = prev < 0., prev > .98 + TOL
    room = ~(empty | saturated)
    refs = dict(empty=empty, saturated=saturated, room=room)
    report = dict(
        source=a["source"], seeds=[x["seed"] for x in (a, b, c)], scenes=len(g), logs=l,
        metadata=dict(
            budget_per_arm_per_key=K, full_cache_slots_per_scene=3*C*K, bootstrap=bootstrap,
            pairing="Average two keys within frame, then frames within log. Paired log bootstrap.",
            limitations="Seeds must be independently generated upstream. Equal seed metadata rejected. "
                        "Intervals condition on the two draws and one model. Zero counts do not bound rare events.",
            schedule="A: fixed uniform. B/C: top1, top3 largest remainder, uniform 8x2, feedback.",
            feedback="Offline simulator feedback only. Visit by decreasing pi. On F, matched request "
                     "and PDMS in [0.80,0.98] retry at most twice per visit, else cycle to next class.",
            new="Only executed F-passing classes absent from nonempty A. Compare against best seen "
                "class in A plus that same arm/key. Require PDMS >= max(0.90, known best + gap).",
            denominator="All frames, including failures. Empty A contributes zero gain. Rescues separate.",
            tolerance=TOL),
        reference={k: dict(frames=int(v.sum()), rate=float(by_log(v, g).mean())) for k, v in refs.items()},
        arms={}, comparisons={})
    pooled = {}
    for name in ARMS:
        ev = [measure(base, rollout(x, name, pi)) for x in (b, c)]
        v, w = ev[0][0], ev[1][0]
        avg = {k: (v[k].astype(float) + w[k]) * .5 for k in v}
        for k in ev[0][1]:
            overlap = ev[0][1][k] & ev[1][1][k]
            avg["repeat_" + k + "_classes"] = overlap.sum(1)
            avg["repeat_" + k + "_any"] = overlap.any(1)
        pooled[name] = {k: by_log(x, g) for k, x in avg.items()}
        counts = {k: [int(v[k].sum()), int(w[k].sum())] for k in
                  ("rescue", "new_class", "within_02", "strict_02", "strict_01")}
        counts["repeat_strict_any"] = int(avg["repeat_strict_any"].sum())
        counts["repeat_matched_any"] = int(avg["repeat_matched_any"].sum())
        report["arms"][name] = dict(
            frame_counts=counts, log_equal=intervals(pooled[name], weights),
            room_log_equal={k: float(by_log(avg[k][room], np.unique(g[room], return_inverse=True)[1].ravel()).mean())
                            for k in ("strict_02", "within_02", "new_gain", "within_gain", "repeat_strict_any")}
                            if room.any() else None)
    for i, high in enumerate(ARMS):
        for low in ARMS[:i]:
            report["comparisons"][high + "-" + low] = intervals(
                {k: v - pooled[low][k] for k, v in pooled[high].items()}, weights)
    from retry_decision import counterfactual
    report["retry_or_switch"] = counterfactual((b, c), pi, g, weights)
    report["retry"] = retry_diagnostics(b, c, pi, g, weights)
    return report


def self_test():
    """Budget, unseen slots, independent seeds, reference, threshold and retry tests."""
    with TemporaryDirectory() as temp:
        path = Path(temp) / "one.npz"
        def get(**kw):
            z = dict(seed=10, source="archive", token=np.array(list("abcde")),
                     log=np.array(list("xxxxy")), pi=np.full((5,C), 1/C),
                     label=np.broadcast_to(np.arange(C)[None,:,None], (5,C,K)),
                     F=np.ones((5,C,K), bool), NC=np.ones((5,C,K)), PDMS=np.full((5,C,K), .8))
            np.savez(path, **(z | kw))
            return read(path)
        def rejects(fn):
            try:
                fn()
            except ValueError:
                return
            raise AssertionError("invalid input passed")
        a, b, c = get(), get(seed=11), get(seed=12)
        rejects(lambda: validate([a,b,b]))
        rejects(lambda: validate([a,b,get(seed=12, source="ManeuverFlow")]))
        rejects(lambda: validate([a,b,get(seed=12, token=np.array(list("eabcd")))]))
        rejects(lambda: validate([a,b,get(seed=12, pi=np.tile(np.eye(8)[0], (5,1)))]))
        rejects(lambda: get(label=np.full((5,C,K), -1)))
        rejects(lambda: get(token=np.array(list("abcda"))))
        rejects(lambda: get(F=np.ones((5,C,K-1))))
        pi = a["pi"]
        np.testing.assert_array_equal(np.bincount(static_requests(pi,"top3")[0]), [6,5,5])
        np.testing.assert_array_equal(np.bincount(static_requests(pi,"uniform")[0]), np.full(C,2))
        for arm in ARMS:
            orig = rollout(b, arm, pi)
            # Poison every unqueried outcome. The trace must stay byte-for-byte identical.
            other = {k: v.copy() for k, v in b.items() if k in FIELDS}
            for i, row in enumerate(orig["req"]):
                quota = np.bincount(row, minlength=C)
                assert sum(quota) == K
                mask = np.arange(K)[None, :] >= quota[:, None]
                other["F"][i][mask] = False
                other["label"][i][mask] = -1
                other["PDMS"][i][mask] = 1
                other["NC"][i][mask] = 0
            for k, value in rollout(other, arm, pi).items():
                np.testing.assert_array_equal(value, orig[k])
        np.testing.assert_array_equal(rollout(b, "feedback", pi)["req"][0,:4], [0,0,0,1])
        b["F"][0,0,0] = False
        assert rollout(b, "feedback", pi)["req"][0,1] == 1
        b["F"][:] = True
        # A has only actual class 0, except row 0 (empty) and row 1 (saturated).
        a["label"][:] = 0
        a["F"][0] = False
        a["PDMS"][1] = .99
        # New 0.95 cannot beat within 0.94 by .02, even though it beats A.
        for x in (b, c):
            x["PDMS"][:,0] = .94
            x["PDMS"][:,1] = .95
            x["PDMS"][3:,2] = .96
        c["label"][3,2] = 3  # different strict class on the second key
        out = analyze(a,b,c,bootstrap=50)
        y = out["arms"]["uniform"]
        assert y["frame_counts"]["rescue"] == [1,1]
        assert y["frame_counts"]["strict_02"] == [2,2]
        assert y["frame_counts"]["repeat_strict_any"] == 1
        assert y["log_equal"]["repeat_strict_any"]["mean"] == .5
        assert out["reference"]["saturated"]["frames"] == 1
        # Ensure A outcomes do not enter the retry probe, and log-weighting is correct.
        for x in (b,c):
            x["label"][:] = np.arange(C)[None,:,None]
            x["PDMS"][:4] = 0.
            x["PDMS"][4] = 1.
        diag = analyze(a,b,c,bootstrap=50)["retry"]["all_pairs"]
        np.testing.assert_allclose(diag["random_subset_U"], [.5]*5)
        np.testing.assert_allclose(diag["observed_prefix"], [.5]*5)
        assert diag["mean_extrapolation"][1] == .75
        assert diag["cross_key_rate_covariance"] == .25
        for x in (b,c):
            x["PDMS"][:] = 0.
            x["PDMS"][:,:,0] = 1.
        diag = analyze(a,b,c,bootstrap=50)["retry"]["all_pairs"]
        np.testing.assert_allclose(diag["random_subset_U"], np.array(STEPS)/16)
        np.testing.assert_allclose(diag["observed_prefix"], 1.)
        json.dumps(out, allow_nan=False)
    print("PASS: bank checks, 16-slot prefixes, unseen-score isolation, adaptive feedback, "
          "same-class replication, strict gains, log weighting, U-statistics")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("reference", "first", "second", "out"):
        p.add_argument("--" + arg, type=Path)
    p.add_argument("--bootstrap", default=4000, type=int)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        return self_test()
    if any(x is None for x in (args.reference, args.first, args.second, args.out)):
        p.error("need --reference --first --second and --out")
    out = analyze(read(args.reference), read(args.first), read(args.second), args.bootstrap)
    encoded = json.dumps(out, allow_nan=False, indent=2) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        f.write(encoded)
    print(f"Wrote {out['scenes']} scenes from {out['logs']} logs. No private IDs written.")


if __name__ == "__main__":
    main()
