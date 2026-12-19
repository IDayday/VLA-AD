"""NumPy diagnostics. Rows are *complete* fixed-context loss replicas.
python probe.py                 # synthetic unit checks, no driving data
python probe.py pilot.npz       # see SERVER_CODEX.md for contract
"""
import argparse
from math import comb
import json

import numpy as np


def comparison_chance(n, ns, nl, group):
    """Unbiased under IID sampling. Counts must refer to disjoint, passed behaviours."""
    if min(ns, nl) < 0 or ns+nl > n or not 1 <= group <= n:
        raise ValueError("impossible event counts or group size")
    total = comb(n, group)
    return (total - comb(n-ns, group) - comb(n-nl, group) + comb(n-ns-nl, group))/total


def matched(a, b, c):
    a, b, c = (np.asarray(x, dtype=np.float64) for x in (a, b, c))
    if a.ndim != 2 or not a.size or a.shape != b.shape or a.shape != c.shape:
        raise ValueError("need equally sized nonempty [replica, projection] arrays")
    if not all(np.isfinite(x).all() for x in (a, b, c)):
        raise ValueError("non-finite projection")
    return a, b, c


def dot(x, y):
    return np.einsum("ij,ij->i", x, y)


def contributions(a, twin, iid):
    # iid independent of a and twin conditional on the same fixed batch/state.
    a, b, c = matched(a, twin, iid)
    return np.stack([dot(a-b, a-b), dot(a-c, a-c), dot(a, c), dot(a, a),
                     dot(b, b), dot(c, c)], axis=1)


def measure(stats, cost_ratio=1.):
    if cost_ratio <= 0 or not np.isfinite(cost_ratio):
        raise ValueError("invalid relative cost")
    dc, di, signal, aa, bb, cc = np.mean(stats, axis=0)
    if di <= 0:
        raise ValueError("zero independent variance; ratio undefined")
    v = 2-dc/di
    return dict(twin_over_two_iid=float(v), at_equal_cost=float(v*cost_ratio),
                conditional_noise=float(di/2), split_power=float(signal),
                marginal_energy=[float(aa), float(bb), float(cc)])


def clustered(stats, cluster, cost_ratio=1., repeats=2000):
    """Cluster resampling for independent blocks. Do not put overlapping logs in separate blocks."""
    out = measure(stats, cost_ratio)
    labels = np.asarray(cluster)
    if labels.shape != (len(stats),):
        raise ValueError("one cluster key per row")
    ids, idx = np.unique(labels, return_inverse=True)
    if len(ids) < 2:
        raise ValueError("need independent clusters")
    groups = np.zeros((len(ids), 2))
    np.add.at(groups, idx.ravel(), stats[:, :2])
    rng = np.random.default_rng(190025)
    w = rng.multinomial(len(ids), np.ones(len(ids))/len(ids), size=repeats)
    dc, di = (w @ groups).T
    out["clusters"] = len(ids)
    out["undefined_resamples"] = int(np.sum(di <= 0))
    out["equal_cost_ci95"] = (None if np.any(di <= 0) else
                              np.percentile((2-dc/di)*cost_ratio, [2.5, 97.5]).tolist())
    return out


def paired_tilt(y, yt, h, alpha):
    """One bounded density tilt on the entire random input, h(Tu)=-h(u).
    Pass observable arrays [replica] and fixed signed features [replica, arm].
    Return per-row paired gain contributions; cluster before inference.
    """
    y, yt, h = (np.asarray(x, dtype=float) for x in (y, yt, h))
    if (y.ndim != 1 or yt.shape != y.shape or h.ndim != 2 or h.shape[0] != len(y)
            or not 0 <= alpha < 1 or not np.all(np.abs(h) <= 1)
            or not np.isfinite(y).all() or not np.isfinite(yt).all()):
        raise ValueError("expected finite observables, bounded features and 0<=alpha<1")
    return alpha*.5*(y-yt)[:, None]*h


def draw_tilt(u, tu, h, alpha, rng):
    """Choose one replica BEFORE computing rewards or gradients. h is a single frozen feature."""
    u, tu, h = np.asarray(u), np.asarray(tu), np.asarray(h, dtype=float)
    if (u.shape != tu.shape or h.shape != (len(u),) or not 0 <= alpha < 1
            or not np.all(np.abs(h) <= 1)):
        raise ValueError("invalid raw replicas or features")
    use_u = rng.random(len(h)) < (1+alpha*h)/2
    return np.where(use_u.reshape((-1,) + (1,)*(u.ndim-1)), u, tu)


def toy():
    # One Gaussian location parameter; group-centred standardized reward.
    # Does not approximate the C2 Pareto objective.
    rng = np.random.default_rng(190026)
    u, w = rng.normal(size=(2, 32768, 16))

    def grad(x, b):
        y = x + b * (x**2-1)
        adv = (y-y.mean(1, keepdims=True))/(y.std(1, ddof=1, keepdims=True)+1e-8)
        return np.mean(adv*x, axis=1, keepdims=True)

    out = {}
    for b in (0., .25, 1., 4.):
        a, t, c = (grad(x, b) for x in (u, -u, w))
        out["linear_plus_quadratic_"+str(b)] = measure(contributions(a, t, c))
    assert out["linear_plus_quadratic_0.0"]["twin_over_two_iid"] == 2
    assert out["linear_plus_quadratic_4.0"]["twin_over_two_iid"] < .25

    # Example h=sign(sum u_i) gives P(sum>0)=(1+alpha)/2.
    h = np.sign(u.sum(1))
    z = draw_tilt(u, -u, h, .5, rng)
    empirical = float((z.sum(1) > 0).mean())
    delta = paired_tilt(h > 0, h < 0, h[:, None], .5).mean()
    assert np.isclose(delta, .25) and abs(empirical-.75) < .012
    out["tilt"] = dict(paired_gain=float(delta), sampled_positive=empirical)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("npz", nargs="?")
    parser.add_argument("--cost-ratio", type=float, default=1.)
    args = parser.parse_args()
    if args.npz is None:
        result = toy()
    else:
        with np.load(args.npz, allow_pickle=False) as data:
            result = clustered(contributions(data["a"], data["twin"], data["iid"]),
                               data["cluster"], args.cost_ratio)
    print(json.dumps(result, indent=2, allow_nan=False))
