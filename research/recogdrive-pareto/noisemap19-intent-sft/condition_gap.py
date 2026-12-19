"""Offline epsilon-DDPM diagnostic for ONE fixed scene. Requires only NumPy.

The input trajectories must already be in the model's diffusion coordinates
(e.g. model.norm_odo), and labels must index the same verified plans. The
empirical prior defaults to equal mass per present class, uniform within class.
Only for shared standard Gaussian corruption independent of the label.

    python -B condition_gap.py --bank scene.npz --times 0 20 40 60 80 --out gap.json
    python -B condition_gap.py --demo
    python -B condition_gap.py --self-test

NPZ keys: plans [K,8,3], integer labels [K], alpha_bar [T] (the cumulative
alpha, not its square root), optional weights [K] (joint prior over rows).
Use the Python callback to include H and J. CLI on real inputs reports G only.
Never supply the bank, posterior, or teacher to the deployed planner.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def class_balanced_weights(labels):
    """Each present class receives equal mass, regardless of solver multiplicity."""
    labels = np.asarray(labels)
    if (labels.ndim != 1 or not labels.size or labels.dtype.kind not in "iu"
            or np.any(labels < 0)):
        raise ValueError("Expected nonempty nonnegative integer labels [K]")
    classes, inv, counts = np.unique(labels, return_inverse=True, return_counts=True)
    return 1. / (len(classes) * counts[inv.ravel()])


def _posterior(u, centers, sigma, log_prior, groups):
    """p(class | u) and m_class = E[epsilon | u,class] in the finite bank."""
    eps = (u[:, None, :] - centers[None, :, :]) / sigma
    ll = log_prior[None, :] - .5 * np.einsum("bkd,bkd->bk", eps, eps)
    # Softmax within each class first so even tiny classes have defined means.
    log_mass, means = [], []
    for ix in groups:
        v = ll[:, ix]
        peak = v.max(axis=1)
        w = np.exp(v - peak[:, None])
        total = w.sum(axis=1)
        log_mass.append(peak + np.log(total))
        means.append(np.einsum("bk,bkd->bd", w / total[:, None], eps[:, ix, :]))
    mass = np.stack(log_mass, axis=1)
    mass = np.exp(mass - mass.max(axis=1, keepdims=True))
    return mass / mass.sum(axis=1, keepdims=True), np.stack(means, axis=1)


def _metrics(p, m, f=None):
    """Per corrupted draw. Average over posterior classes and 24 coordinates."""
    def center(v):
        return v - np.sum(p[..., None] * v, axis=1, keepdims=True)

    def energy(v):
        return (p * np.square(v).mean(axis=2)).sum(axis=1)

    dm = center(m)
    g = energy(dm)
    if f is None:
        return {"G": g}
    df = center(f)
    # J equals risk(f_bar) - risk(f_Z). Evaluate without residual-MSE noise.
    return {"G": g, "H": energy(df), "J": g - energy(df - dm)}


def condition_gap(plans, labels, alpha_bar, *, times=None, weights=None,
                  draws=256, batch=32, seed=19, predict=None):
    """Return JSON-safe per-timestep diagnostics with Monte Carlo standard errors.

    predict(u,t,classes) receives a fresh [B,8,3] normalized corrupted array,
    integer schedule index and sorted present class IDs [C]. It must return
    epsilon predictions [B,C,8,3] for the SAME u and observed scene under each
    class, with fixed evaluation weights, no dropout, no CFG, and no clipping.
    Convert framework outputs to CPU NumPy in the wrapper. The callback closes
    over the pre-action context only. Supply the same seed for paired comparisons.

    G measures Bayes epsilon risk reduction from observing the class.
    H is posterior-weighted variance in model predictions across classes.
    J measures benefit over averaging those model predictions using the true
    finite-bank posterior. This comparator is not a trained null-code branch.
    All three are per coordinate. J <= G and may be negative. Uncertainty here
    covers only U sampling within this fixed scene, never across scenes or logs.
    """
    x = np.asarray(plans, dtype=np.float64)
    y = np.asarray(labels)
    default = class_balanced_weights(y)
    if x.shape != (len(y), 8, 3) or not np.isfinite(x).all():
        raise ValueError("Expected finite normalized plans [K,8,3] aligned to labels")
    if not all(isinstance(v, (int, np.integer)) and v > 0 for v in (draws, batch)):
        raise ValueError("draws and batch must be positive integers")
    ab = np.asarray(alpha_bar, dtype=np.float64)
    if (ab.ndim != 1 or not ab.size or not np.isfinite(ab).all() or
            (ab < 0).any() or (ab > 1).any()):
        raise ValueError("Supply actual cumulative signal powers alpha_bar [T] in [0,1]")
    ts = np.arange(len(ab)) if times is None else np.asarray(times)
    if (ts.ndim != 1 or not ts.size or ts.dtype.kind not in "iu" or (ts < 0).any()
            or (ts >= len(ab)).any() or len(np.unique(ts)) != len(ts)):
        raise ValueError("Need distinct integer indices in the supplied schedule")
    if (ab[ts] == 1).any():
        raise ValueError("Omit exact clean endpoint alpha_bar=1 (undefined residual)")
    w = default if weights is None else np.asarray(weights, dtype=np.float64)
    if (w.shape != y.shape or not np.isfinite(w).all() or (w < 0).any()
            or not np.isfinite(w.sum()) or w.sum() <= 0):
        raise ValueError("Need finite nonnegative weights [K] with positive total")
    keep = w > 0
    x, y, w = x[keep].reshape(-1, 24), y[keep], w[keep] / w.sum()
    classes = np.unique(y)
    groups = [np.flatnonzero(y == z) for z in classes]
    log_prior = np.log(w)
    rng = np.random.default_rng(seed)
    # Common draws across timesteps. The draw index and epsilon never enter predict.
    sample = rng.choice(len(y), size=draws, p=w)
    noise = rng.standard_normal((draws, 24))
    rows = []
    for t in ts.tolist():
        sigma = np.sqrt(1. - ab[t])
        centers = np.sqrt(ab[t]) * x
        estimates = []
        for start in range(0, draws, batch):
            sl = slice(start, start + batch)
            u = centers[sample[sl]] + sigma * noise[sl]
            p, m = _posterior(u, centers, sigma, log_prior, groups)
            f = None
            if predict is not None:
                f = np.asarray(predict(u.reshape(-1, 8, 3).copy(), t, classes.copy()),
                               dtype=np.float64)
                if f.shape != (len(u), len(classes), 8, 3) or not np.isfinite(f).all():
                    raise ValueError("predict must return finite epsilons [B,C,8,3]")
                f = f.reshape(m.shape)
            estimates.append(_metrics(p, m, f))
        row = dict(t=t, alpha_bar=float(ab[t]), mc_se={})
        for key in estimates[0]:
            v = np.concatenate([a[key] for a in estimates])
            if not np.isfinite(v).all():
                raise FloatingPointError("Non-finite gap estimates")
            row[key] = float(v.mean())
            row["mc_se"][key] = float(v.std(ddof=1) / np.sqrt(draws)) if draws > 1 else None
        rows.append(row)
    return dict(classes=classes.tolist(), plans=len(y), draws=int(draws), seed=int(seed),
                prior="balanced" if weights is None else "supplied",
                class_mass=[float(w[ix].sum()) for ix in groups], steps=rows)


def _binary():
    # Unit-norm antipodal signals. Coordinate-averaged G = SNR * E[sech²]/24.
    x = np.zeros((2, 8, 3))
    x[:, 0, 0] = [-1., 1.]
    ab = np.array([.99, .9, .75, .5, .25, .1, .01, 0.])

    def oracle(u, t, classes):
        assert classes.tolist() == [2, 3]
        return (u[:, None] - np.sqrt(ab[t]) * x[None]) / np.sqrt(1.-ab[t])

    return x, np.array([2, 3]), ab, oracle


def demo():
    x, y, ab, oracle = _binary()
    return dict(source="synthetic binary Gaussian channel, oracle callback, no model",
                **condition_gap(x, y, ab, draws=4096, batch=256, predict=oracle))


def self_test():
    x, y, ab, oracle = _binary()
    np.testing.assert_allclose(class_balanced_weights([1, 7, 7]), [.5, .25, .25])
    sim = demo()["steps"]
    g = np.array([r["G"] for r in sim])
    assert g[0] < 1.e-6 and g[3] > .01 and g[-1] == 0.
    for k in ("H", "J"):
        np.testing.assert_allclose([r[k] for r in sim], g, atol=1.e-12)
    # Reversing the two conditional outputs preserves energy, destroys alignment.
    rev = condition_gap(x, y, ab, predict=lambda *a: oracle(*a)[:, ::-1])
    for r in rev["steps"]:
        np.testing.assert_allclose([r["H"], r["J"]], [r["G"], -3*r["G"]], atol=1.e-12)
    fixed = condition_gap(x, y, ab, predict=lambda u,t,c: np.repeat(u[:, None], len(c), 1))
    for row in fixed["steps"]:
        np.testing.assert_allclose([row["H"], row["J"]], 0., atol=1.e-12)
    mono = condition_gap(x, y, ab, weights=[0., 1.])
    assert all(row["G"] == 0. for row in mono["steps"])
    dup = condition_gap(x[[0,1,1]], y[[0,1,1]], ab, batch=17)
    np.testing.assert_allclose([r["G"] for r in dup["steps"]],
                               [r["G"] for r in fixed["steps"]], atol=1.e-12)
    # Numerical check of orthogonality identity against direct posterior risk.
    p = np.array([[.15, .6, .25]])
    m = np.arange(6.).reshape(1, 3, 2)
    f = m**2 / 5.
    fbar = np.sum(p[..., None] * f, axis=1, keepdims=True)
    gain = np.sum(p * (((m-fbar)**2 - (m-f)**2).mean(2)), axis=1)
    np.testing.assert_allclose(_metrics(p,m,f)["J"], gain)
    print("PASS: conditional gap, ignored/reversed/oracle, weighted scenes and risk identity")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--demo", action="store_true")
    mode.add_argument("--bank", type=Path)
    cli.add_argument("--times", nargs="+", type=int)
    cli.add_argument("--draws", type=int, default=256)
    cli.add_argument("--batch", type=int, default=32)
    cli.add_argument("--seed", type=int, default=19)
    cli.add_argument("--out", type=Path)
    a = cli.parse_args()
    if a.self_test:
        if not __debug__:
            cli.error("Tests require Python without -O")
        return self_test()
    if a.demo:
        obj = demo()
    else:
        with np.load(a.bank, allow_pickle=False) as bank:
            obj = condition_gap(bank["plans"], bank["labels"], bank["alpha_bar"],
                                weights=bank["weights"] if "weights" in bank else None,
                                times=a.times, draws=a.draws, batch=a.batch, seed=a.seed)
    result = json.dumps(obj, allow_nan=False, indent=2)
    if a.out is None:
        print(result)
    else:
        with a.out.open("x") as stream:
            print(result, file=stream)


if __name__ == "__main__":
    main()
