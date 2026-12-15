"""Independent closed-form minimization and native-action certificate checks."""
import numpy as np


DIMS = {"fixed": np.zeros(32, dtype=np.int64),
        "group3": np.tile((0, 1, 2, 2), 8),
        "diag32": np.arange(32, dtype=np.int64)}
RANGES = {"fixed": (1., 1.), "half_double": (.5, 2.), "quarter_quad": (.25, 4.),
          "sixteenth_sixteen": (.0625, 16.)}
PROOF_TOL = 1e-5
ROUNDING_GUARD = 3e-8


def grouped_minimum(cost, counts, low, high):
    long = np.longdouble
    cost = np.asarray(cost, dtype=long)
    counts = np.asarray(counts, dtype=long)
    desired = counts.sum()
    weight = np.full(len(cost), low, dtype=long)
    remainder = desired - np.dot(counts, weight)
    for g in np.argsort(cost / counts, kind="stable"):
        amount = min(remainder, counts[g] * (high - low))
        weight[g] += amount / counts[g]
        remainder -= amount
    if abs(remainder) > 1e-12 or abs(np.dot(counts, weight) - desired) > 1e-12:
        raise ValueError("Normalized bounded weights have no greedy solution")
    return float(np.dot(cost, weight)), np.asarray(weight, dtype=np.float64)


def original_units(points, preferred, other):
    # Independently rebuild from original geometry, not the LP matrix or old optimum.
    points = np.asarray(points, dtype=np.longdouble)
    a, b = points[preferred], points[other]
    h = a - b
    norm = (h * h).sum(axis=1)**np.longdouble(.5)
    if np.any(norm <= 1e-9):
        raise ValueError("Certificate has a degenerate preference edge")
    return h / norm[:, None], (a**2 - b**2) / (2 * norm[:, None])


def closed_lower(points, preferred, other, lam, groups, bounds, lo, hi):
    weights = np.asarray(lam, dtype=np.longdouble)
    if not np.isfinite(weights).all() or np.any(weights < 0) or abs(float(weights.sum()) - 1.) > 1e-10:
        raise ValueError("Certificate must store nonnegative, normalized preference multipliers")
    weights /= weights.sum()
    h, m = original_units(points, preferred, other)
    a, b = weights @ h, weights @ m
    c = b - np.maximum(a * lo, a * hi)
    counts = np.bincount(groups)
    grouped = np.array([c[groups == g].sum() for g in range(len(counts))], dtype=np.longdouble)
    total, w = grouped_minimum(grouped, counts, *bounds)
    return total, grouped.astype(float), w


def original_upper(points, preferred, other, w, z, groups, bounds, lo, hi):
    w = np.asarray(w, dtype=np.longdouble)
    z = np.asarray(z, dtype=np.longdouble)
    if (not np.isfinite(z).all() or not np.isfinite(w).all() or np.any(z < lo) or np.any(z > hi)
            or np.any(w < bounds[0]) or np.any(w > bounds[1])
            or abs(float(np.bincount(groups) @ w) - 32.) > 1e-10):
        raise ValueError("Primal witness must satisfy the box and weight normalization")
    if not len(preferred):
        return 0.
    h, m = original_units(points, preferred, other)
    return float(np.max(m @ w[groups] - h @ (w[groups] * z)))
