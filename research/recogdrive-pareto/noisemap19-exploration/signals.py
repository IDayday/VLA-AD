"""CPU reference calculations for the C2 linear-in-advantage policy loss.

Each coefficient row corresponds to a scene group. Use the final detached
advantages *after* computing the full microbatch. Keep all non-policy terms.
"""
from itertools import combinations
from math import comb, sqrt

import numpy as np


def binary_grpo(p, group=16):
    """Exact toy, population standard deviation and zero update for constant rewards."""
    if not (0 < p < 1 and isinstance(group, int) and group >= 2):
        raise ValueError("require 0<p<1 and integer G>=2")
    k = np.arange(1, group, dtype=float)
    pr = np.array([comb(group, j)*p**j*(1-p)**(group-j) for j in range(1, group)])
    g = np.sqrt(k*(group-k))/group
    mean, second = float(pr@g), float(pr@(g*g))
    return dict(p=p, group=group, chance=float(pr.sum()), mean=mean,
                second=second, variance=second-mean**2, relative_variance=second/mean**2-1)


def coefficients(adv, labels):
    """Decompose detached coefficients; layouts [scenes, slots]. No torch needed.

    Labels S,L are the distinguished comparable classes. Fails must be FAIL.
    All other names (e.g. OTHER, UNKNOWN) are separate strata. Do not silently
    pool with S, L or FAIL. The method preserves their contribution.
    """
    a = np.asarray(adv, dtype=float)
    b = np.asarray(labels)
    if (a.ndim != 2 or not a.size or a.shape != b.shape or not np.isfinite(a).all()
            or b.dtype.kind != 'U' or np.any(b == '')):
        raise ValueError("finite 2-D advantages and a matching matrix of string labels required")
    parts = {name: np.zeros_like(a) for name in
             ('offset', 'within_target', 'within_other', 'SL', 'between_fail', 'between_other')}
    for i, (v, lab) in enumerate(zip(a, b)):
        parts['offset'][i] = v.mean()
        masks = {x: lab == x for x in np.unique(lab)}
        mu = {x: v[ix].mean() for x, ix in masks.items()}
        for x, ix in masks.items():
            name = 'within_target' if x in ('S', 'L') else 'within_other'
            parts[name][i, ix] = v[ix]-mu[x]
        for x, y in combinations(masks, 2):
            name = ('SL' if {x, y} == {'S', 'L'} else
                    'between_fail' if 'FAIL' in (x, y) else 'between_other')
            d = mu[x]-mu[y]
            parts[name][i, masks[x]] += masks[y].mean()*d
            parts[name][i, masks[y]] -= masks[x].mean()*d
    np.testing.assert_allclose(sum(parts.values()), a, rtol=2e-12, atol=2e-12)
    return parts


def four_way(values, h, alpha):
    """Integrate both independent coins *after* observing all 4 possible updates.

    values[0,0], [0,1], [1,0], [1,1] are ++, +-, -+, -- outcomes, respectively.
    Trailing dimensions may index held-out scenes and metrics. h is fixed
    before evaluating any outcomes. Include full optimizer nonlinearity in values.
    """
    z, signs = np.asarray(values, float), np.asarray(h, float)
    if (z.shape[:2] != (2, 2) or signs.shape != (2,) or not np.isfinite(z).all()
            or not np.all(np.abs(signs) <= 1) or not 0 <= alpha < 1):
        raise ValueError("invalid 2x2 table, two bounded scores, or tilt")
    pi = (1 + alpha*signs[:, None]*np.array([1., -1.])) / 2
    return np.einsum('i,j,ij...->...', pi[0], pi[1], z)


def saturated_step(nparams=3075, lr=1e-4):
    """Approximate magnitude for a freshly reset AdamW first step, ignoring decay."""
    return lr*sqrt(nparams)
