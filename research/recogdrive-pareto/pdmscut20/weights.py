"""Read-only counterfactual proposal distributions on fully scored scenes. No training table is changed."""

import numpy as np


def five(scores):
    return (scores[:, [1, 2, 4, 5, 6]] >= 0.999999).all(1)


def balanced(row, cls, keep, n):
    key = row * 8 + cls
    counts = np.bincount(key[keep], minlength=8 * n)
    classes = (counts.reshape(n, 8) > 0).sum(1)
    w = np.zeros(len(row), float)
    w[keep] = 1.0 / (counts[key[keep]] * classes[row[keep]])
    return w


def options(row, cls, scores, motion, n, near=3.0, floor=80.0, main_share=0.8):
    # Score order: PDMS, NC, DAC, EP, TTC, Comfort, DDC. All components in [0,1].
    assert 0 <= main_share <= 1 and np.isin(cls, np.arange(8)).all()
    p = 100 * scores[:, 0]
    valid = five(scores) & motion
    key = row * 8 + cls
    high = np.full(n, -np.inf)
    per = np.full(n * 8, -np.inf)
    np.maximum.at(high, row[valid], p[valid])
    np.maximum.at(per, key[valid], p[valid])
    level = high[row]
    primary = valid & (p >= level - near)
    # In scenes where even the best valid score misses the floor, retain only that best tie.
    primary &= (p >= floor) | (p >= level - 1.0e-10)
    diverse = valid & (p >= per[key] - near) & (p >= floor)
    diverse |= primary
    base = balanced(row, cls, primary, n)
    aux = balanced(row, cls, diverse, n)
    return base, aux, main_share * base + (1.0 - main_share) * aux
