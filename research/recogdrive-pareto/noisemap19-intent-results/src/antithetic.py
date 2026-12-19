"""Positive and four negative rollouts, coupled only inside a frame."""

import numpy as np

positions = [0, 4]
couples = ["shared", "independent", "even_step", "permuted"]
spec = {
    "pilotpairs": (45100, 1, 4),
    "dictionary": (45200, 3, 2),
    "reference": (45300, 1, 16),
    "assessment": (45400, 1, 12),
}


def draws(idx, tag):
    key, seeds, n = spec[tag]
    a = []
    for s in range(seeds):
        g = np.random.default_rng((key + s) * 1000000 + idx)
        y = []
        for j in positions:
            x = g.standard_normal((n, 6, 24), dtype="f")
            v = g.standard_normal(x.shape, dtype="f")
            minus = x.copy()
            minus[:, j] *= -1
            independent = minus.copy()
            independent[:, j + 1 :] = v[:, j + 1 :]
            even = minus.copy()
            even[:, j + 1 :: 2] = v[:, j + 1 :: 2]
            perm = minus.copy()
            perm[:, j + 1 :] = np.roll(x[:, j + 1 :], 1, axis=0)
            y.append(np.stack([x, minus, independent, even, perm], 1))
        a.append(np.stack(y))
    return np.stack(a)


def basis(d=24):
    g = np.random.default_rng(59052 + d)
    axes = np.eye(d)
    one = np.zeros(d)
    one[::3] = 1
    a = [
        one,
        -one,
        axes[0],
        -axes[0],
        axes[-3],
        -axes[-3],
        g.normal(size=d),
        g.normal(size=d),
    ]
    a.extend(axes[1:])
    a.extend(-axes[1:])
    a = a[:54]
    while len(a) < 64:
        z = g.normal(size=d)
        if len(a) % 2:
            z = z[g.permutation(d)]
        else:
            z[1::2] = 0
        a.append(z)
    a = np.array(a)
    return a / np.linalg.norm(a, axis=1, keepdims=True)
