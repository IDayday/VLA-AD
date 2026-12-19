import numpy as np


def rectangle(rng):
    # pos H block U V k coordinates
    a = np.empty((6, 2, 2, 2, 2, 6, 24), "f")
    for j, r in enumerate(a):
        r[..., :j, :] = rng.standard_normal((2, 1, 1, 1, j, 24), dtype="f")
        r[..., j, :] = rng.standard_normal((2, 2, 2, 1, 24), dtype="f")
        r[..., j + 1 :, :] = rng.standard_normal((2, 2, 1, 2, 5 - j, 24), dtype="f")
    return a.reshape(96, 6, 8, 3)


def arrays(r, tag, seed):
    rng = np.random.default_rng(1000000 * seed + r["idx"])
    return (
        rectangle(rng)
        if tag == "cross"
        else rng.standard_normal((96, 6, 8, 3), dtype="f")
    )
