"""Fixed-pool group assignments. Never select, duplicate or delete a trajectory.
These are counterfactual assignment probes, not IID on-policy GRPO estimators.
"""
import numpy as np


def _input(labels, size):
    x = np.asarray(labels)
    if (x.ndim != 1 or not len(x) or x.dtype.kind != "U" or np.any(x == "")
            or not isinstance(size, int) or size < 2 or len(x) % size):
        raise ValueError("supply string labels and groups of equal size >= 2")
    return x


def limits(labels, size=16):
    """Attainable min and max number of groups containing both S and L."""
    x = _input(labels, size)
    s, l = int((x == 'S').sum()), int((x == 'L').sum())
    m = len(x)//size
    lo = int((s+size-1)//size + (l+size-1)//size > m)
    return lo, min(m, s, l)


def dual(labels, index):
    z = np.asarray(labels)[index]
    return int(((z == 'S').any(1) & (z == 'L').any(1)).sum())


def assign(labels, mode, seed, size=16):
    """Return indices [groups, size] within ONE scene. Randomize row and slot order."""
    x = _input(labels, size)
    rng = np.random.default_rng(seed)
    m = len(x)//size
    if mode == 'iid':
        return rng.permutation(len(x)).reshape(m, size)
    if mode == 'placebo':
        # Label counts preserved; no real trajectory-label association.
        x = rng.permutation(x)
        mode = 'mix'
    lo, hi = limits(x, size)
    s, l, rest = [rng.permutation(np.flatnonzero(mask))
                  for mask in (x == 'S', x == 'L', ~np.isin(x, ['S', 'L']))]
    if mode == 'separate':
        # Pack from opposite ends. At most one unavoidable joint group.
        ix = np.concatenate([s, rest, l]).reshape(m, size)
        goal = lo
    elif mode == 'mix':
        ix = np.full((m, size), -1, dtype=int)
        ix[:hi, 0], ix[:hi, 1] = s[:hi], l[:hi]
        ix[ix < 0] = rng.permutation(np.concatenate([s[hi:], l[hi:], rest]))
        goal = hi
    else:
        raise ValueError(mode)
    ix = np.stack([rng.permutation(row) for row in ix[rng.permutation(m)]])
    if dual(x, ix) != goal or not np.array_equal(np.sort(ix.ravel()), np.arange(len(x))):
        raise AssertionError('group assignment invalid')
    return ix
