"""An official validation subset disjoint from the previous paired panels."""

import os
import json
import hashlib
from pathlib import Path
import numpy as np

ROOT = Path(os.environ["P1"])
NAV = Path(os.environ["NAV8"])


def stamp(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def subset():
    split = np.load(ROOT / "design/split.npy")
    g = np.load(ROOT / "design/group.npy")
    hist = np.load(NAV / "split.npy")
    with np.load(ROOT / "curves/20/D0-19/private.npz") as a:
        first = a["row"]
    with np.load(ROOT / "value-study/transfer/100/private.npz") as a:
        second = a["ids"]
    with np.load(ROOT / "router-regression/context.npz") as a:
        fitted = a["ids"]
        tested = a["tests"]
    ids = np.flatnonzero(hist == 3)
    former = g[np.r_[first, second]]
    labs, counts = np.unique(g[ids], return_counts=True)
    assert len(set(former)) == 56 and len(labs) == 5 and len(ids) == 304
    assert sorted(counts) == [17, 65, 66, 69, 87]
    assert (split[ids] == 1).all() and not set(labs) & set(g[split == 0])
    assert not set(labs) & (set(former) | set(g[fitted]) | set(g[tested]))
    np.testing.assert_array_equal(
        ids, np.flatnonzero((split == 1) & ~np.isin(g, former))
    )
    return ids


if __name__ == "__main__":
    g = np.load(ROOT / "design/group.npy")
    s = subset()
    print(
        json.dumps(
            dict(
                frames=len(s),
                logs=5,
                split="unassigned",
                sha=stamp(s),
                sizes=sorted(np.unique(g[s], return_counts=True)[1].tolist()),
            ),
            indent=2,
        )
    )
