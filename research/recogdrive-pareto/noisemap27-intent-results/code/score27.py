"""Trusted private replay. One target per trajectory, one output per frame."""

import multiprocessing as mp
import os
import sys
from pathlib import Path

import label
import numpy as np
from export_bridge import cohort


def main(part, workers):
    root = Path(os.environ["OUT"]) / part
    shards = []
    for j in range(16):
        with np.load(root / f"p{j}.npz", allow_pickle=False) as f:
            shards.append(dict(f))
    first = shards[0]
    ids = (
        cohort()[128:]
        if part != "extra"
        else np.load(Path(os.environ["P1"]) / "attribution/e50/frozen/panel-1.npz")[
            "ids"
        ]
    )
    for j, d in enumerate(shards):
        for k in ("keys", "arms", "sig", "world"):
            np.testing.assert_array_equal(d[k], first[k])
        assert int(d["world"]) == 16
        np.testing.assert_array_equal(d["row"], ids[j::16])

    def join(k):
        return np.stack([x[k] for x in shards], 1).reshape(
            len(ids), *first[k].shape[1:]
        )

    p = join("p")
    target = root / "scores.npz"
    assert not target.exists()
    raw = p.reshape(len(ids), -1, 8, 3)
    with mp.get_context("fork").Pool(workers, initializer=label.replay.init) as pool:
        results = []
        for i, y in enumerate(pool.imap(label.execute, zip(ids, raw))):
            results.append(y)
            if i % 64 == 0:
                print(i, len(ids), flush=True)
        scalar = pool.map(
            label.execute, [(ids[0], raw[0, k : k + 1]) for k in (0, 4, 18)]
        )
    np.testing.assert_allclose(
        np.stack(scalar)[:, 0], results[0][[0, 4, 18]], atol=1e-6, rtol=0
    )
    y = np.stack(results).reshape(*p.shape[:-2], 9)
    assert np.isfinite(y).all()
    np.testing.assert_allclose(
        y[..., 0],
        y[..., 1] * y[..., 2] * (5 * y[..., 3] + 5 * y[..., 4] + 2 * y[..., 5]) / 12,
        atol=1e-6,
    )
    with target.open("xb") as f:
        np.savez(
            f,
            y=y,
            row=ids,
            z=join("z"),
            elapsed=join("elapsed"),
            peak=[d["peak"] for d in shards],
            checks=np.stack([d["checks"] for d in shards]),
            keys=first["keys"],
            sig=first["sig"],
            arms=first["arms"],
        )
    print(part, y.shape)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
