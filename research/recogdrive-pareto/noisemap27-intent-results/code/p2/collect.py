"""New training-fold counterfactual draws. Only the masked oracle may read scores."""

import os
import sys
import time
from pathlib import Path

import numpy as np

root = Path(os.environ["OUT"]) / "p2"
keys = list(range(272000, 272016))


def generate(rank):
    import curve
    import extract
    import table
    import torch

    extract.device()
    tokens, train, _ = extract.sample()
    ids = train[:2048][rank::16]
    for name in ["D0", "neg"]:
        path = root / f"{name}-{rank}.npz"
        assert not path.exists()
        actor, digest = table.load(name)
        plans = []
        probs = []
        with torch.inference_mode():
            for j, row in enumerate(ids):
                t = str(tokens[row])
                p, pi = curve.run(actor, curve.read(row, t), t, keys, 0, j == 0)
                assert p.shape == (129, 8, 3)
                plans.append(p[:-1])
                probs.append(pi)
                if j % 32 == 0:
                    print(name, j, time.time(), flush=True)
        extract.write(path, row=ids, keys=keys, pi=probs, p=plans, sha=digest)
        del actor


def score(name):
    import multiprocessing as mp

    import label

    shards = [dict(np.load(root / f"{name}-{i}.npz")) for i in range(16)]
    assert len(set(str(d["sha"]) for d in shards)) == 1
    assert all(d["keys"].tolist() == keys for d in shards)

    def join(k):
        return np.stack([d[k] for d in shards], 1).reshape(
            2048, *shards[0][k].shape[1:]
        )

    ids = join("row")
    assert len(set(ids)) == 2048
    with mp.get_context("fork").Pool(32, initializer=label.replay.init) as pool:
        ys = []
        for i, v in enumerate(pool.imap(label.execute, zip(ids, join("p")))):
            ys.append(v)
            if i % 256 == 0:
                print(name, i, time.time(), flush=True)
    y = np.stack(ys).reshape(2048, 16, 8, 9)
    assert np.isfinite(y).all()
    np.testing.assert_allclose(
        y[..., 0],
        y[..., 1] * y[..., 2] * (5 * y[..., 3] + 5 * y[..., 4] + 2 * y[..., 5]) / 12,
        atol=1e-6,
    )
    with (root / f"{name}.npz").open("xb") as f:
        np.savez(f, row=ids, keys=keys, pi=join("pi"), sha=shards[0]["sha"], y=y)


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score(sys.argv[2])
    else:
        generate(int(sys.argv[1]))
