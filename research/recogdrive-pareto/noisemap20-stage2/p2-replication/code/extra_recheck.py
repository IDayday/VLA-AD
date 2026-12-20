"""Replay all independent extension trajectories and reconcile compact audits."""

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import numpy as np
from original import original, sc, compare
from extension_bank import extra, KEYS, file_sha, index, checkpoint


def replay(bank, name, workers):
    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    root = bank / name
    meta = json.loads((root / "scored.json").read_bytes())
    assert meta["file"] == file_sha(root / "scored.npz")
    assert meta["checkpoint"] == checkpoint(name, 100)[1]
    assert meta["code"] == file_sha(Path(__file__).with_name("extension_bank.py"))
    with np.load(root / "scored.npz") as f:
        ids = f["idx"]
        np.testing.assert_array_equal(ids, extra())
        np.testing.assert_array_equal(f["keys"], KEYS)
        assert index(ids) == meta["hash"]
        p = f["plans"].reshape(len(ids), 256, 8, 3)
        known = (
            f["score"].reshape(len(ids), 256, 7),
            f["F"].reshape(len(ids), 256),
            f["y"].reshape(len(ids), 256),
        )
        flags = f["flags"][:, 1].astype(bool)
        np.testing.assert_allclose(f["pi"].sum(-1), 1.0, atol=1e-6)
    with mp.get_context("fork").Pool(workers, initializer=sc.replay.init) as pool:
        raw = original(pool, ids, p)
        a = compare(raw, known)
        b = pool.map(sc.work, zip(ids, p), chunksize=2)
        c = compare(raw, tuple(np.stack(v) for v in list(zip(*b))[:3]))
    assert a["calls"] == c["calls"] == meta["full_original"]
    assert flags.sum() == meta["flags"][1]
    result = dict(input=meta, raw=a, compact=c)
    (root / "confirmed.json").write_text(json.dumps(result, indent=2) + "\n")
    print(name, a, c)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bank", type=Path)
    p.add_argument("name", choices=("D0", "neg"))
    p.add_argument("--workers", type=int, default=14)
    replay(**vars(p.parse_args()))
