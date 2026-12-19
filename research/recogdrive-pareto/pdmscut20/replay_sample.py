"""Single-reference NavTrain replay for every trajectory in a simple random sample of frames."""

import os, sys, time, json, io
from pathlib import Path
import numpy as np
from multiprocessing import get_context

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
BANK = BASE / "intentcomplete19"
sys.path.insert(0, str(BANK))
from dataset import NavTrain8
from core import raw, packed, mem
import local_score

W = HERE / "private"
W.mkdir(exist_ok=True, mode=0o700)
N = 103288
SEED = 20261220
SAMPLE = 4096


def indices():
    return np.random.default_rng(SEED).choice(N, SAMPLE, replace=False)


def chunk(k):
    f = W / "replay" / f"{k:04}.npz"
    if f.exists():
        return k
    part = ids[k : k + 16]
    refs = []
    for i in part:
        a, b = off[i : i + 2]
        p = np.concatenate([gt[i : i + 1], plan[a:b]])
        q, _ = local_score.drive(i, p)
        assert np.isfinite(q).all() and q.shape == (b - a + 1, 7)
        refs.append(q[:, [6, 0, 1, 2, 3, 4, 5]])
    packed(f, frame=part, gt=np.stack([x[0] for x in refs]), score=np.concatenate([x[1:] for x in refs]))
    return k


if __name__ == "__main__":
    local_score.setup()
    ds = NavTrain8(split="navtrain_all")
    plan = ds.array("plan")
    off = ds.array("offset")
    gt = np.asarray([r["gt"] for r in local_score.rows], "f")
    assert np.array_equal(mem("plan")[mem("expert.ids")], gt)
    assert np.array_equal(mem("tokens"), ds.array("tokens"))
    (W / "replay").mkdir(exist_ok=True)
    ids = indices()
    print("start", len(ids), np.diff(off)[ids].sum(), time.ctime(), flush=True)
    with get_context("fork").Pool(int(os.environ.get("WORKERS", "12"))) as pool:
        for j, k in enumerate(pool.imap_unordered(chunk, range(0, len(ids), 16))):
            if j % 16 == 0:
                print(j + 1, time.ctime(), flush=True)
    print("done", time.ctime())
