"""Audit the full V1 log references from the frozen execution replay."""

import os, sys, json, io, time
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
BANK = BASE / "intentcomplete19"
sys.path.insert(0, str(BANK))
from core import raw, packed, mem, L
from dataset import NavTrain8

W = HERE / "private"
W.mkdir(mode=0o700, exist_ok=True)
N = 103288
DESIGN = Path(os.environ.get("SFT_DESIGN", BASE / "dual19/private/p1/design"))


def table(name):
    return np.load(DESIGN / (name + ".npy"), allow_pickle=False, mmap_mode="r")


def load(i):
    with np.load(io.BytesIO(raw(L / "execution" / f"{i:06}.npz"))) as d:
        g, src, q, off = (d[k] for k in ["group", "source", "score", "offset"])
        chosen = src == 5
        assert np.array_equal(np.diff(np.r_[0, np.cumsum(chosen)][off]), np.ones(len(off) - 1))
        assert np.array_equal(g[chosen], gtid[i : i + len(off) - 1])
        return q[chosen]


def verify(q):
    score, nc, dac, ep, ttc, com, ddc = q.T
    error = np.max(np.abs(score - nc * dac * (5 * ep + 5 * ttc + 2 * com) / 12))
    assert error < 1e-6 and np.isfinite(q).all() and q.min() >= 0 and q.max() <= 1.000001
    return error


def summarize(q):
    verify(q)
    f = np.all(q[:, [1, 2, 4, 5, 6]] >= 0.999999, axis=1)
    return dict(
        count=len(q),
        mean=(q.mean(0) * 100).tolist(),
        f_count=int(f.sum()),
        f_mean=float(q[f, 0].mean() * 100),
        quantile=np.percentile(100 * q[:, 0], [0, 1, 5, 10, 25, 50, 75, 90, 100]).tolist(),
        below={str(t): int(np.sum(q[:, 0] < t / 100)) for t in [70, 75, 80, 85, 90, 95, 98]},
    )


if __name__ == "__main__":
    gtid = mem("expert.ids")
    rows = json.loads(raw(BASE / "meta/train103.json"))
    assert (
        [r["token"] for r in rows]
        == mem("tokens").tolist()
        == NavTrain8(split="navtrain_all").array("tokens").tolist()
    )
    assert np.array_equal(table("gt"), mem("plan")[gtid]) and np.array_equal(
        table("gt"), np.array([r["gt"] for r in rows], "f")
    )
    with ThreadPoolExecutor(8) as pool:
        gt = np.concatenate(list(pool.map(load, range(0, N, 128))))
    assert gt.shape == (N, 7)
    fold = table("split")
    assert np.bincount(fold).tolist() == [85109, 18179]
    packed(W / "gt.npz", gt=gt)
    out = {
        name: summarize(gt[m])
        for name, m in [("all", np.ones(N, bool)), ("train", fold == 0), ("val", fold == 1)]
    }
    (W / "truth.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["all"]), flush=True)
