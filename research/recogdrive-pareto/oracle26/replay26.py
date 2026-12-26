"""Replay all V1-only additions against V2.2 Log Replay and the original human penalty reference."""

from base26 import R, W, N, SNAP, read, save
import os, sys, time
import numpy as np
import base26 as b
import multiprocessing as mp

sys.path.insert(0, str(SNAP / "gridpilot18"))
import replay as rp
import pandas as pd


def prepare():
    global gt, mask, ids
    b.common()
    gt = pd.read_csv(
        R / "gt18/navtrain_gt_epdms.csv.gz", dtype={"token": str, "prev": str}, keep_default_na=False
    ).sort_values("row")
    assert np.array_equal(b.tokens, gt.token) and np.array_equal(gt.row, np.arange(N))
    mask = read("kind") >= 3
    ids = np.flatnonzero(np.add.reduceat(mask.astype(int), b.off[:-1]))
    assert len(ids) == 15319
    rp.init()


def score(i, audit=False):
    j = np.arange(b.off[i], b.off[i + 1])
    ix = j[mask[j]]
    p = b.plan[ix]
    x = rp.Replay(dict(b.rows[i], i=i, prev=None), b.rows, None, None)
    x.human = gt.iloc[i][["raw_" + key for key in rp.COLUMNS]].to_numpy(float)
    g = np.asarray(x.c.human_trajectory.poses, dtype="f")
    zs, y, m = x.batch(np.concatenate([p, g[None]]))
    expected = gt.iloc[i][rp.COLUMNS].to_numpy(float)
    err = np.max(abs(m[-1] - expected))
    if err > 1.0e-6 or audit:
        z0, y0, m0 = x.official(p[0])
        zs, y, m = x.batch(np.concatenate([p, g[None]]))
        err = max(np.max(abs(m[-1] - expected)), np.max(abs(zs[0] - z0)), np.max(abs(m0 - m[0])))
        if err > 1.0e-6:
            print("scalar", i, float(err), flush=True)
            a = [x.official(q) for q in p]
            return ix, np.array([r[0] for r in a]), np.array([r[2] for r in a]), x.human, err, 1
    return ix, zs[:-1], m[:-1], x.human, err, 0


def block(j):
    f = W / "new" / f"{j:05}.npz"
    if f.exists():
        return
    part = ids[j : j + 32]
    rec = [score(i, audit=j % 1024 == 0 and i == part[0]) for i in part]
    ix, z, m, h, err, fallback = zip(*rec)
    save(
        f,
        rows=part,
        ix=np.concatenate(ix),
        z=np.concatenate(z),
        met=np.concatenate(m),
        human=np.stack(h),
        gt_err=err,
        scalar=fallback,
    )


if __name__ == "__main__":
    prepare()
    (W / "new").mkdir(exist_ok=True)
    print("ready", time.ctime(), flush=True)
    if "check" in sys.argv:
        for i in ids[:5]:
            t = time.time()
            v = score(i, True)
            print(v[2].shape, v[4:], time.time() - t, flush=True)
    else:
        with mp.get_context("fork").Pool(int(os.getenv("WORKERS", "11"))) as pool:
            for j, _ in enumerate(pool.imap_unordered(block, range(0, len(ids), 32))):
                if j % 12 == 0:
                    print(j, time.ctime(), flush=True)
        print("done", time.ctime())
