"""Exhaustive adjacent-frame extended-comfort matrices. Rows denote earlier plans."""

import multiprocessing as mp
import time, os
import numpy as np
import base26 as b
from base26 import W, save
from dynamics26 import simulate, features, cm, cdist, rp
from initial26 import times

S = 24


def prep():
    global I, ts, plans
    b.common()
    rp.init()
    I = np.load(W / "inputs.npz")["I"]
    ts = times()
    plans = np.array(b.plan)
    assert np.isfinite(plans).all()


def pairs(a, c, z1, z2, check=False):
    e = np.ones((len(a), len(c)), bool)
    close = np.zeros_like(e)
    for j in range(4):
        d = cdist(a[:, j], c[:, j], metric="sqeuclidean")
        e &= d <= 36
        close |= abs(d - 36) < 1e-7
    if close.any():
        l, r = np.where(close)
        e[l, r] = cm.ego_is_two_frame_extended_comfort(z2[r, :-5], z1[l, 5:], np.arange(36) * 0.1)
    sampled = 0
    if check:
        x, y = z1[:6], z2[:9]
        expected = rp.ec(y, x, 5).T
        assert np.array_equal(e[: len(x), : len(y)], expected)
        sampled = expected.size
    return e, sampled, int(close.sum())


def task(k):
    f = W / "edges" / f"{k:05}.npz"
    if f.exists():
        return
    groups = [q["ids"] for q in b.segments[k : k + S]]
    ids = np.concatenate(groups)
    counts = np.diff(b.off)[ids]
    indices = np.concatenate([np.arange(b.off[i], b.off[i + 1]) for i in ids])
    ranges = np.r_[0, np.cumsum(counts)]
    rid = np.repeat(ids, counts)
    z = np.empty((len(indices), 41, 11))
    for j in range(0, len(z), 1024):
        r = slice(j, j + 1024)
        z[r] = simulate(plans[indices[r]], I[rid[r]], ts[rid[r]])
    assert np.isfinite(z).all()
    a = features(z[:, 5:])
    c = features(z[:, :-5])
    pos = 0
    bits = []
    samples = close = total = 0
    for g in groups:
        for step in range(len(g)):
            if step:
                left = slice(ranges[pos - 1], ranges[pos])
                right = slice(ranges[pos], ranges[pos + 1])
                e, s, u = pairs(a[left], c[right], z[left], z[right], check=samples == 0)
                bits.append(np.packbits(e))
                samples += s
                close += u
                total += e.size
            pos += 1
    save(
        f,
        idx=ids,
        bits=np.concatenate(bits) if bits else np.empty(0, "u1"),
        samples=samples,
        close=close,
        total=total,
        plans=len(z),
    )


if __name__ == "__main__":
    (W / "edges").mkdir(exist_ok=True)
    print("init", time.ctime())
    prep()
    print("start", time.ctime())
    with mp.get_context("fork").Pool(int(os.getenv("JOBS", "8"))) as pool:
        for n, _ in enumerate(pool.imap_unordered(task, range(0, len(b.segments), S))):
            if n % 16 == 0:
                print(n, time.ctime(), flush=True)
    print("done", time.ctime())
