from core import *
import core
from multiprocessing import get_context


def oldcheck(i):
    g = existing(i)
    return len(g), separated(plan[g]), len(set(core.mapid[g]))


def probe(i):
    p, s, idx = raw_sta(i, paths)
    ok = np.isfinite(p).all((1, 2)) & np.isfinite(s).all(1) & ~out_back(p)
    v = v0[i]
    q = valid(p, v)
    f = ok & fpass(s)
    a = ok & safe(s)
    gt = int(gtkeys[i])
    flags = [f, a, f & q, a & q, ok & (s[:, 0] >= 0.999999) & (s[:, 1] >= 0.999999), ok]
    vals = []
    for b in flags:
        m = p[b]
        vals.extend([len(m), int(separated(m))])
    return [i, len(idx), separated(p[idx]), v, int(passed[gt]), int(core.mask[gt]), *vals]


def shard(f):
    with np.load(io.BytesIO(raw(f))) as d:
        assert np.array_equal(tokens[int(f.stem) : int(f.stem) + len(d["tokens"])], d["tokens"])
        return d["v"], d["origin"], d["city"]


if __name__ == "__main__":
    inputs()
    plan = mem("plan")
    tokens = mem("tokens")
    paths = load_sta()
    gtkeys = mem("expert.ids")
    passed = mem("passed")
    print("load", time.ctime(), flush=True)
    with get_context("fork").Pool(6) as pool:
        count = np.asarray(pool.map(oldcheck, range(N), chunksize=256), "i4")
        data = pool.map(shard, sorted((BASE / "intentfull17/shards").glob("*.npz")))
    v0, orig, city = map(np.concatenate, zip(*data))
    ix = np.flatnonzero(count[:, 1] == 0)
    packed(W / "frozen.npz", ids=ix, count=count, v=v0, origin=orig, city=city)
    print("missing", len(ix), np.bincount(count[:, 2]), time.ctime(), flush=True)
    with get_context("fork").Pool(12) as pool:
        res = []
        for j, z in enumerate(pool.imap_unordered(probe, ix, chunksize=8)):
            res.append(z)
            if j % 2000 == 0:
                print(j, time.ctime(), flush=True)
    a = np.array(sorted(res))
    assert np.array_equal(a[:, 0], ix)
    np.save(W / "gaps.npy", a)
    print(
        "done",
        a.shape,
        [(int((a[:, k] == 0).sum()), int((a[:, k + 1] == 0).sum())) for k in range(6, 18, 2)],
        time.ctime(),
    )
