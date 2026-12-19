"""Shard the unscored NavTrain frames across CPU workers, checkpointing every 64 rows."""

from replay_sample import *
from concurrent.futures import ThreadPoolExecutor
from ground_truth import verify
from unittest.mock import patch
import pickle, lzma
import broadphase as bp
import local_score as sc
from core import mem


def one(i):
    a, b = off[i : i + 2]
    p = np.concatenate([ref[i : i + 1], plan[a:b]])
    r = sc.rows[i]
    buf = lzma.decompress(raw(sc.cache / r["log"] / "unknown" / r["token"] / "metric_cache.pkl"))
    with patch.object(bp.PDMDrivableMap, "points_in_polygons", bp.nearby):
        q, _ = sc.engine.simulate(pickle.loads(buf), p)
    check = i % 256 == 0 or i < 3
    if check:
        expected, _ = sc.engine.simulate(pickle.loads(buf), p)
        err = np.max(np.abs(expected - q))
        assert err < 1e-6, err
    assert q.shape == (b - a + 1, 7)
    verify(q)
    delta = np.abs(q[0] - truth[i])
    if delta.max() >= 1e-6:
        alt, _ = sc.engine.simulate(pickle.loads(buf), p[:1])
        assert np.max(abs(alt - truth[i])) < 1.0e-6, delta
        print("GT batch difference", float(delta.max()), flush=True)
    return q[1:].astype("f"), delta, check


def shard(j):
    out = dest / f"{j:05}.npz"
    if out.exists():
        return 0
    rows = missing[j : j + 64]
    items = [one(i) for i in rows]
    packed(
        out,
        rows=rows,
        score=np.concatenate([x[0] for x in items]),
        delta=np.stack([x[1] for x in items]).max(0),
        checks=np.sum([x[2] for x in items]),
    )
    return len(rows)


if __name__ == "__main__":
    sc.setup()
    ds = NavTrain8(split="navtrain_all")
    plan = ds.array("plan")
    off = ds.array("offset")
    ref = np.array([r["gt"] for r in sc.rows], "f")
    assert np.array_equal(mem("tokens"), ds.array("tokens"))
    truth = np.load(W / "gt.npz")["gt"]
    dest = W / "scores"
    dest.mkdir(exist_ok=True)
    missing = np.setdiff1d(np.arange(N), indices())
    node = sys.argv[1]
    if sys.argv[2] == "check":
        for k in (0, 1, 2, 2000):
            t = time.time()
            scores, delta, _ = one(k)
            print(len(scores), float(delta.max()), time.time() - t, flush=True)
        sys.exit()
    todo = list(range(0, len(missing), 64))
    if node in ("a", "b"):
        todo = todo[int(node == "b") :: 2]
    todo = [j for j in todo if not (dest / f"{j:05}.npz").exists()]
    print("todo", len(todo), time.ctime())
    with get_context("fork").Pool(int(sys.argv[2])) as pool:
        for k, x in enumerate(pool.imap_unordered(shard, todo)):
            if k % 20 == 0:
                print(k + 1, len(todo), time.ctime(), flush=True)
    print("complete", time.ctime())
