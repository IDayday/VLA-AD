"""Classify the actual 10 Hz replay against each local drivable map."""

from split_ic import *
import data19 as d

d.root = old
from run import replay
from events import L
import multiprocessing as mp, lzma, time


def classify(i):
    r = rr[i]
    p = np.asarray(r["target"], "f")
    y, x, c = replay.sim(
        lzma.decompress(replay.retry(lambda: replay.metric(r).read_bytes())), p, False
    )
    assert np.array_equal(d.ok(y), a["valid"][i])
    x = replay.tr.sim.latest[1:, :, :2].copy()
    road = c.drivable_area_map
    ii, jj = road.query(replay.sh.points(x.reshape(-1, 2)), predicate="within")
    result = np.zeros(x.shape[:-1], bool)
    result.ravel()[ii[[road.map_types[j] == L.LANE_CONNECTOR for j in jj]]] = True
    return result


if __name__ == "__main__":
    st = time.monotonic()
    rr = d.rows()
    a = d.cache()
    with mp.get_context("fork").Pool(48, initializer=replay.init) as pool:
        masks = np.stack(pool.map(classify, range(len(rr))))
    np.savez(X / "junction.npz", connector=masks, idx=[r["idx"] for r in rr])
    print(len(rr), time.monotonic() - st)
