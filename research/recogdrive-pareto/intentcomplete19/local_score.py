"""Independent V1 single-plan-equivalent controller replay, with unchanged common reference."""

import sys, pickle, lzma
from core import *
from unittest.mock import patch

sys.path[:0] = [str(BASE / "src"), str(BASE / "prior17"), str(BASE / "request17joint"), str(BASE)]
import score as engine
import broadphase as bp

cache = Path(os.environ.get("V1_CACHE", engine.sc.metrics.parent / "metric_cache_train"))


def setup():
    global rows
    rows = json.loads(raw(BASE / "meta/train103.json"))
    assert [r["token"] for r in rows] == mem("tokens").tolist()
    engine.init()


def drive(i, p, check=False):
    r = rows[i]
    buf = lzma.decompress(raw(cache / r["log"] / "unknown" / r["token"] / "metric_cache.pkl"))
    y, z = engine.simulate(pickle.loads(buf), np.ascontiguousarray(p, dtype="f"))
    if check:
        with patch.object(bp.PDMDrivableMap, "points_in_polygons", bp.nearby):
            a, b = engine.simulate(pickle.loads(buf), np.ascontiguousarray(p, dtype="f"))
        print("difference", float(abs(a - y).max()), float(abs(z - b).max()), flush=True)
    return y[:, [1, 2, 3, 4, 5, 6, 0]], z


if __name__ == "__main__":
    setup()
    paths = load_sta()
    a = np.load(W / "gaps.npy")
    for k in np.r_[a[a[:, 9] == 0, 0], a[:4, 0]]:
        i = int(k)
        p, s, _ = raw_sta(i, paths)
        j = np.flatnonzero(safe(s))[:24]
        t = time.time()
        y, z = drive(i, p[j])
        print("latency", time.time() - t, len(j), "abs", np.abs(y - s[j]).max(0).round(3))
