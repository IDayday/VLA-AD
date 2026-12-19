"""Crosswalk to the authoritative private group IDs of intentcoverage19."""
from pathlib import Path
import hashlib, json, os
import numpy as np
import maneuvers as mf

N = 103288
B = Path(os.environ["BANK_ROOT"])
W = Path(os.environ["LABEL_ROOT"])
C = Path(os.environ["INTENT_CACHE"])
I = B / "intentcoverage19/local"
ORDER = ("grid", "archive", "full", "behavior", "interaction", "v1", "sta", "expert")


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ids(k):
    return np.load(C / (k + ".ids.npy"))


def tab(k):
    return np.load(C / (k + ".table.npy"), mmap_mode="r")


def motion(p):
    a = np.asarray(p, "d")
    ds = np.linalg.norm(mf.increments(a), axis=-1)
    s = ds.cumsum(1)
    return np.column_stack(
        (
            np.linalg.norm(a[:, -1, :2] - a[:, 0, :2], axis=1),
            np.rad2deg(a[:, :, 2].mean(1)),
            ds[:, 4:].mean(1) - ds[:, :4].mean(1),
            s[:, 1::2],
            s[:, 3] - 0.5 * s[:, 7],
            a[:, -1, 1],
            np.rad2deg(a[:, -1, 2]),
        )
    ).astype("f")


def index():
    s = read(Path(os.environ["PILOT82"]) / "samples.json")
    rows = read(B / "meta/train103.json")
    assert len(rows) == N == len(set(r["token"] for r in rows))
    assert not {r["token"] for r in rows}.intersection(
        r["token"] for r in read(B / "meta/test_s0.json")
    )
    log = lambda r: r["log"].rsplit("_", 2)[0]
    fold = {}
    for k, j in [("pilot", 0), ("fit", 0), ("cal", 1), ("eval", 2)]:
        for r in s[k]:
            assert fold.setdefault(log(r), j) == j
            assert (
                rows[r["idx"]]["token"] == r["token"]
                and rows[r["idx"]]["log"] == r["log"]
            )
    split = np.array([fold.get(log(r), 3) for r in rows], "b")
    logid = np.unique([log(r) for r in rows], return_inverse=True)[1].reshape(-1)
    assert len(fold) == 157 and len(set(logid)) == 162
    ng = 1 + max(int(ids(k).max()) for k in ORDER)
    plans = np.zeros((ng, 8, 3), "f")
    row = np.full(ng, -1, "i")
    sources = np.zeros(ng, "u1")
    official = np.zeros(ng, "u1")
    for layer, k in enumerate(ORDER):
        u = ids(k)
        t = tab(k)
        start = 0
        for path in [None] if k == "expert" else sorted(C.glob(k + "_*.npz")):
            if path is None:
                p = np.array([r["gt"] for r in rows], "f")
                a = t
            else:
                with np.load(path, allow_pickle=False) as d:
                    p = d["plans"].astype("f")
                    a = d["table"]
                np.testing.assert_array_equal(mf.classify(p), a[:, 3])
            assert np.array_equal(a, t[start : start + len(p)])
            g = u[start : start + len(p)]
            start += len(p)
            old = row[g] >= 0
            assert np.array_equal(plans[g[old]], p[old]) and np.array_equal(
                row[g[old]], a[old, 0]
            )
            row[g] = a[:, 0]
            plans[g] = p
            assert np.array_equal(plans[g], p) and np.array_equal(row[g], a[:, 0])
        assert start == len(u) == len(t)
        sources[u] |= 1 << layer
        if layer < 5:
            lab = np.load(I / (k + "-labels.npy"), mmap_mode="r")
            assert np.array_equal(lab[:, 6], u) and np.array_equal(lab[:, :3], t[:, :3])
        if k == "behavior":
            official[u[np.isin(t[:, 2], [8, 9])]] |= 1
            official[u[t[:, 2] >= 10]] |= 2
        print(k, start, flush=True)
    assert row.min() >= 0 and row.max() < N and (sources != 0).all()
    v2 = np.full(ng, -1, "b")
    tier = np.zeros(ng, "b")
    pace = np.full(ng, -1, "b")
    with np.load(I / "scene-index.npz") as d:
        q = d["group"]
        assert len(q) == 6645885 and np.array_equal(
            row[q], np.repeat(np.arange(N), np.diff(d["offset"]))
        )
        v2[q] = d["primary"]
        tier[q] = d["tier"]
        pace[q] = d["pace"]
        assert np.array_equal((sources[q] >> 6), d["origin_match"])
    assert np.array_equal(tier > 0, (sources & 31) != 0) and (v2 >= 0).sum() == 6279919
    assert (v2[official != 0] < 0).all()
    np.savez(
        W / "catalog.npz",
        plan=plans,
        row=row,
        sources=sources,
        official=official,
        v2=v2,
        tier=tier,
        pace=pace,
        split=split,
        logid=logid,
        tokens=[r["token"] for r in rows],
    )
    print("catalog", ng, np.bincount(split))


if __name__ == "__main__":
    index()
