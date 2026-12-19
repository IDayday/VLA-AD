"""Collect the disjoint random pilot and the complementary replay and check actual scene identity."""

from concurrent.futures import ThreadPoolExecutor
from ground_truth import *
from replay_sample import indices
from compare import read
from weights import five


def assemble():
    ds = NavTrain8(split="navtrain_all")
    off = ds.array("offset")
    a, err = read()
    assert np.array_equal(a["frame"], indices())
    rest = np.setdiff1d(np.arange(N), indices())
    assert not set(ds.array("tokens")).intersection(
        r["token"] for r in json.loads(raw(BASE / "meta/test_s0.json"))
    )
    scores = np.full((off[-1], 7), np.nan, "f")

    def put(rows, s):
        counts = np.diff(off)[rows]
        assert s.shape == (counts.sum(), 7)
        ix = np.repeat(off[rows] - np.r_[0, np.cumsum(counts)[:-1]], counts) + np.arange(len(s))
        scores[ix] = s

    put(a["frame"], a["score"])

    def collect(j):
        f = W / "scores" / f"{j:05}.npz"
        with np.load(io.BytesIO(raw(f))) as d:
            rows = d["rows"]
            assert np.array_equal(rows, rest[j : j + 64])
            put(rows, d["score"])
            return int(d["checks"]), d["delta"]

    keys = list(range(0, len(rest), 64))
    while True:
        seen = set(i.name for i in (W / "scores").glob("*.npz"))
        missing = [j for j in keys if f"{j:05}.npz" not in seen]
        if not missing:
            break
        print("pending", len(missing), time.ctime(), flush=True)
        time.sleep(10)
    with ThreadPoolExecutor(12) as pool:
        checks, delta = zip(*pool.map(collect, keys))
    error = float(np.max(delta))
    assert error < 1e-6
    serr = verify(scores)
    gt = np.load(W / "gt.npz")["gt"]
    gt_delta = float(abs(gt[a["frame"]] - a["ref"]).max())
    assert gt_delta < 1.0e-6
    aux = ds.array("aux")
    with np.load(ds.root / "details.npz") as d:
        ref = d["score"][:, [6, 0, 1, 2, 3, 4, 5]]
    assert np.array_equal(aux[aux >= 0], np.arange(len(ref)))
    check = np.abs(scores[aux >= 0] - ref).max(0)
    assert check.max() < 1.0e-6
    np.save(W / "v1.npy", scores)
    stats = dict(
        n_scene=N,
        n_candidate=int(len(scores)),
        test_overlap=0,
        first_frames=len(indices()),
        remaining_frames=len(rest),
        other_checks=int(sum(checks)),
        max_gt_diff=max(gt_delta, error),
        score_formula_error=float(serr),
        supplement=len(ref),
        supplement_max_delta=check.tolist(),
    )
    (W / "merged.json").write_text(json.dumps(stats, indent=2))
    print(stats, flush=True)


if __name__ == "__main__":
    assemble()
