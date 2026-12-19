"""Check the private release against the original memory maps, including all scores and row identities."""

from ground_truth import *
from high import HighBank, DEFAULT
from weights import five


def check(root):
    def load(key):
        return np.load(root / (key + ".npy"), mmap_mode="r")

    stats = json.loads((root / "stats.json").read_text())
    info = stats["parameters"]
    base = NavTrain8(split="navtrain_all")
    orig = base.array("offset")
    row = np.repeat(np.arange(N, dtype="i4"), np.diff(orig))
    ix = load("source_id")
    assert np.array_equal(np.flatnonzero(load("keep_full")), ix)
    assert np.array_equal(load("tokens"), base.array("tokens"))
    assert np.array_equal(load("split"), table("split"))
    assert np.array_equal(load("historic_split"), base.array("split"))
    assert np.array_equal(row[ix], np.repeat(np.arange(N), np.diff(load("offset"))))
    assert load("offset")[-1] == len(ix) == stats["profiles"]["mixture"]["plans"]
    for name in ["tier", "intent", "pace", "kind", "evidence"]:
        assert np.array_equal(load(name), base.array(name)[ix])
    for k in range(0, len(ix), 65536):
        b = slice(k, k + 65536)
        assert np.array_equal(load("plan")[b], base.array("plan")[ix[b]])
    score = np.load(W / "v1.npy", mmap_mode="r")
    assert np.array_equal(load("score"), score[ix])
    assert np.array_equal(load("execution"), table("label")[ix])
    verify(load("score"))
    assert np.isfinite(load("plan")).all()
    q = score[:, 0].astype(float) * 100
    good = five(score) & base.array("motion") & (q >= info["floor"])
    assert np.all(good[ix])
    profile = stats["profiles"]["mixture"]
    active = np.diff(load("offset")) > 0
    assert active.sum() == profile["covered"] and np.array_equal(load("empty_reason") == 0, active)
    assert not np.intersect1d(load("logid")[load("split") == 0], load("logid")[load("split") == 1]).size
    best = np.full(N, -np.inf)
    np.maximum.at(best, row[good], q[good])
    assert np.array_equal(load("main"), q[ix] >= best[row[ix]] - info["within_points"])
    assert np.array_equal(active, np.isfinite(best))
    can = np.zeros(len(q), bool)
    for column, y in [("intent", base.array("intent")), ("execution", table("label"))]:
        group = 8 * row + y
        mx = np.full(8 * N, -np.inf)
        np.maximum.at(mx, group[good], q[good])
        can |= good & (q >= mx[group] - info["within_points"])
        assert np.array_equal(np.isfinite(mx), np.bincount(group[ix], minlength=8 * N) > 0)
        w = load("w_" + column).astype(float)
        assert np.all(w > 0) and np.isfinite(w).all()
        assert np.allclose(np.bincount(row[ix], weights=w, minlength=N), active, atol=1.0e-6)
        measured = np.dot(q[ix], w) / w.sum()
        expected = stats["profiles"]["mixture" if column == "execution" else "map_mixture"]["balanced_mean"]
        assert abs(measured - expected) < 1e-5
    assert np.array_equal(can, load("keep_full"))
    return stats


def test(root):
    rng = np.random.default_rng(929)
    for split in ["train", "val", "navtrain_all"]:
        for mode in ["execution", "intent"]:
            bank = HighBank(root, split, mode)
            summary = bank.info["splits"][split]["mixture"]
            assert len(bank) == summary["covered"]
            for j in rng.choice(len(bank), 100, replace=False):
                frame = bank[j]
                target = bank.sample(frame["token"], rng)
                assert target["source_id"] in frame["source_id"] and target["row"] == frame["row"]
                assert np.isclose(target["intent_distribution"].sum(), 1)
                cls = frame["label"][0]
                assert bank.sample(j, rng, intent=cls)["label"] == cls
    try:
        HighBank(root, "train")[HighBank(root, "val")[0]["token"]]
    except KeyError:
        pass
    else:
        raise AssertionError("Cross-fold read")


if __name__ == "__main__":
    target = W / "preparing"
    if not target.exists():
        target = DEFAULT
    stats = check(target)
    if target != DEFAULT:
        (target / "READY.json").write_bytes((target / "stats.json").read_bytes())
        test(target)
        assert not DEFAULT.exists()
        target.rename(DEFAULT)
    else:
        test(target)
    (HERE / "full.json").write_bytes((DEFAULT / "READY.json").read_bytes())
    print("Full release verified", stats["profiles"]["mixture"], time.ctime())
