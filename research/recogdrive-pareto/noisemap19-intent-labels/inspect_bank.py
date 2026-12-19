"""Read back published training views, cross-protocol agreement and progress spans."""
import os, json, hashlib
from pathlib import Path
import numpy as np
from dataset import IntentBank, SPLITS
from catalog import digest


def spans(b, y, travel):
    # Does a specific motion family in this frame have any progress range?
    rows = b.array("row")
    g = np.flatnonzero(y >= 0)
    key = rows[g] * 8 + y[g]
    high = np.full(8 * len(b.array("split")), -np.inf)
    low = np.full_like(high, np.inf)
    np.maximum.at(high, key, travel[g])
    np.minimum.at(low, key, travel[g])
    width = (high - low).reshape(-1, 8)
    ans = {}
    for k, s in enumerate(SPLITS):
        a = width[b.array("split") == k]
        ans[s] = dict(
            cells=int(np.isfinite(a).sum()),
            cells_ge3=int((a >= 3).sum()),
            frames_ge3=int((a.max(1) >= 3).sum()),
        )
    return ans


def run():
    b = IntentBank()
    a = b.array
    m = json.loads((b.root / "COMPLETE.json").read_bytes())
    assert all(digest(b.root / k) == v for k, v in m["hashes"].items())
    assert (
        hashlib.sha256(json.dumps(m["hashes"], sort_keys=True).encode()).hexdigest()
        == m["digest"]
    )
    assert (
        m["digest"] == json.loads(Path("summary.json").read_bytes())["private_digest"]
    )
    u = a("selected")
    v = a("v2")
    s = a("shape")
    both = (u >= 0) & (v >= 0)

    def pair(x, y):
        return np.bincount(x * 8 + y, minlength=64).reshape(8, 8).tolist()

    progress = np.full(len(v), np.nan, "f")
    n = 0
    for i in range(0, len(a("split")), 128):
        with np.load(b.root / "execution" / f"{i:06d}.npz") as d:
            sel = d["kept"]
            g = d["group"][sel]
            progress[g] = d["continuous"][sel, 6]
            assert np.array_equal(d["executed"][sel], u[g])
            n += len(g)
    assert n == (u >= 0).sum() == np.isfinite(progress).sum()
    d = dict(
        map_vs_execution=pair(v[both], u[both]),
        plan_vs_execution=pair(s[u >= 0], u[u >= 0]),
        overlap=int(both.sum()),
        different=int((both & (u != v)).sum()),
        plan_changed=int(((u >= 0) & (u != s)).sum()),
        execution=spans(b, u, progress),
        strict_map=spans(b, a("primary"), a("continuous")[:, 6]),
    )
    rng = np.random.default_rng(20261219)
    count = 0
    for name in SPLITS[:3]:
        for i in rng.choice(b.scenes(name), size=128, replace=False):
            token = a("tokens")[i]
            for view in ("strict_map", "execution"):
                r = b.frame(i, name, view, token)
                assert all(0 <= j <= 7 for j in r["labels"])
                assert (a("mask")[r["group"]] == 0).all()
                assert np.all(a("row")[r["group"]] == i)
                if view == "execution":
                    b.execution(i, name, token)
                if name == "train":
                    order = rng.permutation(list(r["bins"]))
                    if len(order):
                        assert [
                            b.draw(i, rng, e, order, token, view)[1]
                            for e in range(len(order))
                        ] == list(order)
                    else:
                        assert b.draw(i, rng, 0, order, token, view) is None
                count += 1
    for i in ("cal", "eval", "unmapped"):
        try:
            b.draw(b.scenes(i)[0], rng, 0, [])
        except ValueError:
            pass
        else:
            raise AssertionError("held-out scene in training loader")
    d["loader_checks"] = count
    Path("comparison.json").write_text(json.dumps(d, indent=1) + "\n")
    print({k: v for k, v in d.items() if "_vs_" not in k})


if __name__ == "__main__":
    run()
