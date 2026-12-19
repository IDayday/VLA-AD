"""Build a compact immutable NumPy release. Original arrays are never opened for writing."""

from core import *
import core
from dataset import KINDS, NAMES, ROOT, SPLIT
from multiprocessing import get_context


def load_files():
    chosen = []
    checks = []
    before = []

    def collect(k):
        f = f"{k:05}.npz"
        while not ((W / "refined" / f).exists() and (W / "checked" / f).exists()):
            time.sleep(4)
        with np.load(io.BytesIO(raw(W / "refined" / f))) as z:
            d = {key: z[key] for key in z.files}
        with np.load(io.BytesIO(raw(W / "selected" / f))) as z:
            if "skip" in d:
                d = {key: z[key] for key in z.files}
            b = z["info"]
        with np.load(io.BytesIO(raw(W / "checked" / f))) as z:
            delta = z["delta"]
        return d, b, delta

    from concurrent.futures import ThreadPoolExecutor, as_completed

    items = {}
    ix = range(0, len(np.load(W / "gaps.npy")), 32)
    order = sorted(ix, key=lambda k: not (W / "checked" / f"{k:05}.npz").exists())
    with ThreadPoolExecutor(max_workers=10) as pool:
        fs = {pool.submit(collect, k): k for k in order}
        for f in as_completed(fs):
            items[fs[f]] = f.result()
            if len(items) % 50 == 0:
                print("gathered", len(items), time.ctime())
    for k in ix:
        d, b, delta = items[k]
        chosen.append(d)
        before.append(b)
        checks.append(delta)
    a = {k: np.concatenate([d[k] for d in chosen]) for k in chosen[0]}
    pre = np.vstack(before)
    delta = np.vstack(checks)
    assert np.array_equal(a.pop("info"), pre)
    assert np.all(delta[:, [0, 1, 3, 4, 5]] < 1e-6)
    for key in ["back", "plan_topo", "track_topo", "kind", "slot", "physical", "follow"]:
        assert key in a
    assert not a["back"].any() and safe(a["score"]).all()
    assert (np.isfinite(a["plan"])).all() and (np.isfinite(a["track"])).all()
    generated = a["kind"] >= 6
    assert (a["physical"] & a["follow"] & fpass(a["score"]))[generated].all()
    assert safe(a["release"][~generated]).all()
    summ = dict(
        replayed=int(pre[:, 5].sum()),
        released_replayed=int(pre[:, 6].sum()),
        passed_three=int(pre[:, 8].sum()),
        returned_of_passed=int(pre[:, 9].sum()),
        n_rechecked=len(delta),
        max_recheck_delta=delta.max(0).tolist(),
        second_pass_scenes=int(((pre[:, 4] < 1) | (pre[:, 10] > 0) | (pre[:, 11] > 0)).sum()),
        pre_no_pair=int((pre[:, 4] == 0).sum()),
        pre_physical_fail=int(pre[:, 11].sum()),
        pre_follow_fail=int(pre[:, 10].sum()),
    )
    return a, summ


def pair(i):
    a, b = off2[i : i + 2]
    x = p[a:b, :, :2].reshape(b - a, 16).astype(float)
    axis = np.ptp(x, axis=0).argmax()
    l, r = x[:, axis].argmin(), x[:, axis].argmax()
    y = labels[a:b]

    def distance(j):
        return np.linalg.norm((x - x[j]).reshape(len(x), 8, 2), axis=2).max(1)

    if (y == y[0]).all() and x[r, axis] - x[l, axis] >= 0.25:
        return l + a, r + a
    best = None
    for j in (l, r):
        d = distance(j)
        if d.max() >= 0.25:
            best = j, d.argmax()
            d[y == y[j]] = -1
            if d.max() >= 0.25:
                return j + a, d.argmax() + a
    if best is None or (y != y[0]).any():
        for j in range(len(x)):
            d = distance(j)
            if d.max() >= 0.25:
                best = j, d.argmax()
                d[y == y[j]] = -1
                if d.max() >= 0.25:
                    return j + a, d.argmax() + a
    if best is None:
        return -1, -1
    return best[0] + a, best[1] + a


def assemble():
    global off2, labels, p
    a, summ = load_files()
    inputs()
    d = np.load(W / "frozen.npz")
    count = d["count"]
    assert np.array_equal(d["ids"], np.unique(a["row"]))
    active = (core.mapid >= 0) & (core.mask == 0)
    g = core.keys[active[core.keys]]
    ii = mem("row")[g]
    assert np.array_equal(ii, np.repeat(np.arange(N), count[:, 0]))
    added = np.bincount(a["row"], minlength=N)
    assert np.array_equal(added > 0, count[:, 1] == 0)
    off2 = np.r_[0, (count[:, 0] + added).cumsum()]
    assert np.all(np.diff(off2) >= 2)
    picked = np.arange(len(ii)) + np.r_[0, added.cumsum()][ii]
    old = np.zeros(off2[-1], bool)
    old[picked] = 1

    def merge(prev, new):
        out = np.empty((len(old), *prev.shape[1:]), prev.dtype)
        out[old] = prev
        out[~old] = new
        return out

    tier = mem("tier")[g]
    assert np.all(tier > 0)
    p = merge(mem("plan")[g], a["plan"])
    labels = merge(core.mapid[g], a["intent"])
    kind = merge(np.where(tier & 1, 1, 2).astype("i1"), a["kind"])
    ev = merge(np.zeros(len(g), "i1"), a["evidence"])
    parent = merge(g, a["parent"])
    detail = merge(np.full(len(g), -1, "i4"), np.arange(len(a["row"])))
    all_tier = merge(tier, 0)
    speed = merge(mem("pace")[g], pace(a["plan"]))
    filtered = merge(
        (tier & 1) > 0,
        fpass(a["score"])
        & a["physical"]
        & a["follow"]
        & (a["evidence"] != 3)
        & ~np.isin(a["intent"], [4, 6]),
    )
    print("pair search", time.ctime(), len(p))
    with get_context("fork").Pool(5) as pool:
        pairs = np.array(pool.map(pair, range(N), chunksize=256), "i4")
    small = pairs[:, 0] < 0
    assert not (small & (count[:, 1] > 0)).any()
    filtered[np.repeat(small, np.diff(off2))] = False
    target = W / "building"
    target.mkdir(exist_ok=True)
    for name, data in dict(
        offset=off2,
        tokens=mem("tokens"),
        split=mem("split"),
        logid=mem("logid"),
        plan=p,
        intent=labels,
        kind=kind,
        tier=all_tier,
        evidence=ev,
        parent=parent,
        aux=detail,
        pace=speed,
        filtered=filtered,
        pair=pairs,
        original_counts=count,
        changed=added > 0,
    ).items():
        np.save(target / (name + ".npy"), data)
    packed(
        target / "details.npz",
        **{k: v for k, v in a.items() if k not in ("plan", "intent", "evidence", "parent", "kind", "back")},
    )
    textfile(target / "replay.json", summ)
    print("built", time.ctime(), len(p), len(a["row"]), small.sum())


if __name__ == "__main__":
    assemble()
