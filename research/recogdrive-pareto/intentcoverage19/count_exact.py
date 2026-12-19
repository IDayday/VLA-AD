"""Exact overlap accounting only. Match the same frame and all 24 float32 values, no proximity pruning."""

from layers import ROOT, OUT, blob, np, json, Counter

ORDER = ["grid", "archive", "full", "behavior", "interaction", "v1", "sta", "expert"]
N = 103288


def get(key):
    for j, path in enumerate(sorted(OUT.glob(key + "_*.npz"))):
        with np.load(path, allow_pickle=False) as a:
            yield a["table"], a["plans"], json.loads(str(a["stats"]))


def frame_count(x):
    return int(np.count_nonzero(np.bincount(x, minlength=N)))


def build():
    arrs = {}
    stats = {}
    for k in ORDER[:-1]:
        s = Counter()
        a = []
        for t, p, c in get(k):
            assert np.isfinite(p).all() and p.shape == (len(t), 8, 3)
            a.append(t)
            s.update(c)
        arrs[k] = np.vstack(a)
        stats[k] = dict(s)
    refs = json.loads(blob(ROOT / "gridstart18/snapshot/meta/train103.json"))
    arrs["expert"] = np.arange(N, dtype="i4")[:, None]
    print("raw", {k: len(v) for k, v in arrs.items()}, flush=True)
    v2 = ORDER[:5]
    amt = sum(map(len, arrs.values()))
    buf = np.empty((amt, 25), "<i4")
    a = 0

    def add(t, p):
        nonlocal a
        b = a + len(t)
        buf[a:b, 0] = t[:, 0]
        plan = p.astype("<f4", copy=True)
        plan[plan == 0] = 0
        buf[a:b, 1:] = plan.reshape(len(plan), -1).view("<i4")
        a = b

    for k in ORDER[:-1]:
        for t, p, c in get(k):
            add(t, p)
    add(arrs["expert"], np.array([r["gt"] for r in refs], "f"))
    assert a == amt
    print("sorting", amt, flush=True)
    keys = buf.view("V100").reshape(-1)
    order = np.argsort(keys, kind="stable")
    groups = np.zeros(amt, dtype="i4")
    different = keys[order[1:]] != keys[order[:-1]]
    groups[order[1:]] = np.cumsum(different, dtype="i4")
    ng = int(groups.max()) + 1
    del keys, order, different
    buf = None
    print("unique across sources", ng, flush=True)
    ids = {}
    a = 0
    for k, tab in arrs.items():
        ids[k] = groups[a : a + len(tab)]
        a += len(tab)
        np.save(OUT / (k + ".ids.npy"), ids[k])
        np.save(OUT / (k + ".table.npy"), tab)
    sta = np.zeros(ng, bool)
    sta[ids["sta"]] = True
    gt = np.zeros(ng, bool)
    gt[ids["expert"]] = True
    rows = np.full(ng, -1, "i4")
    for k in ORDER:
        rows[ids[k]] = arrs[k][:, 0]
    for k in ORDER:
        assert np.array_equal(rows[ids[k]], arrs[k][:, 0])
    assert sta[ids["v1"][arrs["v1"][:, 2] == 0]].all()

    def measures(ix):
        z = np.zeros(ng, bool)
        z[ix] = True
        h = z & ~(sta | gt)
        return dict(
            records=int(len(ix)),
            exact=int(z.sum()),
            frames=frame_count(rows[z]),
            sta_match=int((z & sta).sum()),
            gt_match=int((z & gt).sum()),
            outside_both=int(h.sum()),
            outside_frames=frame_count(rows[h]),
        )

    counts = {k: measures(ids[k]) for k in ORDER}
    counts["grid_own"] = measures(ids["grid"][arrs["grid"][:, 2] != 30])
    counts["v1_own"] = measures(ids["v1"][arrs["v1"][:, 2] != 0])
    counts["v2"] = measures(np.concatenate([ids[k] for k in v2]))
    counts["v1_v2"] = measures(np.concatenate([ids[k] for k in ORDER[:6]]))
    counts["v2_strict"] = measures(
        np.concatenate([ids[k] if k in ("grid", "archive") else ids[k][arrs[k][:, 4] == 0] for k in v2])
    )
    for j, k in enumerate(v2):
        counts["through_" + k] = measures(np.concatenate([ids[u] for u in v2[: j + 1]]))
    print(json.dumps({k: counts[k] for k in ["grid_own", "v2", "v2_strict", "v1_v2", "sta"]}), flush=True)
    (OUT / "sizes.json").write_text(json.dumps(dict(sizes=counts, source_stats=stats), indent=1))


if __name__ == "__main__":
    build()
