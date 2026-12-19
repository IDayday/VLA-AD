"""Re-open the product before sealing, check all joins, reduced scores, splits and sampled pairs."""

from core import *
from dataset import NavTrain8, ROOT, SPLIT, KINDS, NAMES
import core


def measures(rows, y, index, sel):
    ii = rows[index]
    yy = y[index]
    seen = np.zeros((N, 8), bool)
    seen[ii, yy] = True
    cls = seen.sum(1)[sel]
    m = np.bincount(ii, minlength=N)[sel]
    return dict(
        scenes=len(m),
        nonempty=int((m > 0).sum()),
        plans=len(ii),
        at_least_two=int((m >= 2).sum()),
        multi_class=int((cls >= 2).sum()),
        histogram=np.bincount(cls, minlength=9).tolist(),
        by_class=np.bincount(yy, minlength=8).tolist(),
        scenes_by_class=seen[sel].sum(0).tolist(),
        per_frame=np.percentile(m, [0, 10, 50, 90, 100]).tolist(),
    )


def validate(target):
    def get(k):
        return np.load(target / (k + ".npy"), mmap_mode="r")

    (
        tokens,
        splits,
        logids,
        off,
        kind,
        labels,
        pace_id,
        pairs,
        parent,
        plans,
        filtered,
        aux,
        tier,
        ev,
        changed,
        old,
    ) = map(
        get,
        [
            "tokens",
            "split",
            "logid",
            "offset",
            "kind",
            "intent",
            "pace",
            "pair",
            "parent",
            "plan",
            "filtered",
            "aux",
            "tier",
            "evidence",
            "changed",
            "original_counts",
        ],
    )
    assert len(tokens) == len(set(tokens)) == N and np.array_equal(tokens, mem("tokens"))
    test = set(r["token"] for r in json.loads(raw(BASE / "meta/test_s0.json")))
    assert len(test) == 12146 and not test.intersection(tokens)
    assert np.array_equal(splits, mem("split")) and np.array_equal(logids, mem("logid"))
    assert len(set(zip(logids, splits))) == len(set(logids))
    counts = np.diff(off)
    rows = np.repeat(np.arange(N, dtype="i4"), counts)
    assert len(rows) == len(plans) == len(labels) == off[-1] and counts.min() >= 2 and off[0] == 0
    assert (
        plans.shape[1:] == (8, 3)
        and plans.dtype == np.float32
        and (labels >= 0).all()
        and (labels < 8).all()
    )
    assert (pace_id >= 0).all() and (pace_id < 4).all() and np.isin(kind, list(KINDS)).all()
    assert np.array_equal(old, np.load(W / "frozen.npz")["count"]) and np.array_equal(
        changed, old[:, 1] == 0
    )
    extra = kind > 2
    first = ~extra
    assert np.array_equal(np.bincount(rows[first], minlength=N), old[:, 0])
    assert (changed[rows[extra]]).all() and (aux[first] == -1).all()
    assert np.array_equal(aux[extra], np.arange(extra.sum())) and np.all(tier[extra] == 0)
    inputs()
    v = core.keys[(core.mask[core.keys] == 0) & (core.mapid[core.keys] >= 0)]
    assert np.array_equal(parent[first], v) and np.array_equal(core.mapid[v], labels[first])
    assert np.array_equal(mem("tier")[v], tier[first])
    assert np.array_equal(mem("pace")[v], pace_id[first])
    plan = mem("plan")
    for i in range(0, len(rows), 100000):
        b = slice(i, i + 100000)
        g = parent[b]
        ok = g >= 0
        assert (
            np.isfinite(plans[b]).all()
            and np.array_equal(plans[b][ok], plan[g[ok]])
            and not np.any(core.mask[g[ok]])
        )
    # Exact count by frame for every modified row, folding signed zeros.
    for i in np.flatnonzero(changed):
        x = plans[off[i] : off[i + 1]] + 0.0
        assert len(set(a.tobytes() for a in x)) == len(x)
    strong = pairs[:, 0] >= 0
    assert np.all(pairs[~strong] == -1)
    assert ((pairs[strong] >= off[:-1][strong, None]) & (pairs[strong] < off[1:][strong, None])).all()
    l, r = pairs[strong].T
    dist = np.linalg.norm(plans[l, :, :2].astype("f8") - plans[r, :, :2], axis=-1).max(1)
    assert (dist >= 0.25).all()
    small = []
    small_kind = []
    for i in np.flatnonzero(~strong):
        p = plans[off[i] : off[i + 1]]
        assert not separated(p)
        small.append(np.max(np.linalg.norm(p[:, None, :, :2] - p[None, :, :, :2], axis=3)))
        small_kind.extend(labels[off[i] : off[i + 1]])
    assert not (filtered & ~strong[rows]).any()
    with np.load(target / "details.npz") as z:
        d = {k: z[k] for k in z.files}
    assert np.array_equal(d["row"], rows[extra]) and np.array_equal(pace(plans[extra]), pace_id[extra])
    scores = d["score"]
    hist = kind[extra] <= 5
    assert safe(scores).all() and safe(d["release"][hist]).all()
    assert (d["follow"][~hist] & d["physical"][~hist] & fpass(scores[~hist])).all()
    assert np.array_equal(ev[first], np.zeros(first.sum())) and np.isin(ev[extra], [1, 2, 3]).all()
    x = labels[extra]
    direction = x >= 4
    assert np.array_equal(x[direction], d["plan_topo"][direction]) and np.array_equal(
        x[direction], d["track_topo"][direction]
    )
    assert np.array_equal(direction, ev[extra] == 1) and np.array_equal(
        x[~direction], pace_id[extra][~direction]
    )
    delta = abs(d["release"][hist] - scores[hist])
    result = dict(
        version="navtrain8_v1",
        classes=list(NAMES),
        test_intersection=0,
        navtest_tokens=len(test),
        original=measures(rows, labels, first, np.ones(N, bool)),
        frozen=int((~changed).sum()),
        changed=int(changed.sum()),
        original_empty=int((old[:, 0] == 0).sum()),
        original_single=int((old[:, 0] == 1).sum()),
        original_close=int(((old[:, 0] > 1) & changed).sum()),
        pair=dict(
            threshold_m=0.25,
            eligible=int(strong.sum()),
            mixed_intent=int((labels[l] != labels[r]).sum()),
            min_m=float(dist.min()),
            median_m=float(np.median(dist)),
            near_count=len(small),
            near_max_m=float(max(small, default=0)),
            near_ids=np.bincount(small_kind, minlength=8).tolist(),
        ),
        splits={},
        kind={},
        added=dict(
            count=int(extra.sum()),
            ids=np.bincount(labels[extra], minlength=8).tolist(),
            evidence=np.bincount(ev[extra], minlength=4).tolist(),
            physical_fail=int((~d["physical"]).sum()),
            tracking_fail=int((~d["follow"]).sum()),
            both_pass=int((d["physical"] & d["follow"]).sum()),
            pass_three=int(safe(scores).sum()),
            pass_five=int(fpass(scores).sum()),
            ddc_zero=int((scores[:, 5] == 0).sum()),
            ddc_partial=int(((scores[:, 5] > 0) & (scores[:, 5] < 0.999999)).sum()),
            comfort_fail=int((scores[:, 4] < 0.999999).sum()),
            disputed_release_gt_1e4=(delta > 1.0e-4).sum(0).tolist(),
            disputed_frames=int(np.unique(rows[extra][hist][(delta > 1.0e-4).any(1)]).size),
        ),
        replay=json.loads((target / "replay.json").read_text()),
    )
    for key, idx in {**SPLIT, "navtrain_all": -1}.items():
        sel = np.ones(N, bool) if idx < 0 else splits == idx
        out = measures(rows, labels, sel[rows], sel)
        out.update(
            eligible_pairs=int(strong[sel].sum()),
            logs=len(set(logids[sel])),
            filled=int(changed[sel].sum()),
        )
        result["splits"][key] = out
    for k, name in KINDS.items():
        result["kind"][name] = dict(
            count=int((kind == k).sum()), scenes=int(len(np.unique(rows[kind == k])))
        )
    result["filtered"] = measures(rows, labels, filtered, np.ones(N, bool))
    result["strict_v2"] = measures(rows, labels, kind == 1, np.ones(N, bool))
    return result


def test_loader(target):
    rng = np.random.default_rng(1992)
    for name in [*SPLIT, "navtrain_all"]:
        ds = NavTrain8(root=target, split=name)
        for j in rng.choice(len(ds), size=50, replace=False):
            r = ds[j]
            pair = ds.pair(j)
            assert np.array_equal(ds[r["token"]]["index"], r["index"])
            if pair is not None:
                assert separated(pair["plan"])
            b = ds.sample(j, rng)
            assert b["index"] in r["index"]
    for q in ["filtered", "strict_v2"]:
        ds = NavTrain8(root=target, quality=q)
        for j in rng.choice(len(ds), size=50):
            d = ds[j]
            assert d["filtered"].all() if q == "filtered" else (d["kind"] == 1).all()


if __name__ == "__main__":
    target = W / "building" if (W / "building").exists() else ROOT
    info = validate(target)
    if target != ROOT:
        textfile(target / "READY.json", info)
        test_loader(target)
        assert not ROOT.exists()
        target.rename(ROOT)
    else:
        assert info == json.loads((ROOT / "READY.json").read_text())
        test_loader(ROOT)
    textfile(HERE / "summary.json", info)
    print("verified", time.ctime(), info["pair"], info["added"], info["kind"])
