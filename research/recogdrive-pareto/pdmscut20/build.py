"""Build a standalone high-score subset and coverage diagnostics without changing the parent or SFT jobs."""

from ground_truth import *
from dataset import NAMES, KINDS
from weights import five, balanced
from high import DEFAULT, HighBank

FLOOR = 80.0
NEAR = 3.0
SHARE = 0.8


def select(row, p, valid, execution, labels, n):
    good = valid & (p >= FLOOR)
    peak = np.full(n, -np.inf)
    np.maximum.at(peak, row[good], p[good])
    main = good & (p >= peak[row] - NEAR)

    def top(y):
        ids = row * 8 + y
        maximum = np.full(n * 8, -np.inf)
        np.maximum.at(maximum, ids[good], p[good])
        return good & (p >= maximum[ids] - NEAR)

    keep = top(execution) | top(labels)
    assert not (main & ~keep).any()
    return keep, main


def dist(row, y, main, keep, n):
    return SHARE * balanced(row, y, main, n) + (1 - SHARE) * balanced(row, y, keep, n)


def summary(row, y, z, p, valid, mask, w, gt, n):
    count = np.bincount(row[mask], minlength=n)
    active = count > 0
    assert np.array_equal(w > 0, mask)
    assert np.allclose(np.bincount(row, weights=w, minlength=n), active, atol=1e-6)

    def support(labels):
        return np.bincount(8 * row[mask] + labels[mask], minlength=8 * n).reshape(n, 8) > 0

    x = support(y)
    m = support(z)
    means = np.bincount(row, weights=w * p, minlength=n)
    return dict(
        frames=n,
        plans=int(mask.sum()),
        covered=int(active.sum()),
        two_plans=int((count > 1).sum()),
        multi=int((x.sum(1) > 1).sum()),
        map_multi=int((m.sum(1) > 1).sum()),
        executed_coverage=x.sum(0).tolist(),
        map_coverage=m.sum(0).tolist(),
        per_plan_mean=float(p[mask].mean()),
        plan_weighted_by_frame=float(
            np.mean(np.bincount(row[mask], weights=p[mask], minlength=n)[active] / count[active])
        ),
        balanced_mean=float(means[active].mean()),
        matched_gt=float(gt[active].mean()),
        gt_fallback_sensitivity=float(np.where(active, means, gt).mean()),
        mass_under_85=100 * float(w[p < 85].sum() / w.sum()),
        invalid_count=int((mask & ~valid).sum()),
        exposure_by_execution=(np.bincount(y, weights=w, minlength=8) / w.sum() * 100).tolist(),
    )


def audit(full, meta):
    result = {}
    y, z, p, valid, keep, main, gt, row = full
    n = len(gt)
    all_rows = np.ones(len(row), bool)
    for name, mask in (
        [("current", all_rows), ("gates", valid)]
        + [(str(t), p >= t) for t in [80, 85, 90, 95]]
        + [("gated_" + str(t), valid & (p >= t)) for t in [80, 85, 90, 95]]
        + [("primary", main), ("within", keep), ("mixture", keep), ("map_mixture", keep)]
    ):
        if name in ["mixture", "map_mixture"]:
            w = dist(row, y if name == "mixture" else z, main, keep, n)
        else:
            w = balanced(row, y, mask, n)
        result[name] = summary(row, y, z, p, valid, mask, w, gt, n)
    meta["profiles"] = result
    assert result["gated_80"]["map_coverage"] == result["mixture"]["map_coverage"]
    assert result["gated_80"]["executed_coverage"] == result["mixture"]["executed_coverage"]


def build():
    ds = NavTrain8(split="navtrain_all")
    off = ds.array("offset")
    row = np.repeat(np.arange(N, dtype="i4"), np.diff(off))
    labels = ds.array("intent")
    y = table("label")
    assert np.array_equal(y, np.load(DESIGN.parent / "tracked.npz")["execution"])
    assert len(y) == len(labels) == len(row) and np.isin(y, range(8)).all()
    support = np.bincount(row * 8 + y, minlength=N * 8).reshape(N, 8) > 0
    assert np.array_equal(support, table("support"))
    score = np.load(W / "v1.npy", mmap_mode="r")
    gt = np.load(W / "gt.npz")["gt"]
    p = score[:, 0].astype("f8") * 100
    eligible = five(score) & ds.array("motion")
    keep, main = select(row, p, eligible, y, labels, N)
    active = np.bincount(row[keep], minlength=N) > 0
    anygood = np.bincount(row[eligible], minlength=N) > 0
    print(time.ctime(), "selected", keep.sum(), main.sum(), active.sum(), flush=True)
    result = dict(
        version=DEFAULT.name,
        parent="navtrain8_v1",
        parameters=dict(floor=FLOOR, within_points=NEAR, primary_fraction=SHARE),
        truth=json.loads((W / "truth.json").read_text()),
        checks=json.loads((W / "merged.json").read_text()),
        no_candidate=int((~anygood).sum()),
        below_floor_only=int((anygood & ~active).sum()),
        candidate_quantiles=np.percentile(p, [0, 1, 5, 10, 25, 50, 75, 90, 95, 100]).tolist(),
        below80=int((p < 80).sum()),
        qualified_below80=int((eligible & (p < 80)).sum()),
        fail_counts=(score[:, [1, 2, 4, 5, 6]] < 0.999999).sum(0).tolist(),
        names=list(NAMES),
        classes=np.bincount(labels[keep], minlength=8).tolist(),
        execution_classes=np.bincount(y[keep], minlength=8).tolist(),
        source={name: int(np.count_nonzero(keep & (ds.array("kind") == k))) for k, name in KINDS.items()},
        conditional_v2=int(np.count_nonzero(keep & (ds.array("kind") == 2))),
        evidence=np.bincount(ds.array("evidence")[keep], minlength=4).tolist(),
    )
    aux = keep & ~main
    result["additional_classes"] = int(
        np.count_nonzero(
            (np.bincount((row * 8 + y)[main], minlength=N * 8) == 0)
            & (np.bincount((row * 8 + y)[keep], minlength=N * 8) > 0)
        )
    )
    split = table("split")
    result["splits"] = {}
    for name, test in [("train", split == 0), ("val", split == 1), ("navtrain_all", np.ones(N, bool))]:
        m = test[row]
        rr = (np.cumsum(test, dtype="i4") - 1)[row[m]]
        stats = {}
        for desc, mode in [("original", None), ("mixture", y), ("map_mixture", labels)]:
            if mode is None:
                weights = balanced(row, y, np.ones(len(row), bool), N)
                mask = np.ones(len(row), bool)
            else:
                weights = dist(row, mode, main, keep, N)
                mask = keep
            stats[desc] = summary(
                rr,
                y[m],
                labels[m],
                p[m],
                eligible[m],
                mask[m],
                weights[m],
                gt[test, 0] * 100,
                int(test.sum()),
            )
        result["splits"][name] = stats
    print("auditing baseline", time.ctime(), flush=True)
    audit((y, labels, p, eligible, keep, main, gt[:, 0] * 100, row), result)
    print("writing", time.ctime(), flush=True)
    target = W / "preparing"
    target.mkdir(exist_ok=True)

    def write(name, a):
        np.save(target / (name + ".npy"), a)

    for key in ["plan", "kind", "evidence", "tier", "intent", "pace"]:
        write(key, ds.array(key)[keep])
    for key in ["tokens", "logid"]:
        write(key, ds.array(key))
    write("split", split)
    write("historic_split", ds.array("split"))
    write("offset", np.r_[0, np.bincount(row[keep], minlength=N).cumsum()])
    write("source_id", np.flatnonzero(keep).astype("i4"))
    write("score", score[keep])
    write("execution", y[keep])
    write("main", main[keep])
    write("w_execution", dist(row, y, main, keep, N)[keep].astype("f"))
    write("w_intent", dist(row, labels, main, keep, N)[keep].astype("f"))
    write("keep_full", keep)
    write("empty_reason", np.where(active, 0, np.where(anygood, 1, 2)).astype("b"))
    (target / "stats.json").write_text(
        json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    )
    print("prepared", time.ctime(), flush=True)


if __name__ == "__main__":
    build()
