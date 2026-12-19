"""Rebuild each public summary from the private trace and replayed archive. No identifiers exported."""
from summary8 import *


def extra_comparisons(paths):
    ref = dict(np.load(paths[0] / "eval.npz"))
    nat, g = ref["natural"], ref["group"]
    vals = {
        (p, a): dict(np.load(p / a / "per_frame.npz")) for p in paths for a in mf.ARMS
    }
    cs = {}
    for arm in mf.ARMS[1:]:
        q = {}
        for k in [
            "hit",
            "pair",
            "plan_hit",
            "single_PDMS",
            "single_F",
            "single_NC",
            "single_intent",
            "controlled_F",
            "uniform_classes",
            "uniform_best_zero_if_empty",
        ]:
            x, y = (np.stack([vals[p, a][k] for p in paths]) for a in (arm, "c2"))
            mask = nat & np.isfinite(x).all(0)
            assert np.array_equal(np.isfinite(x), np.isfinite(y))
            q[k] = dict(
                frames=int(mask.sum()),
                logs=len(set(g[mask])),
                **report.compare(x[:, mask], y[:, mask], g[mask])
            )
        cs[arm] = q
    return cs


def validate(stage):
    paths = (
        [deck("pilot", 19, 43)]
        if stage == "pilot"
        else [deck("repeat", j, 91) for j in (19, 37, 71)] + [deck("repeat", 19, 137)]
    )
    rows = cache8.load("cal" if stage == "pilot" else "eval")
    mf.prepare(rows)
    classes = np.stack([r["support"] for r in rows])
    natural = np.array([r["natural"] for r in rows])
    l = np.unique([r["log"] for r in rows], return_inverse=True)[1].ravel()
    route = []
    checks = []
    for d in paths:
        with np.load(d / "eval.npz") as ev:
            p = ev["prob"]
            np.testing.assert_array_equal(natural, ev["natural"])
            np.testing.assert_array_equal(l, ev["group"])
        assert np.isfinite(p).all()
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-6, rtol=0)
        rank = np.argsort(-p, axis=1, kind="stable")
        for n in [1, 3, 8]:
            known = np.take_along_axis(classes, rank[:, :n], axis=1).sum(1)
            den = classes.sum(1)
            recall = known / np.maximum(den, 1)
            for layer, m in [("natural", natural), ("turn_only", ~natural)]:
                has = m & (den > 0)
                z = aggregate(known[m] > 0, l[m])
                cov = aggregate(recall[has], l[has])
                route.append(
                    dict(
                        run=d.name,
                        layer=layer,
                        k=n,
                        frames=z["frames"],
                        logs=z["logs"],
                        any=z["mean"],
                        eligible=cov["frames"],
                        eligible_logs=cov["logs"],
                        recall=cov["mean"],
                    )
                )
        for a in mf.ARMS:
            folder = d / a
            trace = np.load(folder / "trace.npy")
            m = dict(np.load(folder / "per_frame.npz"))
            assert read(folder / "summary.json")["metrics"] == evaluate8.summarize(
                rows, m, trace
            )
            t = trace
            rq, got, plan, f, s, nc = t.transpose(2, 0, 1)
            assert np.all((f == 0) | (f == 1))
            assert np.all((s >= 0) & (s <= 1.000001))
            for j, name in enumerate(["uniform", "top3", "singleclass"]):
                ix = slice(9 + 16 * j, 25 + 16 * j)
                q = f[:, ix].astype(bool)
                labels = got[:, ix]
                seen = np.stack([((labels == k) & q).any(1) for k in range(8)], 1)
                den = classes.sum(1)
                values = {
                    "F": q.mean(1),
                    "NC": nc[:, ix].mean(1),
                    "mean": s[:, ix].mean(1),
                    "any": q.any(1),
                    "matched": (q & (labels == rq[:, ix])).mean(1),
                    "classes": seen.sum(1),
                    "coverage": np.divide(
                        (seen & classes).sum(1),
                        den,
                        out=np.full(len(den), np.nan),
                        where=den > 0,
                    ),
                }
                for k, u in values.items():
                    np.testing.assert_allclose(
                        u, m[name + "_" + k], atol=1e-12, rtol=0, equal_nan=True
                    )
            checks.append(
                dict(
                    run=d.name,
                    arm=a,
                    frames=len(t),
                    requests=len(t) * 57,
                    updates=read(folder / "summary.json")["updates"],
                )
            )
    write(
        release / (stage + "_validation.json"),
        dict(runs=checks, vs_c2=extra_comparisons(paths[:3])),
    )
    save_csv(stage + "_router", route)


if __name__ == "__main__":
    validate(sys.argv[1])
