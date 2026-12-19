"""Consolidate denominators, class response, application and independent-key replication."""
from assemble import *
import csv, cache8, evaluate8


def save_csv(name, rows):
    with (release / (name + ".csv")).open("w", newline="") as stream:
        w = csv.DictWriter(
            stream,
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
            lineterminator="\n",
        )
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    k: json.dumps(
                        v, default=lambda y: y.tolist(), separators=(",", ":")
                    )
                    if isinstance(v, (list, np.ndarray))
                    else v
                    for k, v in r.items()
                }
            )


def aggregate(vals, groups):
    valid = np.isfinite(vals)
    logs = np.unique(groups[valid])
    return dict(
        frames=int(valid.sum()),
        logs=len(logs),
        mean=float(np.mean([vals[valid & (groups == g)].mean() for g in logs]))
        if len(logs)
        else None,
    )


def matrices(path, trace, rows, prob):
    # Rebuild all published denominators from the trace, not the summary table.
    ids, got, plan, f, s, nc = trace.transpose(2, 0, 1)
    f = f.astype(bool)
    sup = np.stack([r["support"] for r in rows])
    np.testing.assert_array_equal(
        ids, np.stack([evaluate8.requests(q, True)[0] for q in prob])
    )
    h = sup & f[:, 1:9] & (ids[:, 1:9] == got[:, 1:9])
    valid = sup.sum(1)
    m = h.sum(1)
    div = lambda u, v: np.divide(u, v, out=np.full(len(u), np.nan), where=v > 0)
    check = dict(
        hit=div(m, valid),
        pair=div(m * (m - 1), valid * (valid - 1)),
        single_PDMS=s[:, 0],
        single_F=f[:, 0],
        single_NC=nc[:, 0],
        plan_hit=div((sup & (plan[:, 1:9] == ids[:, 1:9])).sum(1), valid),
    )
    orig = dict(np.load(path / "per_frame.npz"))
    for key, v in check.items():
        np.testing.assert_allclose(v, orig[key], rtol=0, atol=1e-12, equal_nan=True)
    groups = np.asarray([r["log"] for r in rows])
    natural = np.array([r["natural"] for r in rows])
    report0 = read(path / "summary.json")["metrics"]
    for start, name in [(9, "uniform"), (25, "top3"), (41, "singleclass")]:
        sl = slice(start, start + 16)
        best = np.where(f[:, sl], s[:, sl], 0).max(1)
        np.testing.assert_allclose(best, orig[name + "_best_zero_if_empty"])
    for layer, mask in [
        ("natural", natural),
        ("turn_only", ~natural),
        ("all", np.ones(len(rows), bool)),
    ]:
        for key, v in orig.items():
            z = aggregate(v[mask], groups[mask])
            q = report0[layer][key]
            assert (z["frames"], z["logs"]) == (q["frames"], q["logs"])
            if z["frames"]:
                assert abs(z["mean"] - q["mean"]) < 1e-10
    return orig, h


def main(stage):
    rows = cache8.load("cal" if stage == "pilot" else "eval")
    mf.prepare(rows)
    supp = np.stack([r["support"] for r in rows])
    groups = np.asarray([r["log"] for r in rows])
    nat = np.array([r["natural"] for r in rows])
    stages = (
        {"pilot": [deck("pilot", 19, 43)]}
        if stage == "pilot"
        else {
            "repeat": [deck("repeat", i, 91) for i in (19, 37, 71)],
            "stability": [deck("repeat", 19, 137)],
        }
    )
    result = []
    classes = []
    stability = []
    supplement = []
    for phase, paths in stages.items():
        for arm in mf.ARMS:
            allmetrics = []
            extra = []
            ts = []
            for d in paths:
                t = np.load(d / arm / "trace.npy")
                q = np.load(d / "eval.npz")["prob"]
                metrics, h = matrices(d / arm, t, rows, q)
                allmetrics.append(metrics)
                ts.append(t)
                s1 = t[:, 0, 4]
                decided = t[:, 0, 0] == t[:, 0, 1]
                f = t[:, 0, 3] > 0
                planok = t[:, 1:9, 0] == t[:, 1:9, 2]
                got = t[:, 1:9, 1] == t[:, 1:9, 0]
                v = dict(
                    controlled_dual=h.sum(1) >= 2,
                    any_control=h.any(1),
                    single_reached=f & (s1 >= 0.9),
                    single_valid_match=decided & f & (s1 >= 0.9),
                    plan_to_actual=(t[:, 1:9, 1] != t[:, 1:9, 2]).mean(1),
                    lost_after_plan=(supp & planok & ~h).sum(1),
                    executed_without_plan=(h & ~planok).sum(1),
                )
                extra.append(v)
            for layer, mask in [("natural", nat), ("turn_only", ~nat)]:
                for key in list(metrics) + list(extra[0]):
                    a = np.stack(
                        [r[key] for r in (allmetrics if key in metrics else extra)]
                    ).astype(float)
                    assert np.array_equal(
                        np.isfinite(a), np.broadcast_to(np.isfinite(a[:1]), a.shape)
                    )
                    z = aggregate(a.mean(0)[mask], groups[mask])
                    result.append(
                        dict(phase=phase, arm=arm, layer=layer, metric=key, **z)
                    )
                for j, name in enumerate(mf.NAMES):
                    t = np.stack(ts)[:, :, 1 + j]
                    h = (t[:, :, 1] == j) & (t[:, :, 3] > 0)
                    ok = mask & supp[:, j]
                    z = aggregate(h.mean(0)[ok], groups[ok])
                    classes.append(
                        dict(
                            phase=phase,
                            arm=arm,
                            layer=layer,
                            request=name,
                            **z,
                            plan=aggregate((t[:, :, 2] == j).mean(0)[ok], groups[ok])[
                                "mean"
                            ],
                            F=aggregate(t[:, :, 3].mean(0)[ok], groups[ok])["mean"],
                            raw_hits=int(h[:, ok].sum()),
                            trials=len(paths) * int(ok.sum())
                        )
                    )
                for d, t in zip(paths, ts):
                    x = t[mask, 0, 4]
                    supplement.append(
                        dict(
                            run=d.name,
                            arm=arm,
                            layer=layer,
                            n=len(x),
                            p05=np.quantile(x, 0.05),
                            zero=(x == 0).sum(),
                            NC_fail=(t[mask, 0, 5] < 0.999999).sum(),
                            F_fail=(t[mask, 0, 3] == 0).sum(),
                        )
                    )
            if phase == "stability":
                p = np.load(deck("repeat", 19, 91) / arm / "trace.npy")
                t = ts[0]

                def hit(a):
                    return (a[:, 1:9, 1] == np.arange(8)) & (a[:, 1:9, 3] > 0) & supp

                for label, mask in [("natural", nat), ("turn_only", ~nat)]:
                    a = hit(p)[mask]
                    b = hit(t)[mask]
                    k = supp[mask].sum(1)
                    each = (a & b).sum(1)
                    valid = k >= 2
                    g = groups[mask]
                    stability.append(
                        dict(
                            arm=arm,
                            layer=label,
                            frames=int(mask.sum()),
                            requests=int(k.sum()),
                            hits91=a.sum(),
                            hits137=b.sum(),
                            both=(a & b).sum(),
                            multi=valid.sum(),
                            two_both=(each >= 2).sum(),
                            pair_both=aggregate(
                                each[valid]
                                * (each[valid] - 1)
                                / (k[valid] * (k[valid] - 1)),
                                g[valid],
                            )["mean"],
                            faithful_both=aggregate(each[k > 0] / k[k > 0], g[k > 0])[
                                "mean"
                            ],
                        )
                    )
    save_csv(stage + "_metrics", result)
    save_csv(stage + "_classes", classes)
    save_csv(stage + "_tail", supplement)
    if stability:
        save_csv("same_weights_two_keys", stability)


if __name__ == "__main__":
    main(sys.argv[1])
