"""Compare true 16-slot allocations. The evaluation-only reference is never in those 16 slots."""
from summary8 import *

strategies = ["singleclass", "uniform", "top3", "cover", "empirical", "privileged"]


def score(ref, a, support):
    req, got, _, f, s, nc = a[:, :6].T
    passed = f.astype(bool)
    r = ref[ref[:, 3] > 0]
    old = r[:, 1].astype(int)
    new = passed & ~np.isin(got, old)
    known = passed & ~new
    proven = np.unique(got[passed].astype(int))
    success = (req == got) & passed & (s >= 0.90)
    n = len(old)
    valid = passed.any()
    prior = r[:, 4].max() if n else None
    within = max(prior, s[known].max()) if n and known.any() else prior
    seen_max = s[new].max() if new.any() else None
    y = dict(
        valid=float(valid),
        classes=len(proven),
        duplicates=passed.sum() - len(proven),
        requests=len(np.unique(req)),
        coverage=support[proven].sum() / support.sum() if support.any() else np.nan,
        attained=len(np.unique(got[passed & (s >= 0.9)])),
        matched=len(np.unique(req[success])),
        matched_any=success.any(),
        F=f.mean(),
        NC=nc.mean(),
        mean=s.mean(),
        p05=np.quantile(s, 0.05),
        best=s[passed].max() if valid else 0.0,
        not_empty_best=s[passed].max() if valid else np.nan,
        ref_empty=not n,
        rescue=not n and valid,
        empty=not n and not valid,
        saturated=bool(n and prior > 0.98),
        within_gain=0.0 if not n else within - prior,
        new_gain=0.0 if not n or seen_max is None else max(0.0, seen_max - within),
        within_improved=bool(n and within > prior),
        novel_improved=bool(n and seen_max is not None and seen_max > within),
    )
    for gap in (0.01, 0.02):
        y["strict" + str(round(gap * 100))] = bool(
            n and seen_max is not None and seen_max >= max(0.9, within + gap)
        )
        y["known" + str(round(gap * 100))] = bool(n and within >= max(0.9, prior + gap))
    y["same_only_improved"] = y["within_improved"] and not y["novel_improved"]
    y["flat"] = bool(n and not y["novel_improved"] and not y["within_improved"])
    assert (
        sum(
            [
                y["empty"],
                y["rescue"],
                y["same_only_improved"],
                y["novel_improved"],
                y["flat"],
            ]
        )
        == 1
    )
    strict = set(got[new & (s >= max(0.9, within + 0.02))].astype(int)) if n else set()
    assert bool(strict) == y["strict2"]
    return y, strict, set(got[success].astype(int))


def summarize():
    chunks = []
    cost = []
    for j in range(4):
        folder = work / f"candidate-{j}"
        chunks.append(dict(np.load(folder / "out.npz")))
        cost.append(read(folder / "run.json"))

    def join(k):
        return np.concatenate([z[k] for z in chunks])

    assert np.array_equal(join("ix"), np.arange(322))
    rows = cache8.load("eval")
    mf.prepare(rows)
    g = np.array([r["log"] for r in rows])
    nat = np.array([r["natural"] for r in rows])
    ref = join("ref")
    events = {}
    summary = []
    contrasts = []
    audit = []
    topo = []
    for key in (91, 137):
        d = deck("repeat", 19, key)
        delta = np.max(abs(join("prob") - np.load(d / "eval.npz")["prob"]))
        assert delta < 1e-6
        for a in ["balanced", "intent"]:
            x = join(a + str(key))
            raw = np.load(d / a / "trace.npy")
            orig = raw[:, 1:9]
            check = np.max(abs(orig - x[:, :, :6]), axis=(0, 1))
            assert check[:4].max() == 0 and check[4:].max() < 1e-5, check
            audit.append(dict(key=key, arm=a, prob_error=delta, trace_error=check))
            for layer, group in [("natural", nat), ("turn_only", ~nat)]:
                for label in [4, 6]:
                    for scope, ok in [
                        ("realized", x[:, :, 1] == label),
                        (
                            "requested_match",
                            (x[:, :, 1] == label) & (x[:, :, 0] == label),
                        ),
                    ]:
                        mask = ok & (x[:, :, 3] > 0) & group[:, None]
                        sig = x[mask, 6]
                        topo.append(
                            dict(
                                arm=a,
                                key=key,
                                layer=layer,
                                label=label,
                                scope=scope,
                                n=len(sig),
                                frames=mask.any(1).sum(),
                                logs=len(set(g[mask.any(1)])),
                                unknown=(sig == -1).sum(),
                                same=(sig == 0).sum(),
                                changed=(sig == 1).sum(),
                            )
                        )
        t = np.load(d / "balanced" / "trace.npy")
        all_pools = dict(uniform=t[:, 9:25], top3=t[:, 25:41], singleclass=t[:, 41:57])
        for a in strategies[3:]:
            all_pools[a] = join(a + str(key))
        for a, x in all_pools.items():
            scores, strict, success = zip(
                *(score(f, q, r["support"]) for f, q, r in zip(ref, x, rows))
            )
            values = {k: np.array([s[k] for s in scores], float) for k in scores[0]}
            if a in ("cover", "empirical"):
                values["fallback"] = join("fallback").astype(float)
            if a == "privileged":
                values["fallback"] = join("selector_empty").astype(float)
            events[a, key] = values, strict, success
    for a in strategies:
        u, v = [events[a, key] for key in (91, 137)]
        z = {k: (q + v[0][k]) / 2 for k, q in u[0].items()}
        z["strict_both"] = np.array([bool(x & y) for x, y in zip(u[1], v[1])], float)
        z["matched_both"] = np.array([len(x & y) for x, y in zip(u[2], v[2])], float)
        events[a, "mean"] = z, None, None
        for layer, mask in [("natural", nat), ("turn_only", ~nat)]:
            for key in [91, 137, "mean"]:
                for k, x in events[a, key][0].items():
                    summary.append(
                        dict(
                            arm=a,
                            layer=layer,
                            key=key,
                            metric=k,
                            sum=np.nansum(x[mask]),
                            **aggregate(x[mask], g[mask]),
                        )
                    )
    for a, b in [
        ("uniform", "singleclass"),
        ("top3", "singleclass"),
        ("cover", "top3"),
        ("empirical", "top3"),
        ("empirical", "cover"),
        ("empirical", "uniform"),
        ("privileged", "singleclass"),
    ]:
        for k, x in events[a, "mean"][0].items():
            y = events[b, "mean"][0].get(k)
            if y is None or k in ("fallback", "not_empty_best"):
                continue
            mask = nat & np.isfinite(x) & np.isfinite(y)
            q = report.compare(x[None, mask], y[None, mask], g[mask])
            contrasts.append(
                dict(
                    comparison=a + "-" + b,
                    metric=k,
                    n=mask.sum(),
                    logs=len(set(g[mask])),
                    mean=q["mean"],
                    interval=q["interval"],
                )
            )
    save_csv("p2_allocations", summary)
    save_csv("p2_contrasts", contrasts)
    save_csv("corridors", topo)
    write(release / "p2_checks.json", dict(cost=cost, audit=audit))


if __name__ == "__main__":
    summarize()
