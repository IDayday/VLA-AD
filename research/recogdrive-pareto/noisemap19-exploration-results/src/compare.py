from protocol import *


def targets(z):
    lab, t = classify(z)
    passmask = z["same"] & z["F"]
    s = z["score"][:, 0]
    ids = np.flatnonzero(passmask[:48])
    ab = ids[ids < 32]
    restricted = ids[np.isin(lab[ids], lab[ab])]
    return np.array([j[s[j].argmax()] if j.size else -1 for j in (ab, restricted, ids)])


def measure(z, i):
    lab, t = classify(z)
    valid = z["same"] & z["F"]
    s = z["score"][:, 0]
    ids = np.arange(len(lab))
    A = ids < 16
    B = (ids >= 16) & (ids < 32)
    C = (ids >= 32) & (ids < 48)
    V = valid & (ids < 48)
    ans = dict(
        A_nonempty=bool((valid & A).any()),
        any_valid=bool(V.any()),
        support=bool(z["support"]),
        conflict=z["cruise"] < 2,
        crash=bool((z["score"][:16, 1] < 0.999).any()),
    )
    ans["free"] = bool(z["support"] and z["cruise"] >= 5)
    ab, restricted, allbest = targets(z)
    if ab >= 0:
        ans.update(
            teacher_exec=s[restricted] - s[ab], teacher_new=s[allbest] - s[restricted]
        )
    if "error" in z:
        ans["audit_max"] = z["error"].max()
    for typ in ["time", "binary", "placebo", "stable"]:
        mask = V.copy()
        labels = lab.copy()
        if typ == "binary":
            labels = (t > 30).astype(int)
        if typ == "placebo":
            labels[V] = np.random.default_rng(key("fake", i)).permutation(labels[V])
        if typ == "stable":
            if "valid" not in z:
                continue
            mask[:48] &= z["valid"].all(1)
        old = mask & A
        known = np.isin(labels, labels[old])
        suffix = "_" + typ
        for tag, b in [("AB", B), ("AC", C)]:
            chosen = mask & (A | b)
            seen = np.isin(labels, labels[chosen])
            new = mask & b & ~known
            win = bool(
                old.any() and new.any() and s[new].max() >= s[mask & known].max() + 0.02
            )
            d = dict(win=win, novel=bool(old.any() and new.any()), valid=chosen.any())
            if old.any():
                d.update(
                    existing_gain=s[chosen & known].max() - s[old].max(),
                    new_gain=max(0, s[new].max() - s[mask & known].max())
                    if new.any()
                    else 0.0,
                )
            if chosen.any():
                a = s[mask].max()
                b0 = s[mask & seen].max()
                c = s[chosen].max()
                d.update(
                    missed=a - b0, execution=b0 - c, selection=c - s[chosen][0], best=c
                )
            for k, v in d.items():
                ans[tag + "_" + k + suffix] = v
        ans["lift" + suffix] = int(ans["AC_win" + suffix]) - int(ans["AB_win" + suffix])
    for tag, sel in [
        ("AB", A | B),
        ("AC", A | C),
        ("ABraw", A | B | ((ids >= 48) & (ids < 64))),
    ]:
        hit = valid[sel] & (s[sel] >= 0.9)
        ans[tag + "_reached"] = hit.any()
        ans[tag + "_censored_cost"] = np.argmax(hit) + 1 if hit.any() else len(hit)
        if valid[sel].any():
            ans[tag + "_oracle"] = s[sel & valid].max()
    if len(lab) > 64:
        for j, tag in enumerate(
            ["A", "B", "C", "raw", "D", "wide_clip1", "low_clip5", "deploy", "fresh"]
        ):
            sl = slice(j * 16, (j + 1) * 16)
            v = valid[sl]
            cand = z["progress"][sl, -1][v]
            result = dict(
                F=z["F"][sl].mean(),
                NC=z["score"][sl, 1].mean(),
                comfort=z["score"][sl, 5].mean(),
                valid=v.mean(),
                PDMS=s[sl].mean(),
                target=(v & (s[sl] >= 0.9)).mean(),
                span3=bool(len(cand) >= 2 and np.ptp(cand) >= 3),
                novel=bool(
                    (v & (s[sl] >= 0.9) & ~np.isin(lab[sl], lab[:12][valid[:12]])).any()
                    and valid[:12].any()
                ),
                dual=bool(len(np.unique(lab[sl][v])) > 1),
            )
            if j < 3:
                result.update(
                    clearance=z["gap"][sl].mean(),
                    near_seconds=z["margin"][sl].mean(),
                    tracking=abs(
                        z["track"][sl]
                        - np.linalg.norm(
                            np.diff(
                                z["p"][sl, :, :2], axis=1, prepend=np.zeros((16, 1, 2))
                            ),
                            axis=-1,
                        ).sum(1)
                    ).mean(),
                )
            for k, v1 in result.items():
                ans[tag + "_" + k] = v1
        for k in ["F", "valid", "target", "novel", "PDMS", "dual", "span3"]:
            ans["DminusA_" + k] = float(ans["D_" + k]) - float(ans["A_" + k])
    return ans


def summarize(n):
    rr = read(n.removesuffix("_2"))
    zs = [bundle(n, i) for i in range(len(rr))]
    rows = [measure(z, r["idx"]) for r, z in zip(rr, zs)]
    getv = lambda k: np.array([r.get(k, np.nan) for r in rows], float)
    rec = []
    for k in sorted(set().union(*(x.keys() for x in rows))):
        v = getv(k)
        if not np.isfinite(v).any():
            continue
        for w in [False, True] if n.startswith("hold") else [False]:
            rec.append(
                dict(
                    fold=n,
                    metric=k,
                    weight="frames" if w else "log",
                    sum=np.nansum(v),
                    maximum=np.nanmax(v),
                    **stats(rr, v, w)
                )
            )
    for k in ["free", "conflict", "crash", "A_nonempty"]:
        rec.append(
            dict(
                fold=n,
                metric="lift_given_" + k,
                weight="log",
                **stats(rr, np.where(getv(k), getv("lift_time"), np.nan))
            )
        )
    costs = dict(
        fold=n,
        frames=len(rr),
        attempts=48 * len(rr),
        NFE=240 * len(rr),
        generation_s=np.sum([z["cost"][:3] for z in zs]),
        retime_s=sum(z["cost"][3] for z in zs),
        extra_NFE=0 if n.endswith("_2") else len(rr) * 96 * 5,
        all_forward_s=np.sum([z["cost"].sum() - z["cost"][3] for z in zs]),
        replay_worker_s=sum(z["elapsed"] for z in zs),
        pert_s=sum(z.get("pert_s", 0) for z in zs),
        audit_s=sum(z.get("audit_s", 0) for z in zs),
        max_native_error=max(z["check"] for z in zs),
    )
    csvwrite(out / (n + "_metrics.csv"), rec)
    csvwrite(out / (n + "_cost.csv"), [costs])
    print(
        n,
        {
            k: np.nansum(getv(k))
            for k in [
                "A_nonempty",
                "any_valid",
                "AB_win_time",
                "AC_win_time",
                "lift_time",
                "AB_valid_time",
                "AC_valid_time",
            ]
        },
        "error",
        np.max(getv("audit_max")),
        "extra_s",
        costs["retime_s"],
        flush=True,
    )


if __name__ == "__main__":
    for n in sys.argv[1:]:
        summarize(n)
