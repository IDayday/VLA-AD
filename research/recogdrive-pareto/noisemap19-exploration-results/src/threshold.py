from protocol import *
from compare import targets
from math import comb

rows = []
pairs = []
combined = []
for n in ("hold", "hold_2", "train", "dev", "rich"):
    rr = read(n.removesuffix("_2"))
    x = []
    for i, r in enumerate(rr):
        z = bundle(n, i)
        lab, when = classify(z)
        mask = z["F"] & z["same"]
        lab = lab[:48]
        mask = mask[:48]
        s = z["score"][:48, 0]
        ix = np.arange(48)
        old = mask & (ix < 16)
        k = np.isin(lab, lab[old])
        wins = []
        pert = []
        for b in [16, 32]:
            unseen = (ix >= b) & (ix < b + 16) & ~k & mask
            wins.append(
                int(
                    old.any()
                    and unseen.any()
                    and s[unseen].max() >= max(0.9, s[mask & k].max() + 0.02)
                )
            )
            if "valid" in z:
                survive = z["valid"].all(1)
                pert.append(
                    int(
                        old.any()
                        and (unseen & survive).any()
                        and np.minimum(s, z["ps"][:, :, 0].min(1))[
                            unseen & survive
                        ].max()
                        >= max(0.9, s[mask & k].max() + 0.02)
                    )
                )
        ab, within, allbest = targets(z)
        r = dict(B=wins[0], C=wins[1], lift=wins[1] - wins[0], empty=not mask.any())
        if pert:
            r.update(
                strict_pertB=pert[0],
                strict_pertC=pert[1],
                strict_pertlift=pert[1] - pert[0],
            )
        r.update(
            given_A=r["lift"] if old.any() else np.nan,
            given_free=r["lift"] if z["support"] and z["cruise"] >= 5 else np.nan,
            given_conflict=r["lift"] if z["cruise"] < 2 else np.nan,
        )
        if not n.endswith("_2") and n != "rich":
            for j, name in zip([ab, within, allbest], ["native", "within", "union"]):
                r[name + "_fallback"] = z["score"][128 if ab < 0 else j, 0]
                r[name + "_F"] = z["F"][128 if ab < 0 else j]
                r[name + "_NC"] = z["score"][128 if ab < 0 else j, 1]
        x.append(r)
    for key0 in x[0]:
        v = np.array([r[key0] for r in x])
        rows.append(dict(fold=n, metric=key0, sum=np.nansum(v), **stats(rr, v)))
    if n.startswith("hold"):
        d = np.array([r["lift"] for r in x])
        combined.append(d)
        rows.append(dict(fold=n, metric="lift_frame", **stats(rr, d, True)))
        v = d.reshape(-1, 4).sum(1)
        p = int((v > 0).sum())
        q = int((v < 0).sum())
        pairs.append(
            dict(
                fold=n,
                plus_logs=p,
                minus_logs=q,
                ties=len(v) - p - q,
                exact_sign_one_sided=sum(comb(p + q, i) for i in range(p, p + q + 1))
                / 2 ** (p + q),
            )
        )
for w in [False, True]:
    rows.append(
        dict(
            fold="hold_paired",
            metric="frame" if w else "log",
            **stats(read("hold"), np.mean(combined, axis=0), w)
        )
    )
csvwrite(out / "threshold.csv", rows)
csvwrite(out / "sign.csv", pairs)
