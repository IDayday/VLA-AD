from protocol import *
from compare import measure, targets
from itertools import combinations

rows = []
extras = []
twice = []
for n in ("hold", "hold_2", "rich", "train", "dev"):
    rr = read(n.removesuffix("_2"))
    zs = [bundle(n, i) for i in range(len(rr))]
    cost = np.stack([z["cost"] for z in zs]).sum(0)
    k = int(np.ceil(16 * cost[3] / cost[2]))
    assert 0 < k <= 16
    records = []
    pairs = []
    hits = []
    for i, z in enumerate(zs):
        mask = z["F"] & z["same"]
        s = z["score"][:, 0]
        l, t = classify(z)
        a = np.flatnonzero(mask[:16])
        known = np.isin(l, l[a])
        ac = np.r_[0:16, 32:48]
        kept = ac[mask[ac]]
        r = dict()
        for b in sorted(set([0, k, 16])):
            iid = np.r_[0:32, 48 : 48 + b]
            j = iid[mask[iid]]
            pool = np.union1d(kept, j)
            prev = pool[known[pool]]

            def win(ids):
                novel = ids[~known[ids]]
                return bool(
                    len(a) and len(novel) and s[novel].max() >= s[prev].max() + 0.02
                )

            x = win(kept)
            y = win(j)
            d = dict(
                iid=y,
                structured=x,
                lift=int(x) - int(y),
                only_iid=bool(len(j) and not len(kept)),
                only_ac=bool(len(kept) and not len(j)),
                neither=not len(pool),
                NCdiff=z["score"][ac, 1].mean() - z["score"][iid, 1].mean(),
                Fdiff=z["F"][ac].mean() - z["F"][iid].mean(),
            )
            if j.size and kept.size:
                d["diff_best"] = s[kept].max() - s[j].max()
            for name, v in d.items():
                r["plus" + str(b) + "_" + name] = v
        hit = measure(z, rr[i]["idx"])
        assert r["plus0_lift"] == hit["lift_time"]
        hits.append(hit["lift_time"])
        idx = np.flatnonzero(mask[:48])
        ix, jx = np.triu_indices(len(idx), 1)
        a0, b0 = idx[ix], idx[jx]
        diff = (
            np.linalg.norm(z["p"][a0, :, :2] - z["p"][b0, :, :2], axis=-1).max(1)
            if len(ix)
            else np.empty(0)
        )
        bad = l[a0] != l[b0]
        near = (diff < 0.05) & bad
        r.update(
            pairs=len(ix),
            identical_mismatch=int(((diff == 0) & bad).sum()),
            near_mismatch=int(near.sum()),
            near_frame=int(near.any()),
            near_025=int(((diff < 0.25) & bad).sum()),
        )
        if near.any():
            pairs.extend(
                np.stack(
                    [diff[near], abs(t[a0] - t[b0])[near], abs(s[a0] - s[b0])[near]], 1
                )
            )
        if len(z["p"]) > 64:
            for name, u, v in [
                ("floor5", 0, 96),
                ("floor1", 80, 112),
                ("clip04", 0, 80),
                ("clip_low", 96, 112),
            ]:
                x0 = np.arange(16) + u
                y0 = np.arange(16) + v
                for metric, q in [
                    ("F", z["F"]),
                    ("NC", z["score"][:, 1]),
                    ("PDMS", s),
                    ("same", mask),
                ]:
                    r[name + "_" + metric] = q[x0].mean() - q[y0].mean()
                r[name + "_changed"] = np.mean(l[x0] != l[y0])
                r[name + "_end_m"] = abs(
                    z["progress"][x0, -1] - z["progress"][y0, -1]
                ).mean()
            if hit["conflict"]:
                r["conflict_NCloss_A"] = 1 - z["score"][:16, 1].mean()
                r["conflict_NCloss_C"] = 1 - z["score"][32:48, 1].mean()
            for tag, sl in [("B", slice(16, 32)), ("C", slice(32, 48))]:
                r[tag + "_frame_any_NCfail"] = (z["score"][sl, 1] < 0.999999).any()
                r[tag + "_frame_any_zero"] = (z["score"][sl, 1] == 0).any()
            if a.size:
                r["nonempty_raw_improvement"] = int(hit["AC_win_time"]) - int(
                    hit["AB_win_time"]
                )
        ab, w, b = targets(z)
        r["changed_new"] = int(ab >= 0 and s[b] > s[w])
        r["changed_exec"] = int(ab >= 0 and s[w] > s[ab])
        records.append(r)
    if n.startswith("hold"):
        twice.append(hits)
    for key0 in sorted(set().union(*(r.keys() for r in records))):
        vals = np.array([r.get(key0, np.nan) for r in records], float)
        rows.append(dict(fold=n, metric=key0, sum=np.nansum(vals), **stats(rr, vals)))
    extras.append(
        dict(
            fold=n,
            n=len(rr),
            adj_s=cost[3],
            forward_c_s=cost[2],
            iid_extra=k,
            extra_16_s=cost[2],
            near_pairs=len(pairs),
            near_max=np.max(np.array(pairs), 0) if len(pairs) else None,
        )
    )
    if pairs:
        print(n, len(pairs), pairs[:3])
    print(
        n,
        k,
        {
            k: sum(r.get(k, 0) for r in records)
            for k in [
                "plus1_lift",
                "plus16_lift",
                "changed_new",
                "changed_exec",
                "near_025",
                "near_mismatch",
                "identical_mismatch",
            ]
        },
    )
rr = read("hold")
for w in [False, True]:
    rows.append(
        dict(
            fold="hold_paired",
            metric="frame" if w else "log",
            **stats(rr, np.mean(twice, 0), w)
        )
    )
csvwrite(out / "budget.csv", rows)
csvwrite(out / "overhead.csv", extras)
