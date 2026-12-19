"""Old and event-based coverage, including segment and timing sensitivity."""

from data19 import *

out = root / "P1/P1.1"
banks = ["nav", "sta"]


def compare(a, b, v, g, ci):
    a = a.astype(bool)
    b = b.astype(bool)
    return dict(
        n=int(v.sum()),
        A=int((a & v).sum()),
        B=int((b & v).sum()),
        lost=int((a & ~b & v).sum()),
        gain=int((~a & b & v).sum()),
        logs=len(set(g[v])),
        pp=ci(100 * (b * 1.0 - a), v),
    )


def four(code, k, bank, valid, pred, ci, g, tab, bylog):
    bit = [x[:, :, :k].any(-1) for x in pred]
    cells = [(2 * x[:, 0] + x[:, 1]).astype(int) for x in bit]
    m = compare(*[x == 3 for x in cells], valid, g, ci)
    for name, c in zip("AB", cells):
        counts = np.bincount(c[valid], minlength=4)
        assert counts.sum() == m["n"]
        for key, val in zip(["00", "01", "10", "11"], counts):
            m[name + key] = val
        n = np.bincount(4 * g[valid] + c[valid], minlength=4 * (max(g) + 1)).reshape(
            -1, 4
        )
        for j, y in enumerate(n):
            if y.sum():
                bylog.append(
                    dict(
                        tag=code,
                        K=k,
                        bank=bank,
                        actor=name,
                        group=j,
                        n00=y[0],
                        n01=y[1],
                        n10=y[2],
                        n11=y[3],
                    )
                )
    tab[f"{code}/{bank}/{k}"] = m


def main(events=False):
    rr = rows()
    rd = rows(name="random")
    ci = bootstrap(rr)
    g = logs(rr)[1]
    assert len(set(r["idx"] for r in rr + rd)) == 3192
    a, b = [archive("base1", s, rr) for s in "AB"]
    ref = cache()
    for key in ("lane", "xy", "score"):
        assert np.allclose(a[key][:, 112:], b[key][:, 112:], rtol=0, atol=1e-8)
    assert np.array_equal(a["z"], b["z"])
    assert all(
        np.array_equal(
            a["z"][j],
            np.random.default_rng(19000000 + r["idx"]).standard_normal(
                (64, 8, 3), dtype="f"
            ),
        )
        for j, r in enumerate(rr)
    )
    bylog = []
    tab = {}
    roles = {}
    flow = []
    audit = []
    n = len(g)
    v = ref["valid"]
    known = ref["known"]
    m = ref["m"]
    assert [int(v[:, i : i + 2].sum()) for i in (0, 2)] == [3350, 4096]
    old = [mode(x["xy"][:, :64], x["v"][:, None], x["lane"][:, :64]) for x in [a, b]]
    good = [ok(x["score"][:, :64]) for x in [a, b]]
    geom = {}
    for tag, src, d in [("planned", "p", ref["t"]), ("tracked", "xy", ref["xy"])]:
        geom[tag] = [
            int(
                (
                    v
                    & (
                        (ade(x[src][:, None, :64], d[:, :, None]) <= 0.5) & u[:, None]
                    ).any(-1)
                ).sum()
            )
            for x, u in zip((a, b), good)
        ]
    assert geom == {"planned": [725, 371], "tracked": [921, 1034]}, geom
    base = get(kit / "baseline.json")
    for k in (1, 4, 16, 64):
        h = [
            ((p[:, None, :k] == m[:, :, None]) & f[:, None, :k]).any(-1)
            for p, f in zip(old, good)
        ]
        for j, label in enumerate(["primary", "alt"]):
            z = known[:, j::2]
            q = compare(
                *[x[:, j::2] for x in h], z, np.broadcast_to(g[:, None], z.shape), ci
            )
            assert all(q[s] == base["primary_alternative"][str(k)][s][j] for s in "AB")
            roles[label + str(k)] = q
    if events:
        ev = join([dict(np.load(out / f"events/{j:02d}.npz")) for j in range(16)], rr)
        assert np.max(ev["error"]) < 1e-5
        et = ev["corridor"]
        diag = ev["event"]
        audit.extend(
            [
                dict(check="max_xy_m", value=ev["error"].max()),
                dict(check="unknown_track_or_order", value=(diag[:, :4] < 0).sum()),
                dict(check="unknown_corridor", value=(et[:, :4] < 0).sum()),
                dict(check="human_reviewers", value=0),
            ]
        )
    for j, bank in enumerate(banks):
        sl = slice(2 * j, 2 * j + 2)
        valid = v[:, sl].all(1)
        distinct = known[:, sl].all(1) & (np.diff(m[:, sl], axis=1)[:, 0] != 0)
        fl = dict(
            bank=bank,
            all=n,
            pass2=valid.sum(),
            known2=known[:, sl].all(1).sum(),
            legacy=distinct.sum(),
        )
        variants = {
            "legacy": (m[:, sl], old),
            "no_timing": (m[:, sl] // 3, [p // 3 for p in old]),
            "lane_only": (m[:, sl] // 9, [p // 9 for p in old]),
            "travel_only": (
                np.where(m[:, sl] < 0, -1, m[:, sl] % 9),
                [np.where(p < 0, -1, p % 9) for p in old],
            ),
        }
        if events:
            for name, d in [("corridor", et), ("event", diag), ("order", ev["order"])]:
                variants[name] = d[:, sl], [d[:, 4:68], d[:, 68:132]]
            e = et[:, sl]
            c = (e >= 0).all(1) & known[:, sl].all(1)
            fl.update(
                same_corridor_diff_id=int(
                    (
                        c
                        & (e[:, 0] == e[:, 1])
                        & (m[:, sl][:, 0] // 9 != m[:, sl][:, 1] // 9)
                    ).sum()
                ),
                common_corridor=c.sum(),
            )
        for name, (t, z) in variants.items():
            valid2 = valid & (t >= 0).all(1)
            sep = valid2 & (t[:, 0] != t[:, 1])
            fl[name + "_known"] = valid2.sum()
            fl[name + "_different"] = sep.sum()
            p = [(x[:, None] == t[:, :, None]) & f[:, None] for x, f in zip(z, good)]
            for k0 in (1, 4, 16, 64):
                four(name, k0, bank, sep, p, ci, g, tab, bylog)
                if name in ("corridor", "event", "order"):
                    for lab, hit in [
                        (name, p),
                        (
                            "legacy",
                            [
                                (x[:, None] == m[:, sl, None]) & f[:, None]
                                for x, f in zip(old, good)
                            ],
                        ),
                    ]:
                        four(
                            "common_" + name + "_" + lab,
                            k0,
                            bank,
                            sep & distinct,
                            hit,
                            ci,
                            g,
                            tab,
                            bylog,
                        )
        flow.append(fl)
        q = tab[f"legacy/{bank}/64"]
        assert [q[x] for x in ("n", "A", "B")] == base["dual"][bank]
    group = {}
    for s in "AB":
        d = archive("base1", s, rd)
        sc = d["score"][:, 64:80]
        group[s] = dict(
            n=len(rd), pass_count=ok(sc).sum(), mean_pdms=sc[..., 0].mean() * 100
        )
    summary = dict(
        geometry=geom,
        roles=roles,
        native_random=group,
        paired=len(rr),
        logs=len(set(g)),
        intersection=904,
        source=get(kit.parent / "code/noisemap19/cohort.json"),
    )
    put(out / "archive_check.json", summary)
    if events:
        csvout(out / "cohort_flow.csv", flow)
        csvout(out / "label_audit.csv", audit)
        csvout(out / "coverage_by_log.csv", bylog)
        put(out / "coverage.json", tab)
    else:
        put(out / "legacy.json", tab)
    print(roles["alt4"], [tab["legacy/" + b + "/4"] for b in banks])
    print(flow)


if __name__ == "__main__":
    import sys

    main(len(sys.argv) > 1)
