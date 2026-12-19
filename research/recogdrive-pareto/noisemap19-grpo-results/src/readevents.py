from blocks19 import *
from probe import comparison_chance
from returns19 import klbound, transform
from statistics import NormalDist

out = W / "exports"
events = []
groups = []
rewards = []
bounds = []
witnesses = []
meta = get(last / "roadmeta.json")
for f in ["natural", "turn"]:
    r = samples[f]
    z = [meta[str(x["idx"])] for x in r]
    witnesses.append(
        dict(
            population=f,
            n=len(r),
            logs=len(set(map(group, r))),
            no_F=sum(not x["F"] for x in z),
            no_path=sum(not x["path"] for x in z),
            two_or_more=sum(x["kept"] >= 2 for x in z),
            witness=sum(x["eligible"] for x in z),
            no_witness=sum(not x["eligible"] for x in z),
            known_order=sum(x["ordered"] for x in z),
        )
    )
print(witnesses)
rr = co["pilot"] + co["cal"] + co["eval"][:64]
for n in ["IL", "C2"]:
    z = [dict(np.load(W / "checked" / f"{n}{i:03}.npz")) for i in range(128)]
    stack = lambda k: np.stack([v[k] for v in z])
    score = stack("official")
    f = ok(score)
    err = stack("error")
    print(n, "score discrepancy", err.max(), (err > 1e-5).any(1).sum())
    for kind in ["witness", "speed"]:
        if kind == "witness":
            y = stack("y")
            goal = stack("goal")
            good = f & stack("same")
            tol = 0.4
        else:
            y = stack("old")
            goal = np.maximum(2, 4 * stack("speed"))[:, None] + [-1, 1]
            good = f
            tol = 0.8
        s = good & (abs(y - goal[:, 0, None]) <= tol)
        l = good & (abs(y - goal[:, 1, None]) <= tol)
        assert not (s & l).any()
        utility = good * np.exp(-abs(y - goal[:, 1, None]) / 3)
        for part, ix in [
            ("all", slice(None)),
            ("pilot", slice(32)),
            ("cal", slice(32, 64)),
            ("eval", slice(64, None)),
        ]:
            common = dict(
                model=n,
                kind=kind,
                fold=part,
                frames=len(rr[ix]),
                logs=len(set(map(group, rr[ix]))),
            )
            for stream, j in [("train", 0), ("new", 64), ("deploy", 128)]:
                sl = slice(j, j + 64)
                S = s[ix, sl].reshape(-1, 4, 16)
                L = l[ix, sl].reshape(-1, 4, 16)
                valid = f[ix, sl]
                ns = S.sum((1, 2))
                nl = L.sum((1, 2))
                both = (ns > 0) & (nl > 0)
                c = np.array([comparison_chance(64, a, b, 16) for a, b in zip(ns, nl)])
                h = S.any(-1) & L.any(-1)
                events.append(
                    dict(
                        **common,
                        stream=stream,
                        n=S.size,
                        S=S.sum(),
                        L=L.sum(),
                        other=valid.sum() - S.sum() - L.sum(),
                        fail=(~valid).sum(),
                        S_frames=(ns > 0).sum(),
                        L_frames=(nl > 0).sum(),
                        both=both.sum(),
                        valid_same=good[ix, sl].sum(),
                        chance=c.mean(),
                        chance_ci=pool(rr[ix], c)["ci"],
                        count_quantiles_S=np.quantile(ns, [0.1, 0.5, 0.9]),
                        count_quantiles_L=np.quantile(nl, [0.1, 0.5, 0.9]),
                        pdms=score[ix, sl, 0].mean(),
                        utility=utility[ix, sl].mean(),
                    )
                )
                if part == "all":
                    print(
                        n, kind, stream, S.sum(), L.sum(), both.sum(), h.sum(), c.mean()
                    )
                if kind == "witness" and part != "all":
                    for role, v in [("S", S), ("L", L)]:
                        p = v.mean()
                        u = klbound(p, v.size, 0.05 / 36)
                        bounds.append(
                            dict(
                                **common,
                                stream=stream,
                                target=role,
                                p=p,
                                p_upper=u,
                                q_upper=transform(u, 0.05),
                                rho_min_20pct=max(
                                    0,
                                    NormalDist().inv_cdf(0.2) - NormalDist().inv_cdf(u),
                                )
                                ** 2
                                / 2
                                if u < 1
                                else 0,
                            )
                        )

                def avg(x):
                    return x.mean() if x.size else ""

                if stream != "deploy":
                    A = stack("adv")[ix, j // 16 : j // 16 + 4]
                    B = stack("pre")[ix, j // 16 : j // 16 + 4]
                    U = utility[ix, sl].reshape(S.shape)
                    P = score[ix, sl, 0].reshape(S.shape)

                    def gap(v):
                        return (
                            (v * L).sum(-1) / L.sum(-1).clip(1)
                            - (v * S).sum(-1) / S.sum(-1).clip(1)
                        )[h]

                    aa, uu, pp = map(gap, [A, U, P])
                    weight = (S & (abs(A) > 1e-8)).any(-1) & (L & (abs(A) > 1e-8)).any(
                        -1
                    )
                    groups.append(
                        dict(
                            **common,
                            stream=stream,
                            n=h.size,
                            dual=h.sum(),
                            both_nonzero=weight.sum(),
                            observed=h.mean(),
                            observed_ci=pool(rr[ix], h)["ci"],
                            predicted=c.mean(),
                            adv_gap=avg(aa),
                            PDMS_gap=avg(pp),
                            semantic_gap=avg(uu),
                            opposite_utility=(aa * uu < 0).sum(),
                            opposite_pdms=(aa * pp < 0).sum(),
                        )
                    )
                    for label, mask in [("S", S), ("L", L), ("all", np.ones_like(S))]:
                        rewards.append(
                            dict(
                                **common,
                                stream=stream,
                                branch=label,
                                count=mask.sum(),
                                adv=avg(A[mask]),
                                pre=avg(B[mask]),
                                PDMS=avg(P[mask]),
                                utility=avg(U[mask]),
                                positive=avg(A[mask] > 0),
                                max_score_error=err[ix].max(),
                            )
                        )
csvwrite(out / "events.csv", events)
csvwrite(out / "group_opportunity.csv", groups)
csvwrite(out / "reward_audit.csv", rewards)
csvwrite(out / "prior_bounds.csv", bounds)
csvwrite(out / "witnesses.csv", witnesses)
