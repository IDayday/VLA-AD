"""Per-log endpoints, solver coverage and independent single-action evaluation."""

from common19 import *
from adapter import names, methods, budgets


def aggregate():
    co = get(W / "acohort.json")
    meta = get(W / "roadmeta.json")
    table = {}
    for k in ("natural", "turn"):
        rows = [meta[str(r["idx"])] for r in samples[k]]
        table[k] = {
            name: sum(r.get(name, 0) for r in rows)
            for name in [
                "gt",
                "n",
                "F",
                "route",
                "ambiguous",
                "path",
                "duplicate",
                "kept",
                "ge2",
                "ge3",
                "ge5",
                "eligible",
                "mid",
                "cross",
                "ordered",
            ]
        }
        table[k].update(n_frames=len(rows), two_dedup=sum(r["kept"] >= 2 for r in rows))
    copy = []
    for r in co["all"]:
        i = r["idx"]
        e = meta[str(i)]
        with np.load(W / "roads" / f"{i}.npz") as f:
            y = f["y"]
            valid = f["path"] & f["F"] & (f["source"] != 2)
            y = y[valid]
            dup = np.r_[y, np.repeat(y.min(), len(y))]

            def cells(v):
                return np.unique(np.rint(v / 0.25)) * 0.25

            copy.append(
                [
                    abs(np.median(y) - np.median(dup)),
                    abs(np.median(cells(y)) - np.median(cells(dup))),
                    abs((max(y) + min(y) - max(dup) - min(dup)) / 2),
                ]
            )
    solver = {}
    for k in ("pilot", "fit", "cal", "eval"):
        vals = []
        for r in co[k]:
            with np.load(W / "solved" / f"{r['idx']}.npz") as f:
                vals.append(f["success"])
        a = np.array(vals)
        solver[k] = dict(
            n=len(a),
            attempts=a.size,
            successes=a.sum(),
            by_point=a.any(1).sum(0),
            all_points=a.any(1).all(1).sum(),
            first_round=a[:, :3].any(1).sum(),
            unresolved=(~a.any(1)).sum(),
        )
    put(
        W / "flow.json",
        dict(screen=table, solver=solver, duplicate_mean_m=np.mean(copy, 0)),
    )
    print(table, solver["eval"], np.mean(copy, 0))


def report():
    co = get(W / "acohort.json")
    curves = []
    control = []
    summary = {}
    for k, start in zip(("pilot", "cal", "eval"), [0, 32, 64]):
        rr = co[k]
        n = len(rr)
        raw = []
        for i, r in enumerate(rr, start):
            with np.load(W / "execute" / f"{i:03}.npz") as a:
                assert a["idx"] == r["idx"]
                raw.append(dict(a))

        def read(key):
            return np.stack([u[key] for u in raw])

        lo, hi = read("truth").T
        targets = np.linspace(lo, hi, 9).T
        limits = read("limits")
        val = read("stat")
        f = ok(val[..., :7])
        onpath = val[..., 7] > 0
        y = val[..., 8]
        joint = onpath & f & (np.abs(y - targets[:, None, None, None, :]) <= 0.4)
        new = (
            np.minimum(
                abs(y - lo[:, None, None, None, None]),
                abs(y - hi[:, None, None, None, None]),
            )
            > 0.4
        ) & joint
        w = joint[:, :, :, :, 1:-1]
        primary = w[:, :, names.index("relative")]
        dep = read("deploy")
        goals = read("goals")
        speed = np.load(W / "context.npz")["x"][start : start + n, 0]
        auto = np.argmin(abs(np.linspace(*limits.T, 9).T - 4 * speed[:, None]), axis=1)
        for j, method in enumerate(names):
            a = val[:, :, j]
            uncond = np.stack([b[..., m, :] for b, m in zip(a, auto)])
            axes = y[:, :, j]
            keep = f[:, :, j] & onpath[:, :, j]
            uf = ok(uncond[..., :7])
            control.append(
                dict(
                    fold=k,
                    method=method,
                    frames=n,
                    draws=axes.size,
                    F=f[:, :, j].mean(),
                    path=onpath[:, :, j].mean(),
                    interior_n=primary.size,
                    interior=w[:, :, j].sum(),
                    new=new[:, :, j, :, 1:-1].sum(),
                    endpoints=joint[:, :, j, :, [0, 8]].mean(),
                    seed=w[:, :, j].mean((0, 2, 3)),
                    spread_m=axes.std(2).mean(),
                    strict_order=(np.diff(axes, axis=-1) > 0.05).all(-1).mean(),
                    ordered_span_m=np.where(
                        keep.all(-1) & (np.diff(axes, axis=-1) > 0).all(-1),
                        axes[..., -1] - axes[..., 0],
                        0,
                    ).mean(),
                    auto_PDMS=100 * uncond[..., 0].mean(),
                    auto_F=uf.mean(),
                    auto_EP=uncond[..., 3].mean(),
                    lost_vs_raw=(f[:, :, names.index("raw")] & ~f[:, :, j]).sum(),
                    reject=0,
                )
            )
        t = goals[:, :, 0][:, None, :, None, None]
        weight = goals[:, :, 1][:, None, :, None, None]
        keep = ok(dep[..., :7]) & (dep[..., 7] > 0)
        util = keep * (
            (1 - weight) * np.exp(-abs(dep[..., 8] - t) / 3) + weight * dep[..., 9]
        )
        best = read("best")
        for j, m in enumerate(methods):
            for h, b in enumerate(budgets):
                v = util[:, :, :, j, h]
                contrasts = pool(rr, util[:, :, :, 0, h] - v)
                curves.append(
                    dict(
                        fold=k,
                        method=m,
                        budget=b,
                        frames=n,
                        actual=v.mean(),
                        seed=v.mean((0, 2)),
                        by_task=v.mean((0, 1)),
                        F=ok(dep[:, :, :, j, h, :7]).mean(),
                        path=(dep[:, :, :, j, h, 7] > 0).mean(),
                        search_best=best[:, :, :, j, h].mean(),
                        relative_minus=contrasts["mean"],
                        ci=contrasts["ci"],
                    )
                )
        summary[k] = dict(
            bounds_mae=np.abs(limits - read("truth")).mean(0),
            width_mean=(hi - lo).mean(),
            main=pool(rr, util[:, :, :, 0, 2] - util[:, :, :, 3, 2]),
            joint=pool(rr, primary.astype(float) - w[:, :, names.index("physical")]),
            given=pool(
                rr, primary.astype(float) - w[:, :, names.index("meters_given")]
            ),
            project=pool(rr, util[:, :, :, 0, 2] - util[:, :, :, 1, 2]),
            dense=pool(rr, util[:, :, :, 0, 2] - util[:, :, :, 2, 2]),
            solver=pool(rr, util[:, :, :, 0, 2] - util[:, :, :, 5, 2]),
        )
        print(
            k,
            [
                (m, round(summary[k][m]["mean"], 6))
                for m in ("main", "joint", "given", "project", "dense", "solver")
            ],
        )
    put(W / "main_a.json", summary)
    csvwrite(W / "feedback.csv", curves)
    csvwrite(W / "controls.csv", control)


if __name__ == "__main__":
    aggregate()
    report()
