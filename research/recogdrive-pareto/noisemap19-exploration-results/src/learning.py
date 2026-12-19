"""Evaluate actual standard-input one-plan curves, no best-of-k."""
from protocol import *
import curves

meta = get(W / "head_steps.json")
with np.load(W / "heads_eval.npz") as a:
    z, tgt, small = [a[k] for k in ("scores", "tgt", "small")]
if (W / "base_eval.npz").exists():
    with np.load(W / "base_eval.npz") as a:
        np.testing.assert_allclose(a["scores"], z[:, :, :9], atol=1e-6, rtol=0)
assert len(z) == len(meta) == 86
f = ok(z)
valid = f & (z[:, :, 7] > 0)
sc = z[:, :, 0]
nc = z[:, :, 1]
goal = valid & (sc >= 0.9)
old = goal[0]
retained = goal & old & (z[:, :, 9] == z[0, :, 9])
gained = goal & ~old
allrows = []
metrics = []
budget = [0, 1, 2, 4, 8, 12, 16]
folds = {
    "train": np.arange(296),
    "dev": np.arange(296, 392),
    "hold": np.arange(392, 648),
    "positive": small,
}
for name, ids in folds.items():
    for i, row in enumerate(meta):
        if name == "positive" and row["arm"] != "positive":
            continue
        for sub in ["all", "eligible"] if name != "positive" else ["all"]:
            j = ids if sub == "all" else ids[tgt[ids, 0] >= 0]
            metrics.append(
                dict(
                    **row,
                    fold=name,
                    population=sub,
                    n=len(j),
                    no_pair=(tgt[j, 0] < 0).sum(),
                    PDMS=sc[i, j].mean(),
                    p05=np.quantile(sc[i, j], 0.05),
                    F=f[i, j].mean(),
                    NC=nc[i, j].mean(),
                    valid=valid[i, j].mean(),
                    gated=(sc[i, j] * valid[i, j]).mean(),
                    old=old[j].sum(),
                    retained=retained[i, j].sum(),
                    new=gained[i, j].sum(),
                    lost=(old[j] & ~goal[i, j]).sum(),
                    reached=goal[i, j].sum()
                )
            )
csvwrite(out / "learning.csv", metrics)


def area(a):
    return ((a[:, :, :-1] + a[:, :, 1:]) * np.diff(budget) / 2).sum(-1) / 16


def plan(a):
    s, l = a.shape
    mu = a.mean()
    inter = a - a.mean(0) - a.mean(1, keepdims=True) + mu
    vi = (inter**2).sum() / ((s - 1) * (l - 1))
    vs = max(0, a.mean(1).var(ddof=1) - vi / l)
    vl = max(0, a.mean(0).var(ddof=1) - vi / s)
    se = (vs / s + vl / l + vi / s / l) ** 0.5
    rng = np.random.default_rng(19208)
    b = rng.multinomial(s, np.full(s, 1 / s), 5000) @ (a - mu) / s
    d = (b * rng.multinomial(l, np.full(l, 1 / l), 5000)).sum(1) / l
    return dict(
        seed=vs,
        log=vl,
        interaction=vi,
        se=se,
        mde80=2.8 * se,
        exploratory_shift=0.002,
        resample_detection=((np.abs(d + 0.002) > 1.96 * se)).mean(),
    )


for metric, arr in dict(PDMS=sc, F=f, NC=nc, gated=sc * valid).items():
    rr = read("hold")
    assert len(set(map(group, rr))) == 64 and all(
        len(set(map(group, rr[j : j + 4]))) == 1 for j in range(0, 256, 4)
    )
    logs = arr[:84, folds["hold"]].reshape(84, 64, 4).mean(-1)
    lookup = {}
    rows = []
    for i, r in enumerate(meta[:84]):
        lookup[r["arm"], r["seed"], r["step"]] = logs[i]
        for l, v in enumerate(logs[i]):
            rows.append(
                dict(arm=r["arm"], seed=r["seed"], log=l, budget=r["step"], value=v)
            )
    for seed in range(3):
        for j in budget:
            lookup["frozen", seed, j] = logs[0]
            for l, v in enumerate(logs[0]):
                rows.append(dict(arm="frozen", seed=seed, log=l, budget=j, value=v))
    if metric == "PDMS":
        csvwrite(W / "curves.csv", rows)

    def matrix(arm):
        return np.array(
            [[lookup[arm, s, b] for b in budget] for s in range(3)]
        ).transpose(0, 2, 1)

    for arm, base in [
        ("union", "within"),
        ("within", "native"),
        ("union", "shuffle"),
        ("union", "frozen"),
        ("native", "frozen"),
    ]:
        r = curves.compare(rows, arm, base, 16)
        d = matrix(arm) - matrix(base)
        a = area(d)
        np.testing.assert_allclose(a.mean(), r["mean_area_difference"]["mean"])
        last = d[:, :, -2:].mean(-1)
        rng = np.random.default_rng(20261219)
        boot = (
            (rng.multinomial(3, np.ones(3) / 3, 4000) / 3 @ last)
            * rng.multinomial(64, np.ones(64) / 64, 4000)
        ).sum(1) / 64
        allrows.append(
            dict(
                metric=metric,
                arm=arm,
                control=base,
                delta=r["delta"],
                area=a.mean(),
                by_seed=a.mean(1),
                ci=r["mean_area_difference"]["crossed_percentile95"],
                terminal=r["final_difference"]["mean"],
                terminal_ci=r["final_difference"]["crossed_percentile95"],
                last_quarter=last.mean(),
                quarter_ci=np.percentile(boot, [2.5, 97.5]),
            )
        )
        if metric == "PDMS" and base == "within":
            put(out / "power.json", plan(a))
csvwrite(out / "curves_summary.csv", allrows)
first = []
for arm in ("union", "native", "within", "shuffle", "frozen"):
    for s, q in enumerate(matrix(arm).mean(1)):
        k = np.flatnonzero(q >= q[0] + 0.002)
        first.append(
            dict(
                arm=arm,
                seed=s,
                exploratory_delta=0.002,
                epoch=budget[k[0]] if k.size else 16,
                censored=not k.size,
            )
        )
csvwrite(out / "attainment.csv", first)
for m in metrics:
    if m["arm"] == "positive" and m["population"] == "all":
        print(m)
print(allrows[0])
