"""Raw empirical variance of each averaged estimator, including D. Resample source blocks."""
from blocks19 import *

out = W / "exports"
data = list(csv.DictReader((out / "coupling.csv").open()))
res = []
for n in ["all", "init", "four", "null"]:
    for p in ["joint", "head", "first", "last", "out"]:
        z = dict(np.load(W / f"probe_{p}_{n}.npz"))
        for split, s in [
            ("dev", slice(64)),
            ("check", slice(64, None)),
            ("all", slice(None)),
        ]:
            a, b, c = [z[k][s] for k in ["a", "twin", "iid"]]
            row = next(
                r
                for r in data
                if r["block"] == p and r["transform"] == n and r["fold"] == split
            )
            # A/C/D differ in contexts for D. Estimate pair vs same-context IID without a between-log subtraction.
            u = (a + b) * 0.5
            v = (a + c) * 0.5
            g = len(a) // 4

            def components(x):
                center = x.reshape(g, 4, -1).mean(1)
                energy = np.square(x).sum(1).reshape(g, 4).mean(1)
                return center @ center.T, energy

            def variance(q, w):
                gram, energy = q
                return w @ energy - ((w @ gram) * w).sum(1)

            w = np.vstack(
                [
                    np.full(g, 1 / g),
                    np.random.default_rng(141).multinomial(g, np.ones(g) / g, 2000) / g,
                ]
            )
            ratio = (
                float(row["ratio"])
                * variance(components(u), w)
                / variance(components(v), w)
            )
            # Within-log estimate using four independent replicas per context
            def within(x):
                return x.reshape(g, 4, -1).var(1, ddof=1).sum(1)

            conditional = (w @ within(u)) / (w @ within(v))
            res.append(
                dict(
                    fold=split,
                    block=p,
                    arm=n,
                    empirical_ratio=ratio[0],
                    interval=np.quantile(ratio[1:], [0.025, 0.975]),
                    within_ratio=conditional[0],
                    within_ci=np.quantile(conditional[1:], [0.025, 0.975]),
                )
            )
csvwrite(out / "robustness.csv", res)
