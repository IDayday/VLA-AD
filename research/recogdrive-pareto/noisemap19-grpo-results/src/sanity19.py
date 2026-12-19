"""Additional pooled checks. Statistics only, no arm selection."""
from blocks19 import *
import io

out = W / "exports"


def read(index):
    name = f"{index//4:02}{index%4}D.npz"
    with np.load(io.BytesIO((W / "paired" / name).read_bytes())) as z:
        return {k: z[k].astype(float) for k in ["out", "first", "last", "head"]}


from concurrent.futures import ThreadPoolExecutor

with ThreadPoolExecutor(6) as ex:
    raw = list(ex.map(read, range(128)))
rows = []
costs = list(csv.DictReader((out / "coupling.csv").open()))
for n in ["all", "init", "four", "null"]:
    p = {}
    for k in ["out", "first", "last", "head"]:
        z = dict(np.load(W / f"probe_{k}_{n}.npz"))
        p[k] = np.stack([z["a"], z["twin"], z["iid"], np.stack([r[k] for r in raw])])
    den = lambda t: np.sqrt(((t[0, :64] - t[2, :64]) ** 2).sum(1).mean())
    p["joint"] = np.concatenate([p[k] / den(p[k]) for k in ["out", "first", "last"]], 2)
    for k, a in p.items():
        for f, s in [
            ("dev", slice(64)),
            ("check", slice(64, None)),
            ("all", slice(None)),
        ]:
            x, b, c, d = a[:, s]

            def var(w, g):
                v = w.reshape(len(w) // 4, 4, -1)
                t = v.mean(1)
                q = (v * v).sum(2).mean(1)
                return g @ q - ((g @ (t @ t.T)) * g).sum(1)

            size = len(x) // 4
            weights = np.vstack(
                [
                    np.full(size, 1 / size),
                    np.random.default_rng(190222).multinomial(
                        size, np.ones(size) / size, 2000
                    )
                    / size,
                ]
            )

            def v(y):
                return var((x + y) * 0.5, weights)

            co = next(
                r for r in costs if (r["block"], r["fold"], r["transform"]) == (k, f, n)
            )
            mul = (
                float(co["pair_over_more_cost"])
                * float(co["more_var"])
                / float(co["pair_var"])
            )
            ratio = mul * v(b) / v(d)
            strongest = np.maximum(ratio, float(co["ratio"]) * v(b) / v(c))
            rows.append(
                dict(
                    block=k,
                    fold=f,
                    transform=n,
                    cost_vs_D=mul,
                    vs_D=ratio[0],
                    ci_D=np.quantile(ratio[1:], [0.025, 0.975]),
                    vs_best=strongest[0],
                    ci_best=np.quantile(strongest[1:], [0.025, 0.975]),
                )
            )
csvwrite(out / "direct_variance.csv", rows)
# For single-trajectory reward only, subtract an independent baseline using the other 15 draws.
a = [dict(np.load(W / "finite" / f"{j}.npz")) for j in range(32)]
u = np.stack([x["u"] for x in a]).reshape(32, 2, 16)
r = np.stack([x["r"] for x in a]).reshape(32, 8, 2, 16, 7)
y = r[:, 0, :, :, 0]
v = (y - (y.sum(2, keepdims=True) - y) / 15) * u


def estimate(q):
    q = q.reshape(32, -1).mean(1)
    return dict(
        mean=q.mean(),
        ci=np.percentile(
            np.random.default_rng(19401).choice(q, (5000, 32)).mean(1), [2.5, 97.5]
        ),
    )


put(
    out / "control.json",
    dict(
        score_loo=estimate(v),
        raw_projection=estimate(u),
        gap_fd05=estimate(v - (r[:, 4, :, :, 0] - r[:, 5, :, :, 0]) / 0.1),
    ),
)
