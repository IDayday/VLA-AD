from blocks19 import *

out = W / "exports"
pack = [dict(np.load(W / "ranges" / f"{i}.npz")) for i in range(64, 144)]
rows = co["eval"]
stack = lambda k: np.stack([q[k] for q in pack])


def stat(z):
    p = pool(rows, z)
    return dict(mean=p["mean"], logs=p["logs"], lo=p["ci"][0], hi=p["ci"][1])


grid = stack("grid")
truth = stack("truth")
pred = stack("pred")
a = []
b = []
contrasts = []
goals = np.linspace(truth[:, 0], truth[:, 1], 9).T
good = ok(grid[..., :7]) & (grid[..., 7] > 0)
err = abs(grid[..., 8] - goals[:, None, None, None, :])
passed = good & (err <= 0.4)
names = pack[0]["names"].tolist()
for j, name in enumerate(names):
    for sl, kind in [(slice(1, -1), "interior"), ([0, 8], "ends")]:
        z = passed[:, :, j][:, :, :, sl]
        a.append(
            dict(
                arm=name,
                scope=kind,
                n=z.size,
                hits=int(z.sum()),
                valid=good[:, :, j][:, :, :, sl].mean(),
                mae=err[:, :, j][:, :, :, sl].mean(),
                **stat(z),
            )
        )
        if kind == "interior":
            print(name, z.sum(), round(z.mean(), 5))
for j, k in [
    (2, 6),
    (3, 7),
    (0, 1),
    (2, 3),
    (6, 7),
    (3, 1),
    (7, 5),
    (8, 9),
    (3, 9),
    (7, 9),
]:
    contrasts.append(
        dict(
            metric="hit",
            arm=names[j],
            base=names[k],
            **stat(passed[:, :, j, :, 1:-1].astype(float) - passed[:, :, k, :, 1:-1]),
        )
    )
for j, key in enumerate(["lower", "upper"]):
    contrasts.append(
        dict(
            metric="endpoint_MAE",
            arm=key,
            base="truth",
            **stat(abs(pred[:, j] - truth[:, j])),
        )
    )
op = stack("op")
methods = ["16x1", "8x2", "8+4x2", "ends", "dense", "zero_direct", "native"]
for k, code in enumerate(["m", "u"]):
    for j, key in enumerate(methods):
        z = op[:, :, k, :, j]
        valid = z[..., 9:17]
        hit = z[..., 17:]
        for label, sl in [
            ("both", slice(None)),
            ("smooth", slice(0, 1)),
            ("brisk", slice(1, 2)),
        ]:
            q = z[:, :, sl]
            best = q[..., 0]
            fresh = q[..., 1:9]
            f = valid[:, :, sl]
            p = hit[:, :, sl]
            b.append(
                dict(
                    code=code,
                    method=key,
                    target=label,
                    n=len(best.flatten()),
                    feedback=16 if j < 5 else 0,
                    selected=best.mean() if j < 5 else "",
                    redraw=fresh.mean(),
                    variance=fresh.var(-1, ddof=1).mean(),
                    hit_variance=p.var(-1, ddof=1).mean(),
                    hit_first=p[..., 0].mean(),
                    pass_first=f[..., 0].mean(),
                    pass_to_fail=((best > 0) & (f[..., 0] == 0)).sum() if j < 5 else "",
                    any_pass=(best > 0).sum() if j < 5 else "",
                    **stat(fresh[..., 0]),
                )
            )
            if label == "both" and (j < 5 or not k):
                print(
                    code,
                    key,
                    *(
                        round(v, 4)
                        for v in (best.mean(), fresh.mean(), fresh[..., 0].mean())
                    ),
                )
        for q in ("first", "redraw"):
            x = op[..., 1] if q == "first" else op[..., 1:9].mean(-1)
            for base in [0, 5, 6]:
                contrasts.append(
                    dict(
                        metric=q,
                        arm=code + key,
                        base=code + methods[base],
                        **stat(x[:, :, k, :, j] - x[:, :, k, :, base]),
                    )
                )
        if k:
            contrasts.append(
                dict(
                    metric="first",
                    arm="u" + key,
                    base="m" + key,
                    **stat(op[:, :, 1, :, j, 1] - op[:, :, 0, :, j, 1]),
                )
            )
csvwrite(out / "range_factorial.csv", a)
csvwrite(out / "fresh_execution.csv", b)
csvwrite(out / "range_pairs.csv", contrasts)
