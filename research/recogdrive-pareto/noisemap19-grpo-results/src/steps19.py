from blocks19 import *

out = W / "exports"
a = [dict(np.load(W / "updates" / f"{j:02}.npz")) for j in range(16)]
names = a[0]["names"].tolist()
z = np.stack([v["scores"] for v in a])
s = (
    z.reshape(8, 2, 16, 2, len(names), 16, 7)
    .transpose(0, 2, 1, 3, 4, 5, 6)
    .reshape(8, 64, len(names), 16, 7)
)
assert (
    np.array_equal(s[:, :, :1], np.repeat(s[:1, :, :1], 8, 0)) and np.isfinite(s).all()
)
rows = []
compare = []
for n in range(9):
    for key in ["first", "redraw", "eight", "extra8", "all16"]:
        sel = dict(
            first=0, redraw=4, eight=slice(8), extra8=slice(8, 16), all16=slice(None)
        )[key]
        b = s[n : n + 1 if n < 8 else None] if n < 8 else s
        for j, name in enumerate(names):
            x = b[:, :, j, sel]
            base = b[:, :, 0, sel]
            d = x[..., 0] - base[..., 0]
            row = dict(
                seed=n if n < 8 else "all",
                draw=key,
                arm=name,
                n=d.size,
                pdms=x[..., 0].mean(),
                gain=d.mean(),
                F=ok(x).mean(),
                deltaF=ok(x).mean() - ok(base).mean(),
                NC=x[..., 1].mean(),
                DAC=x[..., 2].mean(),
                EP=x[..., 3].mean(),
                TTC=x[..., 4].mean(),
                comfort=x[..., 5].mean(),
                DDC=x[..., 6].mean(),
                tail=np.quantile(x[..., 0], 0.05),
                was_pass_now_fail=(ok(base) & ~ok(x)).mean(),
                l2=a[2 * (n % 8)]["sizes"][j] if n < 8 else "",
            )
            rows.append(row)
        if n == 8:
            for n1, n2 in [
                ("pair", "iid"),
                ("pair", "more"),
                ("pair", "noop"),
                ("positive0.25", "random0.25"),
                ("positive0.25", "positive0.0"),
                ("A", "B"),
                ("iid", "more"),
            ]:
                x = b[:, :, names.index(n1), sel, 0] - b[:, :, names.index(n2), sel, 0]
                perlog = pool(samples["cal"][:64], x.mean(0))
                means = x.reshape(8, -1).mean(1)
                q = np.random.default_rng(1220).choice(means, (5000, 8)).mean(1)
                compare.append(
                    dict(
                        draw=key,
                        arm=n1,
                        base=n2,
                        mean=x.mean(),
                        training_sd=means.std(ddof=1),
                        seed_ci=np.quantile(q, [0.025, 0.975]),
                        logs=perlog["logs"],
                        log_ci=perlog["ci"],
                    )
                )
                if key in ("first", "all16"):
                    print(
                        key,
                        n1,
                        n2,
                        round(x.mean() * 100, 4),
                        np.round(100 * perlog["ci"], 3),
                    )
csvwrite(out / "step_eval.csv", rows)
csvwrite(out / "step_pairs.csv", compare)
v = dict(np.load(W / "heads.npz"))
target = v["C"][:64].mean(0)
dots = []
h = v["sign"][64:96:4]
for label, x in [("first", s[:, :, :, 0, 0]), ("all16", s[..., 0].mean(-1))]:
    pred = []
    actual = []
    for j, n in enumerate(["A", "all"]):
        g = v[n][64:96:4]
        g = g / np.maximum(1, np.linalg.norm(g, axis=1, keepdims=True))
        pred.append((g / (abs(g) + 1e-8)) @ target * 1e-4)
        actual.append((x[:, :, j + 1] - x[:, :, 0]).mean(1))
    y = np.subtract(*actual)
    p = np.subtract(*pred)
    dots.append(
        dict(
            draw=label,
            corr=float(np.corrcoef(p, y)[0, 1]),
            odd_abs=abs(y).mean(),
            predicted_tilt=(p * h).mean() * 0.125,
            observed_single_tilt=(y * h).mean() * 0.125,
            rmse=np.sqrt(np.mean((p - y) ** 2)),
            same_sign=int((p * y > 0).sum()),
            paired_redraw_abs=np.mean(
                abs(
                    (s[:, :, 5, 0, 0] - s[:, :, 0, 0, 0]).mean(1)
                    - (s[:, :, 5, 4, 0] - s[:, :, 0, 4, 0]).mean(1)
                )
            ),
        )
    )
print(dots)
put(out / "alignment.json", dots)
