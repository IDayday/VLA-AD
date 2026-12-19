from protocol import *
from signals import four_way


def collect(n, j):
    with np.load(W / n / f"{j:02}.npz") as a:
        return dict(a)


g = np.stack([collect("bc", j)["g"] for j in range(32)]).astype(float)


def ratio(g):
    within = g.var(1, ddof=1).sum(-1).mean()
    across = g.mean(1).var(0, ddof=1).sum()
    return within, across, 0.75 * within / (across + 0.75 * within)


x = g[:, :, 1]
within, across, reduction = ratio(x)
r = np.random.default_rng(19197)
# Only folded vectors and Gram entries needed for resampling.
q = x.mean(1)
m = q @ q.T
w = r.multinomial(32, np.ones(32) / 32, 5000) / 32
a = w @ x.var(1, ddof=1).sum(-1)
b = (w @ np.diag(m) - ((w @ m) * w).sum(1)) * 32 / 31
put(
    out / "variance.json",
    dict(
        batches=32,
        calls=128,
        shared=96,
        within=within,
        bc_within=ratio(g[:, :, 0])[0],
        mean4=across,
        single=across + 0.75 * within,
        reduction=reduction,
        interval=np.percentile(0.75 * a / (b + 0.75 * a), [2.5, 97.5]),
        max_gap=abs((x - g[:, :, 0]) - (x - g[:, :, 0])[:, :1]).max(),
    ),
)
c = [collect("coins", j) for j in range(16)]
scores = (
    np.stack([d["scores"] for d in c])
    .reshape(8, 2, 16, 2, 9, 4, 7)
    .transpose(0, 2, 1, 3, 4, 5, 6)
    .reshape(8, 64, 9, 4, 7)
)
assert np.ptp(scores[:, :, 0], axis=0).max() < 1e-5


def norm(x):
    return np.linalg.norm(x, axis=-1)


records = []
opt = []
for i, z in enumerate(scores):
    h = c[2 * i]["sign"]
    dx = c[2 * i]["steps"]
    np.testing.assert_array_equal(h, c[2 * i + 1]["sign"])
    np.testing.assert_allclose(dx, c[2 * i + 1]["steps"], atol=1e-7, rtol=0)
    dr, dw = dx[:4], dx[4:]
    for j, (s, t) in enumerate(zip(dr, dw)):
        opt.append(
            dict(
                trial=i,
                cell=j,
                reset=norm(s),
                restored=norm(t),
                cosine=(s @ t) / (norm(s) * norm(t)),
            )
        )
    for j, arm in enumerate(["reset", "restored"]):
        for name, v in dict(PDMS=z[:, :, :, 0], F=ok(z), NC=z[:, :, :, 1]).items():
            means = v.mean(-1)
            delta = means[:, 1 + j * 4 : 5 + j * 4] - means[:, 0, None]
            u = delta.T.reshape(2, 2, -1)
            for scale in [0, 0.25, 0.5, -0.25, -0.5]:
                integral = four_way(u, h * np.sign(scale), abs(scale))
                records.append(
                    dict(
                        trial=i,
                        metric=name,
                        arm=arm,
                        scale=scale,
                        h=h,
                        base=means[:, 0].mean(),
                        cells=u.mean(-1).ravel(),
                        delta=integral.mean(),
                        vs_uniform=integral.mean() - u.mean(),
                    )
                )
csvwrite(out / "integrals.csv", records)
csvwrite(out / "adam.csv", opt)
for arm in ["reset", "restored"]:
    print(
        arm,
        [
            (
                s,
                np.mean(
                    [
                        r["vs_uniform"]
                        for r in records
                        if r["metric"] == "PDMS" and r["scale"] == s and r["arm"] == arm
                    ]
                ),
            )
            for s in [0.25, 0.5, -0.5]
        ],
    )
print({k: np.mean([r[k] for r in opt]) for k in ["reset", "restored", "cosine"]})
print(get(out / "variance.json"))
