"""Stratify losses on old successes, retaining the same original denominator."""
from stats20 import *

src = P1 / "attribution/e50"
aux = np.memmap(
    Path(os.environ["FEATURE_LOCAL"]) / "small.dat",
    mode="r",
    dtype="float32",
    shape=(103288, 24),
)
out = {}
for j in [0, 1]:
    with np.load(src / f"frozen/panel-{j}.npz") as a:
        ids = a["ids"]
        logs = a["logs"]

    def read(tag):
        d = np.load(src / f"g19/eval/60/{tag}/score-{j}.npz")
        np.testing.assert_array_equal(ids, d["ids"])
        return d["y"][:, :16].reshape(-1, 2, 8, 9), d["near"][:, :16].reshape(
            -1, 2, 8
        ).astype(bool)

    old, near = read("G0")
    new, _ = read("G2")
    x = aux[ids]
    nav = x[:, 12:16].argmax(1)
    speed = np.linalg.norm(x[:, 20:22], axis=1)
    z = np.arange(8)

    def hit(y):
        return (y[..., 7] == 1) & (y[..., 8] == z) & (y[..., 0] >= 0.90)

    good = hit(old)
    kept = hit(new)
    single = good.sum(1, keepdims=True) == 1
    levels = {
        "all": True,
        "old_near": near,
        "away": ~near,
        "single_of_two": single,
        "both_keys": ~single,
        "stationary": (speed < 0.5)[:, None, None],
        "moving": (speed >= 0.5)[:, None, None],
    }
    for k in range(8):
        levels[f"intent{k}"] = z == k
    for k in np.unique(nav):
        levels[f"nav{k}"] = (nav == k)[:, None, None]
    for low, high in [(0, 2), (2, 5), (5, 10), (10, 1e4)]:
        levels[f"speed_{low}"] = ((speed >= low) & (speed < high))[:, None, None]
    report = {}
    for k, op in levels.items():
        mask = good & op
        fail = new[mask][:, [1, 2, 4, 5, 6]] < 0.999999
        a = groups(dict(d=mask, n=mask & kept), logs)
        rng = np.random.default_rng(2071)
        prob = rng.multinomial(len(a), np.ones(len(a)) / len(a), 10000) @ a
        nonzero = prob[:, 0] > 0
        report[k] = dict(
            denominator=int(mask.sum()),
            kept=int(kept[mask].sum()),
            fails=int(fail.any(1).sum()),
            overlapping_failures=fail.sum(0),
            multiple=int((fail.sum(1) > 1).sum()),
            undefined=int((~nonzero).sum()),
            ratio=float(a[:, 1].sum() / a[:, 0].sum()) if mask.any() else None,
            interval=np.quantile(prob[nonzero, 1] / prob[nonzero, 0], [0.025, 0.975])
            if nonzero.any()
            else None,
        )
    out[str(len(ids))] = report
dump(ROOT / "strata.json", out)
