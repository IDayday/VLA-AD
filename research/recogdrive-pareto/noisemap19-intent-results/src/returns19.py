from common19 import *
from statistics import NormalDist
from retime import dist


def transform(p, r):
    z = NormalDist()
    return z.cdf(z.inv_cdf(p) + np.sqrt(2 * r)) if 0 < p < 1 else p


def klbound(p, n, level):
    # Fixed frame-specific Bernoulli probabilities, independent fresh noise.
    lo = p
    hi = 1.0
    if p >= 1:
        return 1.0
    for _ in range(52):
        m = (lo + hi) / 2
        if m == 1:
            break
        d = (p * np.log(p / m) if p else 0) + (1 - p) * np.log((1 - p) / (1 - m))
        if d * n > np.log(1 / level):
            hi = m
        else:
            lo = m
    return hi


def bounds():
    rr = samples["eval"]
    a = load(W / "prior", rr, "score", "xy", "v")
    y = dist(a["xy"])
    f = ok(a["score"])
    rows = []
    pack = []
    for k in [2, 4, 8]:
        center = np.maximum(a["v"] * 4, k)
        centers = center[:, None] + np.arange(k) * 2 - (k - 1)
        hit = (np.abs(y[:, :, None] - centers[:, None]) <= 0.8) & f[:, :, None]
        assert hit.sum(-1).max() <= 1
        for r in [0.01, 0.05, 0.2]:
            pack.append(dict(k=k, rho=r, upper=transform(1 / k, r), goal=0.8))
        for j in range(k):
            difficulty = hit[:, :16, j].sum(1) + hit[:, 80:, j].sum(1)
            for label, mask in [
                ("all", difficulty >= 0),
                ("unseen", difficulty == 0),
                ("few", (difficulty > 0) & (difficulty <= 4)),
                ("common", difficulty >= 5),
            ]:
                if not mask.any():
                    continue
                h = hit[mask, 16:80, j]
                p = h.mean()
                upper = klbound(p, h.size, 0.05 / 56)
                rows.append(
                    dict(
                        k=k,
                        index=j,
                        stratum=label,
                        n=int(mask.sum()),
                        draws=h.size,
                        hits=h.sum(),
                        p=p,
                        p_upper=upper,
                        **{
                            "q" + str(r): transform(upper, r) for r in [0.01, 0.05, 0.2]
                        },
                    )
                )
    put(W / "bounds.json", dict(coverage=rows, packing=pack))
    print(
        "bounds",
        [
            (r["k"], r["index"], r["n"], round(r["q0.05"], 4))
            for r in rows
            if r["stratum"] == "unseen"
        ],
    )


def retest():
    rr = samples["eval"]
    folder = W / "retest"
    a = load(
        folder,
        rr,
        "score",
        "xy",
        "stats",
        "sign",
        "cos",
        "v",
        "dir",
        "raw",
        "std",
        "prefix",
        "error",
    )
    keys = get(folder / "arms.json")
    y = a["score"].reshape(len(rr), 12, -1, 7)
    assert y.shape[2] == len(keys)
    x = a["xy"].reshape(len(rr), 12, -1, 8, 2)

    def pull(key):
        return [keys.index(key + str(j)) for j in range(3)]

    rows = {}
    zs = {}
    fail = {}
    for name in [
        "TT",
        "TS",
        "ST",
        "SS",
        "VTT",
        "VTS",
        "VST",
        "VSS",
        "half",
        "gate",
        "initial",
        "all",
        "reflect",
        "flip",
        "reflectzero",
        "flipzero",
        "det",
    ]:
        ix = pull(name)
        b = keys.index("D0") if name == "det" else 0
        base = y[:, :, b : b + 1]
        z = y[:, :, ix]
        val = (z[..., 0] - base[..., 0]) * 100
        zm = ok(z)
        bm = ok(base)
        if name == "reflectzero":
            assert abs(val).max() < 1e-6
        loss = bm & ~zm
        fail[name] = loss
        stats = a["stats"][:, :, ix] if name != "det" else None
        rows[name] = dict(
            delta=pool(rr, val),
            seed=val.mean((0, 1)),
            base=100 * base[..., 0].mean(),
            wins=(zm & ~bm).sum(),
            losses=loss.sum(),
            loss_frames=loss.any((1, 2)).sum(),
            repeated_frames=(loss.any(2).sum(1) >= 2).sum(),
            new_fails=(
                (base[..., [1, 2, 4, 5, 6]] >= 0.999999)
                & (z[..., [1, 2, 4, 5, 6]] < 0.999999)
            ).sum((0, 1, 2)),
            ep=(z[..., 3] - base[..., 3]).mean(),
            rms_xy=np.sqrt(((x[:, :, ix] - x[:, :, b : b + 1]) ** 2).mean()),
            energy=None
            if stats is None
            else [stats[..., 0].mean(), stats[..., 0].max()],
            active=None if stats is None else (stats[..., 0] > 0).mean(),
            rms_state=None if stats is None else np.sqrt(stats[..., 2].mean() / 24),
            saturation=None if stats is None else stats[..., 1].mean(),
        )
        zs[name] = val
    cols = {}
    for j, t in enumerate(["T", "S", "VT", "VS"]):
        left, right = t + "T", t + "S"
        d = a["cos"][:, :, j::4]
        cols[t] = dict(
            cos=d.mean(),
            quantile=np.percentile(d, [1, 50, 99]),
            diff=pool(rr, zs[left] - zs[right]),
            rms_xy=np.sqrt(((x[:, :, pull(left)] - x[:, :, pull(right)]) ** 2).mean()),
        )
    sy = y[:, :, 0:1, 0] * 100
    ratio = 0.5 * a["sign"] * sy
    # Uncentered density-ratio differences plus an independent deterministic baseline.
    ratio_center = 0.5 * a["sign"] * (sy - 95.0)
    old = load(X / "deploy/eval", rr, "score")
    kk = get(X / "deploy/eval/arms.json")
    old = old["score"].reshape(len(rr), 4, len(kk), 7)
    was = ok(old[:, :, :1]) & ~ok(
        old[:, :, [kk.index(f"cross_{s}_4_prefix_0.05") for s in range(3)]]
    )
    prior = was.any((1, 2))
    assert prior.sum() == 2 and was.sum() == 4
    trace = []
    for mask in [prior, ~prior]:
        trace.append(
            dict(
                n=mask.sum(),
                cells=fail["TT"][mask].size,
                loss=fail["TT"][mask].sum(),
                any=fail["TT"][mask].any((1, 2)).sum(),
                base_fail=(~ok(y[mask, :, 0])).sum(),
                delta=zs["TT"][mask].mean(),
            )
        )
    speed = []
    for lo, hi in [(0, 2), (2, 8), (8, 1000)]:
        m = (a["v"] >= lo) & (a["v"] < hi)
        if m.any():
            speed.append(
                dict(
                    speed=[lo, hi],
                    n=m.sum(),
                    delta=zs["TT"][m].mean(),
                    losses=fail["TT"][m].sum(),
                )
            )
    put(
        W / "b1.json",
        dict(
            methods=rows,
            paired=cols,
            ratio=pool(rr, ratio),
            centered=pool(rr, ratio_center),
            prior_flips=trace,
            speed=speed,
            error=a["error"].max(),
        ),
    )
    print("same head", cols["T"]["cos"], cols["T"]["diff"]["mean"], trace)
    print([(k, round(v["delta"]["mean"], 5), v["losses"]) for k, v in rows.items()])


if __name__ == "__main__":
    bounds()
    retest()
