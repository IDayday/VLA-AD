from blocks19 import *
import probe

names = ["A", "C", "D", "init", "four", "all", "null"]
out = W / "exports"
out.mkdir(exist_ok=True)


def arrays(n):
    import io

    def read(i):
        with np.load(
            io.BytesIO((W / "paired" / f"{i//4:02}{i%4}{n}.npz").read_bytes())
        ) as z:
            a = {
                k: z[k].astype(float)
                for k in [
                    "first",
                    "last",
                    "out",
                    "seconds",
                    "memory",
                    "head",
                    "v_scores",
                    "v_raw",
                    "v_adv",
                    "v_scale",
                    "v_lp",
                    "v_before",
                    "norm_out",
                    "norm_first",
                    "norm_last",
                ]
            }
            return a

    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(10) as ex:
        values = list(ex.map(read, range(128)))
    return {k: np.stack([a[k] for a in values]) for k in values[0]}


def sq(a):
    return (a * a).sum(-1)


def diff(a):
    return np.linalg.norm(a.mean(0))


def ci(x):
    x = x.reshape(-1, 4).mean(1)
    return np.percentile(
        np.random.default_rng(190025).choice(x, (2000, len(x))).mean(1), [2.5, 97.5]
    )


def h(z, k):
    sel = {"init": [0], "four": [4], "all": range(6)}[k]
    return np.sign(z["v_raw"][..., 0][:, :, list(sel), :].mean((1, 2, 3)))


if __name__ == "__main__":
    a = {n: arrays(n) for n in names}
    blocks3 = ["out", "first", "last"]
    contrasts = []
    margins = []
    sel = {}
    tilt = []
    cost = []
    for n, z in a.items():
        cost.append(
            dict(
                arm=n,
                units=128,
                seconds=z["seconds"].sum(),
                median=np.median(z["seconds"]),
                peak_bytes=z["memory"].max(),
                scored=128 * 36,
                actor_rollout=128 * 160,
                teacher_rollout=128 * 20,
                transition_nfe=128 * 490,
                backwards=128,
            )
        )
        for k, x in dict(
            raw=z["v_raw"],
            reward=z["v_scores"][:, :, 0],
            adv=z["v_adv"],
            floor=z["v_scale"] <= 0.040001,
            clip=abs(z["v_before"][:, :, -1]) >= 1,
            saturation=(z["v_lp"] <= -5) | (z["v_lp"] >= 2),
            **{b: z["norm_" + b] for b in blocks3},
        ).items():
            for j, r in enumerate(np.array_split(x, 2)):
                margins.append(
                    dict(
                        arm=n,
                        half=j,
                        metric=k,
                        mean=r.mean(),
                        second=np.square(r.astype(float)).mean(),
                    )
                )
    for n in names[3:6]:
        assert np.all(h(a["A"], n) == -h(a[n], n))
        for i in range(6):
            factor = (
                -1
                if n == "all" or (n == "init" and i == 0) or (n == "four" and i == 4)
                else 1
            )
            assert np.array_equal(
                a[n]["v_raw"][:, :, i], factor * a["A"]["v_raw"][:, :, i]
            )
    for block in blocks3 + ["head", "joint"]:
        den = [np.sqrt(np.mean(sq(a["A"][k][:64] - a["C"][k][:64]))) for k in blocks3]
        p = {
            n: (
                np.concatenate([v[k] / d for k, d in zip(blocks3, den)], 1)
                if block == "joint"
                else v[block]
            )
            for n, v in a.items()
        }
        for n in names[3:]:
            np.savez(
                W / f"probe_{block}_{n}.npz",
                a=p["A"],
                twin=p[n],
                iid=p["C"],
                cluster=np.arange(128) // 4,
            )
            for fold, sl in [
                ("dev", slice(64)),
                ("check", slice(64, None)),
                ("all", slice(None)),
            ]:
                A, B, C, D, N = [p[y][sl] for y in ["A", n, "C", "D", "null"]]
                times = lambda y: a[y]["seconds"][sl]
                costratio = (times("A") + times(n)).mean() / (
                    times("A") + times("C")
                ).mean()
                r = probe.clustered(
                    probe.contributions(A, B, C), np.arange(len(A)) // 4, costratio
                )
                within = sq(A - C) / 2
                between = sq(A - D) / 2 - within
                pair = between + within - 0.25 * sq(A - B)
                more = 0.5 * (within + between)
                common = between + within * 0.5
                weight = (times("A") + times(n)).mean() / (
                    times("A") + times("D")
                ).mean()
                c = ci(pair * weight - more)
                # dot with independent training-log gradients, leave one block out on development
                center = p["C"][:64].reshape(16, 4, -1).mean(1)
                test = np.stack(
                    [
                        np.delete(center, j // 4, 0).mean(0)
                        if fold == "dev"
                        else center.mean(0)
                        for j in range(len(A))
                    ]
                )
                val = lambda x: (x * test).sum(1)
                stab = np.mean((val(A - B)) ** 2) / np.mean(val(A - C) ** 2)
                if block == "joint" and fold == "dev" and n != "null":
                    sel[n] = float(2 - stab)
                row = dict(
                    block=block,
                    transform=n,
                    fold=fold,
                    units=len(A),
                    ratio=costratio,
                    between=between.mean(),
                    pair_var=pair.mean(),
                    more_var=more.mean(),
                    same_var=common.mean(),
                    pair_over_more_cost=weight * pair.mean() / more.mean(),
                    gap_lo=c[0],
                    gap_hi=c[1],
                    mean_shift=diff(B - A),
                    null_shift=diff(N - A),
                    align_ratio=2 - stab,
                    **r,
                )
                contrasts.append(row)
                if fold == "check" and block in ["joint", "head"]:
                    print(n, block, round(row["pair_over_more_cost"], 3), c, flush=True)
                if n != "null" and fold != "all":
                    sign = h(a["A"], n)[sl]
                    for k, s in [
                        ("progress", sign),
                        ("reverse", -sign),
                        (
                            "random",
                            sign
                            * np.random.default_rng(111).choice([-1, 1], len(sign)),
                        ),
                    ]:
                        for alpha in [0, 0.25, 0.5]:
                            assert (
                                np.isfinite(val(A)).all()
                                and np.isfinite(val(B)).all()
                                and s.shape == val(A).shape == (len(A),)
                            ), (
                                block,
                                n,
                                fold,
                                s.shape,
                                val(A).shape,
                                np.where(~np.isfinite(val(A))),
                                np.where(~np.isfinite(val(B))),
                            )
                            gain = probe.paired_tilt(
                                val(A), val(B), s[:, None], alpha
                            ).ravel()
                            tilt.append(
                                dict(
                                    fold=fold,
                                    block=block,
                                    transform=n,
                                    axis=k,
                                    alpha=alpha,
                                    mean=gain.mean(),
                                    interval=ci(gain),
                                )
                            )
    chosen = min(sel, key=sel.get)
    put(W / "lock.json", dict(selected=chosen, criterion=sel))
    np.savez(
        W / "heads.npz", **{n: v["head"] for n, v in a.items()}, sign=h(a["A"], chosen)
    )
    for f, rows in [
        ("coupling", contrasts),
        ("marginals", margins),
        ("costs", cost),
        ("tilt", tilt),
    ]:
        csvwrite(out / (f + ".csv"), rows)
    print(sel)
