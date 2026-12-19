from design import *

channels = [
    "base",
    "init",
    "step1",
    "step2",
    "step3",
    "step4",
    "step5",
    "shared",
    "explicit",
]


def analyze(tag):
    extra = tag == "extra"
    path = root / "P2/P2.3/learn" / tag
    r = rows(extra)
    ix = (
        np.arange(len(r))
        if extra
        else (split()["cal"][:32] if tag == "smoke" else split()[tag])
    )
    rr = [r[i] for i in ix]
    a = {k: v[ix] for k, v in cache(extra).items()}
    f = join([dict(np.load(p)) for p in sorted(path.glob("*.npz"))], rr)
    g = logs(rr)[1]
    ci = bootstrap(rr)
    n = len(rr)
    v = a["valid"]
    known = a["known"]
    distinct = known.reshape(n, 2, 2).all(-1) & (a["m"][:, ::2] != a["m"][:, 1::2])
    out = dict(
        n=n,
        logs=len(set(g)),
        valid=v.sum(),
        known=known.sum(),
        distinct=distinct.sum(0),
        negative_drop=(~f["different"]).sum(),
        results={},
        effects={},
    )
    gains = [1.0, 0.5, 0.25, 0.125] if tag == "cal" else [1.0]
    end = 4 * (len(gains) + 1)
    cases = [
        (
            str(b),
            list(range(j, end, len(gains) + 1))
            + list(range(end, f["energy"].shape[1])),
        )
        for j, b in enumerate(gains)
    ]
    cases.extend(
        [
            ("paired4", cases[0][1][:4]),
            ("shuffle", list(range(len(gains), end, len(gains) + 1))),
        ]
    )
    for case, seq in cases:
        idx = distinct & (
            f["different"][:, None] if case in ("shuffle", "paired4") else True
        )
        tab = {}
        start = 0
        for c in channels:
            sl = slice(start, start + (1 if c == "base" else 3))
            start = sl.stop

            def shaped(key):
                x = f[key]
                return x.reshape(n, -1, 25, 4, *x.shape[2:])[:, seq, sl]

            y, p, xy, l = [shaped(k) for k in ("score", "p", "xy", "lane")]
            ok5 = ok(y)
            labels = mode(xy, a["v"][:, None, None, None], l)
            hit = (labels == a["m"][:, None, None]) & ok5 & (labels >= 0)
            h = (ade(p, a["t"][:, None, None]) <= 0.5) & ok5
            double = hit.reshape(n, len(seq), -1, 2, 2).all(-1)
            ratio = double.mean(1)
            rate = ratio.mean(1)
            metric = lambda x: float(x.mean((1, 2))[v].mean())
            r, sw = response(p, a["t"])
            per_seed = ratio.transpose(0, 2, 1)[idx].mean(0)
            item = dict(
                n=idx.sum(),
                reps=len(seq),
                hits=double.transpose(0, 3, 1, 2)[idx].sum(),
                total=idx.sum() * double.shape[1] * double.shape[2],
                dual=rate[idx].mean(),
                per_seed=per_seed,
                stable_by_seed=(ratio.transpose(0, 2, 1)[idx] >= 0.75).sum(0)
                if len(seq) == 16
                else None,
                R=r.mean((1, 2))[idx].mean(),
                swap_m=sw.mean((1, 2))[idx].mean(),
                S=hit.mean((1, 2))[known].mean(),
                H=metric(h),
                F=metric(ok5),
                EP=metric(y[..., 3]),
                PDMS=metric(y[..., 0]) * 100,
                components=[metric(y[..., i] < 0.999999) for i in (1, 2, 4, 5, 6)],
                energy=f["energy"]
                .reshape(n, -1, 25, 4, 6)[:, seq, sl]
                .mean((0, 1, 2, 3)),
            )
            out["results"][case + "/" + c] = item
            tab[c] = rate
        out["effects"][case] = ci(100 * (tab["step4"] - tab["init"]), idx)
    put(path / "result.json", out)
    print(
        tag,
        out["effects"]["1.0"],
        [
            (k, round(x["dual"], 4), round(x["F"], 4))
            for k, x in out["results"].items()
            if k.startswith("1.0/")
        ],
    )


if __name__ == "__main__":
    import sys

    analyze(sys.argv[1])
