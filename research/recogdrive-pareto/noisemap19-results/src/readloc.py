"""Separate location sensitivity, command execution and same-noise switching."""

from readfactor import *


def report(tag):
    path = root / "P2/P2.3" / tag
    extra = tag == "extra"
    rr = rows(extra)[: None if extra else 32]
    a = {k: v[: len(rr)] for k, v in cache(extra).items()}
    ci = bootstrap(rr)
    d = join([dict(np.load(p)) for p in sorted(path.glob("*.npz"))], rr)
    n = len(rr)
    data = [d[k] for k in ("p", "score", "xy", "lane")]
    out = dict(
        n=n,
        logs=len(logs(rr)[0]),
        native={},
        swap={},
        local={},
        sigma_clip=d["sat"].mean(0),
    )
    assert d["p"].shape[1] == 1980
    for i, name in enumerate(["fixed", "inverse", "resampled"]):
        saved = a["saved"]
        known = saved & a["known"]

        def pull(x, j):
            idx = j * 192 + i * 64
            return x[:, idx : idx + 64].reshape(n, 4, 16, *x.shape[2:])

        original = [pull(x, 0) for x in data]
        p0, _, xy0, _ = original
        f0 = fields(a, *original)
        out["native"][name] = {"base": measure(f0, saved, a["known"])}
        for j, key in enumerate(
            ["initial", "norm_matched", "1", "2", "3", "4", "5"], 1
        ):
            plans = [pull(x, j) for x in data]
            f = fields(a, *plans)
            stat = {}
            for t in ("H", "F", "S"):
                v = known if t == "S" else saved
                stat[t + "_flip"] = float((f[t] != f0[t])[v].mean())
                stat[t + "_delta_pp"] = ci((f[t].mean(-1) - f0[t].mean(-1)) * 100, v)
            size = d["native_size"][:, j - 1].reshape(n, 3, 4, 16)[:, i]
            stat.update(
                size=size[saved].mean(),
                ADE=ade(plans[0], p0)[saved].mean(),
                tracked=ade(plans[2], xy0)[saved].mean(),
            )
            out["native"][name][key] = stat
        for j, bank in enumerate(["nav", "sta"]):
            sl = slice(j * 2, j * 2 + 2)
            pass2 = a["known"][:, sl].all(1)
            diff = a["m"][:, j * 2] != a["m"][:, j * 2 + 1]
            for label, sel in [("different", diff & pass2), ("same", ~diff & pass2)]:
                hit = f0["S"][:, sl][sel]
                joint = hit.all(1)
                sw = ade(p0[:, sl][:, ::-1], a["t"][:, sl, None]) - f0["ADE"][:, sl]
                wrong = (
                    mode(xy0[:, sl], a["v"][:, None, None], original[-1][:, sl])
                    == a["m"][:, sl][:, ::-1, None]
                ) & f0["F"][:, sl]
                out["swap"]["/".join([name, bank, label])] = dict(
                    n=sel.sum(),
                    hits=hit.sum((0, 2)),
                    joint=joint.sum(),
                    total=joint.size,
                    stable=(joint.sum(1) >= 12).sum(),
                    margin=sw[sel].mean() if sel.any() else None,
                    wrong=wrong[sel].sum(),
                    unknown=f0["unknown"][:, sl][sel].sum(),
                )

        def loc(x, j):
            return x[:, 1536 + 12 * j + 4 * i : 1536 + 12 * j + 4 * i + 4, None]

        base = [loc(x, 0) for x in data]
        fb = fields(a, *base)
        for method, mname in enumerate(("state", "heading_gradient", "raw")):
            for pos in range(6):
                start = method * 12 + pos * 2
                plans = [
                    np.concatenate([loc(x, start + j + 1) for j in range(2)], axis=2)
                    for x in data
                ]
                f = fields(a, *plans)
                sizes = (
                    d["local_size"][:, start : start + 2]
                    .reshape(n, 2, 3, 4)[:, :, i]
                    .transpose(0, 2, 1)
                )
                val = sizes[saved]
                v = dict(
                    size=val.mean(),
                    min=val.min(),
                    max=val.max(),
                    zero=int((val < 1e-8).sum()),
                    ADE=ade(plans[0], base[0])[saved].mean(),
                    tracked=ade(plans[2], base[2])[saved].mean(),
                    bins=[],
                )
                for k in ("H", "S", "F"):
                    mask = known if k == "S" else saved
                    v[k + "_flip"] = (f[k] != fb[k])[mask].mean()
                for lo, hi in zip(
                    [0, 1.0e-4, 0.01, 0.05, 0.1, 0.2],
                    [1.0e-4, 0.01, 0.05, 0.1, 0.2, 0.251],
                ):
                    sel = (sizes >= lo) & (sizes < hi) & saved[:, :, None]
                    v["bins"].append(
                        [
                            lo,
                            hi,
                            int(sel.sum()),
                            ade(plans[0], base[0])[sel].mean() if sel.any() else None,
                        ]
                    )
                out["local"][f"{name}/{mname}/{pos}"] = v
    put(path / "result.json", out)
    for key in ("initial", "4", "5"):
        print(key, out["native"]["inverse"][key])
    print(out["swap"]["inverse/sta/different"])


if __name__ == "__main__":
    import sys

    report(sys.argv[1])
