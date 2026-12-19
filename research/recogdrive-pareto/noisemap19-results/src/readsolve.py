from readfactor import *

solvers = ["D0", "N0", "fixed", "resampled", "multi"]


def report(tag):
    path = root / "P2/P2.2" / tag
    extra = tag == "extra"
    rr = rows(extra)[: None if extra else 32]
    a = {k: v[: len(rr)] for k, v in cache(extra).items()}
    ci = bootstrap(rr)
    z = join([dict(np.load(p)) for p in sorted(path.glob("*.npz"))], rr)
    assert np.array_equal(z["target"][:, :4], a["t"])
    n = len(rr)
    grad = [get(f) for f in path.glob("gradient*.json")]
    cost = [get(f) for f in path.glob("cost*.json")]
    positive = ade(
        z["p"][:, 200:300].reshape(n, 2, 5, 2, 5, 8, 3)[:, 0, 2, :, 4],
        z["target"][:, None, 4],
    )
    assert positive.max() < 0.5
    out = dict(
        frames=n,
        logs=len(logs(rr)[0]),
        saved=int(a["saved"].sum()),
        positive_mean=positive.mean(),
        positive_max=positive.max(),
        p95=grad[0]["p95"],
        gradient_max=np.max([d["finite_diff"] for d in grad], axis=0),
        peak_mib=max(t["mib"] for t in cost),
        seconds=max(t["seconds"] for t in cost),
        clipped=z["clip"].mean(),
        effects={},
        metrics={},
    )
    norm = np.linalg.norm(z["z"].reshape(n, 2, 5, 2, 5, -1), axis=-1)
    assert norm[:, 1].max() < out["p95"] + 0.0001
    for clip in (0, 1):
        for j, name in enumerate(solvers):
            choice = z["choose"][:, clip, j, :4].astype(int)
            i, t = np.indices(choice.shape)
            for deploy, offset, num in [
                ("D0", 0, 1),
                ("N0", 100, 1),
                ("same", 200, 1),
                ("NS", 300, 16),
            ]:

                def slice_data(k):
                    x = z[k]
                    q = x[:, offset : offset + 100 * num].reshape(
                        n, 2, 5, 2, 5, num, *x.shape[2:]
                    )[:, clip, j, :, :4]
                    return q.swapaxes(1, 2)

                parts = [slice_data(k) for k in ["p", "score", "xy", "lane"]]
                for selection in ("two", "chosen"):
                    use = lambda x: (
                        x[i, t, choice]
                        if selection == "chosen"
                        else x.reshape(n, 4, 2 * num, *x.shape[4:])
                    )
                    f = fields(a, *[use(x) for x in parts])
                    label = "/".join([["free", "p95"][clip], name, deploy, selection])
                    sel = a["saved"]
                    s = measure(f, sel, a["known"])
                    if selection == "two":
                        for key in list(s):
                            if key.endswith("_counts"):
                                s[key] = s[key][:2]
                    else:
                        assert f["H"].shape == (n, 4, num)
                    norms = norm[:, clip, j, :, :4].swapaxes(1, 2)
                    s["avg_norm"] = (
                        norms[i, t, choice] if selection == "chosen" else norms
                    )[sel].mean()
                    s["other_strata"] = {
                        g: {k: v[k] for k in ("H", "F", "S", "n", "known")}
                        for g, mask in splits(a).items()
                        if g != "saved"
                        for v in [measure(f, mask, a["known"])]
                    }
                    out["metrics"][label] = s
                    if clip == 0 and selection == "two" and deploy == "NS":
                        current = np.stack(
                            [f[k].mean(-1) for k in ["H", "S", "F", "ADE"]]
                        )
                        if j == 0:
                            base = current
                        out["effects"][name] = [
                            ci(
                                d * (100 if key != "ADE" else 1),
                                sel & (a["known"] if key == "S" else True),
                            )
                            for key, d in zip(["H", "S", "F", "ADE"], current - base)
                        ]
    put(path / "result.json", out)
    for name in solvers:
        print(
            tag,
            name,
            [
                [round(v[key], 5) for key in ("H", "S", "F", "ADE", "avg_norm")]
                for deploy in ("same", "NS")
                for v in [out["metrics"]["free/" + name + "/" + deploy + "/two"]]
            ],
        )


if __name__ == "__main__":
    import sys

    report(sys.argv[1])
