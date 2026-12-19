"""Extract only source-log totals for rechecking the main paired comparisons."""

from design import *
from readfactor import pull, fields


def digest(a):
    return np.sum(a, axis=tuple(range(1, a.ndim))) if a.ndim > 1 else a


def write_by_log(path, rr, vals):
    keys, g = logs(rr)
    z = {k: np.bincount(g, digest(x)) for k, x in vals.items()}
    csvout(
        path,
        [dict(group=j, **{k: y[j] for k, y in z.items()}) for j in range(len(keys))],
    )


def factor():
    p = root / "P2/P2.1/full"
    rr = rows()
    a = cache()
    mask = a["saved"]
    known = mask & a["known"]
    data = join([dict(np.load(f)) for f in sorted(p.glob("*.npz"))], rr)
    vals = dict(n=mask, known=known)
    for label, j, b in [
        ("D0", 0, 0),
        ("DS", 0, 1),
        ("N0", 0, 2),
        ("NS", 0, 3),
        ("fixed", 1, 3),
        ("matched", 2, 3),
        ("redraw", 3, 3),
    ]:
        x = fields(a, *[pull(data[k], j, b) for k in ("p", "score", "xy", "lane")])
        vals.update(
            {
                label + "_" + k: x[k].mean(-1) * (known if k == "S" else mask)
                for k in ("H", "S", "F", "ADE")
            }
        )
    write_by_log(p / "by_log.csv", rr, vals)


def controls():
    ix = split()["test"]
    r = rows()
    rr = [r[i] for i in ix]
    a = {k: v[ix] for k, v in cache().items()}
    path = out3 / "study/test"
    grid = get(path / "settings.json")
    keys = get(out3 / "frozen_plus.json")["comparisons"]["shared_R"]
    read = [(side, 1 + 3 * (grid.index(keys[side]) - 1)) for side in ["a", "b"]]
    cols = ("idx", "token", "feat", "p", "score")

    def load(f):
        with np.load(f) as d:
            return {k: d[k] for k in cols}

    data = join([load(f) for f in sorted(path.glob("*.npz"))], rr)
    code = data["feat"][:, :, 20:]
    pairs = a["valid"].reshape(-1, 2, 2).all(-1) & (
        np.linalg.norm(code[:, ::2] - code[:, 1::2], axis=-1) > 0
    )
    vals = {"n": pairs}
    for key, j in read:
        view = lambda x: x.reshape(len(rr), 4, -1, 4, *x.shape[2:])[:, :, j : j + 3]
        p = view(data["p"])
        s = view(data["score"])
        for name, x in [
            ("R", response(p, a["t"])[0]),
            ("F", ok(s)),
            ("PDMS", s[..., 0] * 100),
        ]:
            vals[key + "_" + name] = (
                x.reshape(len(rr), 4, 3, 2, -1).mean((1, 2, 4)) * pairs
            )
    write_by_log(path / "by_log.csv", rr, vals)


if __name__ == "__main__":
    factor()
    controls()
