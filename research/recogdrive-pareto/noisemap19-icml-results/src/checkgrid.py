from split_ic import *
import data19 as d

d.root = old
from design import split


def subset(tag):
    part = "test" if tag in ("tiny", "check") else tag
    extra = part == "extra"
    rr = d.rows(extra)
    ids = (
        np.arange(len(rr))
        if extra
        else split()[part][: dict(tiny=2, check=32).get(tag)]
    )
    return part, [rr[j] for j in ids], {k: v[ids] for k, v in d.cache(extra).items()}


def load(directory, rr, keys):
    ids = {q["idx"] for q in rr}
    parts = []
    for f in sorted(directory.glob("*.npz")):
        with np.load(f) as a:
            used = np.isin(a["idx"], list(ids))
            if used.any():
                parts.append({k: a[k][used] for k in ["idx", "token", *keys]})
    return d.join(parts, rr)


def collect(tag):
    part, rr, a = subset(tag)
    base = old / "P3/P3.1/study" / part
    settings = get(base / "settings.json")
    keys = ("p", "score", "xy", "lane", "feat")
    y = load(X / "grid" / tag, rr, keys)
    b = load(base, rr, keys)
    assert np.array_equal(y["feat"], b["feat"])
    n = len(rr)
    z = {}
    errs = []
    for key in keys[:-1]:
        v = b[key]
        w = y[key]
        shape = v.shape[2:]
        u = v.reshape(n, 4, -1, 4, *shape)
        t = w.reshape(n, 4, -1, 16, 3, 4, *shape)
        common = t[:, :, 0].copy()
        for i, (label, g) in enumerate(settings):
            if label != "explicit_valid" or (g * 16) % 1:
                continue
            j = 1 + 3 * (i - 1)
            expected = u[:, :, j : j + 3]
            actual = common[:, :, int(g * 16) - 1]
            if key == "p":
                errs.append(float(abs(expected - actual).max()))
            if key == "score":
                assert np.array_equal(d.ok(expected), d.ok(actual))
            if key == "lane":
                assert np.array_equal(expected, actual)
            common[:, :, int(g * 16) - 1] = expected
        zero = u[:, :, :1].repeat(3, axis=2)
        z[key] = [np.concatenate((zero[:, :, None], common), 2)]
        if part != "cal":
            z[key] += [np.concatenate((zero[:, :, None], t[:, :, 1]), 2), t[:, :, 2]]
    assert max(errs) < 0.001, errs
    return rr, a, z, b["feat"], max(errs)


if __name__ == "__main__":
    import sys

    for tag in sys.argv[1:]:
        r, a, z, c, e = collect(tag)
        print(tag, len(r), e)
