from blocks19 import *

old = Path(os.environ["GRPO19_ROOT"])
rich = co["pilot"] + co["cal"] + co["eval"][:64]
out = W / "release"
out.mkdir(exist_ok=True)


def prepare():
    a = get(Path(os.environ["BANK_ROOT"]) / "meta/train103.json")
    groups = defaultdict(list)
    for i, r in enumerate(a):
        groups[group(r)].append(dict(r, idx=i))
    rng = np.random.default_rng(191951)
    names = rng.permutation(sorted(groups))
    assert len(names) == 162 and len(a) == 103288
    rows = []
    for g in names:
        z = groups[g]
        rows.extend(
            dict(z[j], weight=len(z))
            for j in rng.choice(len(z), min(4, len(z)), replace=False)
        )
    assert len(rows) == 648
    sets = dict(dev=rows[:96], hold=rows[96:352], train=rows[352:], rich=rich)
    put(W / "splits.json", sets)
    put(
        out / "splits.json",
        {
            n: dict(n=len(r), logs=len(set(map(group, r))), digest=digest(r))
            for n, r in sets.items()
        },
    )


def read(n):
    return get(W / "splits.json")[n]


def root(n):
    return W / "data" / n


def bundle(n, i):
    import io

    return dict(np.load(io.BytesIO((root(n) / f"{i:04}.npz").read_bytes())))


def classify(z):
    y = z["progress"]
    q = np.maximum(3, 3 * z["v"])
    hit = y >= q
    when = np.where(hit.any(-1), hit.argmax(-1), 41)
    lab = np.digitize(when, [29, 33])
    return lab, when


def stats(rr, x, weighted=False):
    x = np.asarray(x, dtype=float)
    assert x.ndim == 1 and len(x) == len(rr)
    _, g = np.unique(list(map(group, rr)), return_inverse=True)
    g = g.ravel()
    valid = np.isfinite(x)
    if not valid.any():
        return dict(n=0, logs=0, mean=None, lo=None, hi=None)
    num = np.bincount(g[valid], x[valid], minlength=g.max() + 1)
    den = np.bincount(g[valid], minlength=len(num))
    w = np.bincount(
        g, [r.get("weight", 1) if weighted else 1 for r in rr]
    ) / np.bincount(g)
    a = den > 0
    v = num[a] / den[a]
    w = w[a]
    m = len(v)
    draws = np.random.default_rng(191952).multinomial(m, np.ones(m) / m, 5000)
    return dict(
        n=int(valid.sum()),
        logs=m,
        mean=float(np.average(v, weights=w)),
        lohi=np.percentile((draws @ (v * w)) / (draws @ w), [2.5, 97.5]),
        sd=v.std(ddof=1) if m > 1 else None,
    )


if __name__ == "__main__":
    prepare()
