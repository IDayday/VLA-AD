from data19 import *

out3 = root / "P3/P3.1"


def split():
    rr = rows()
    _, g = logs(rr)
    hold = np.where(g % 4 == 0)[0]
    rest = np.random.default_rng(619).permutation(np.where(g % 4 != 0)[0])
    pool = rest[:1536]
    cal = np.isin(g[pool], np.unique(g[pool])[::5])
    tr, va = pool[~cal], pool[cal]
    assert (
        len(hold) == 485
        and len(rest) == 1563
        and not (set(g[tr]) & set(g[va]) or set(g[pool]) & set(g[hold]))
    )
    return dict(train=tr, cal=va, test=hold, legacy=pool, unused=rest[1536:])


def masks(v):
    rng = np.random.default_rng(51991)
    z = v.copy()
    for i in range(len(v)):
        for j in (0, 2):
            z[i, j : j + 2] = rng.permutation(v[i, j : j + 2])
    assert v.any(-1).all()
    assert np.array_equal(z.reshape(-1, 2).sum(1), v.reshape(-1, 2).sum(1))
    return dict(full=np.ones_like(v), valid=v, random=z)


def config(tag):
    smoke = tag in ("tiny", "mini")
    ch = ["explicit", "shared"] if smoke else ["init", "step4", "shared", "explicit"]
    labels = ["full", "valid"] if smoke else ["full", "valid", "random"]
    if tag == "legacy":
        labels = ["full"]
    return [
        (c, a, s)
        for c in ch
        for a in labels
        for s in ([191] if smoke else [191, 192, 193])
    ]


def response(p, t):
    # [frame, ..., slot, 8, 3]
    t = t.reshape(len(t), *(1,) * (p.ndim - 4), 4, 8, 3)
    gap = ade(t[..., ::2, :, :], t[..., 1::2, :, :])
    d = ade(p, t)
    swapped = ade(p[..., [1, 0, 3, 2], :, :], t) - d
    raw = (swapped[..., ::2] + swapped[..., 1::2]) / 2
    return raw / gap, raw


def build():
    v = cache()["valid"]
    s = split()
    g = logs(rows())[1]
    a = masks(v)
    details = {}
    for name, idx in s.items():
        details[name] = dict(
            n=len(idx),
            logs=len(set(g[idx])),
            nav=v[idx, :2].sum(),
            sta=v[idx, 2:].sum(),
            both=(v[idx].reshape(-1, 2, 2).all(-1)).sum(0),
            empty=(~v[idx].any(1)).sum(),
        )
    put(out3 / "sample.json", details)
    put(out3 / "indices.json", s)
    print(details)


if __name__ == "__main__":
    build()
