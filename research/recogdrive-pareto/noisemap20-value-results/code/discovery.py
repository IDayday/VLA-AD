"""No training. Acquisition uses only explicitly charged draws. Q is strictly post hoc."""
from stats20 import *
import sys

C = np.arange(8)


def three(pi, n):
    ids = np.argsort(-pi, kind="stable", axis=1)[:, :3]
    p = np.take_along_axis(pi, ids, 1).astype(float)
    ideal = n * p / p.sum(1, keepdims=True)
    quota = np.floor(ideal).astype(int)
    order = np.argsort(-(ideal - quota), axis=1, kind="stable")
    quota += np.argsort(order, axis=1) < (n - quota.sum(1))[:, None]
    return np.repeat(ids.ravel(), quota.ravel()).reshape(len(pi), n)


def lookup(t, k, z):
    return t[np.arange(len(z))[:, None], k, z]


def acquire(y, pi, r, budget, kind, rng):
    # Only the 32 discovery keys enter this function.
    N = len(r)
    assert y.shape == (N, 32, 8, 9)
    i = np.arange(N)
    hist = []

    def read(keys, z):
        keys = np.broadcast_to(keys, z.shape)
        u = lookup(y, keys, z)
        hist.append((keys, z, u))
        return u[..., 0] * u[..., 7]

    def screen(a, d):
        counts = (a[..., None] == C).sum(1)
        value = ((a[..., None] == C) * d[..., None]).sum(1) / np.maximum(counts, 1)
        return value, counts > 0

    iid = (rng.random((N, 32, 1)) > pi.cumsum(1)[:, None]).sum(2).clip(max=7)
    shuffle = rng.random((N, 8)).argsort(1)
    allc = np.tile(C, (N, 1))
    pair = None
    if kind in ("repeat", "iid", "top3", "equal", "shuffle"):
        z = {
            "repeat": np.repeat(r[:, None], budget, 1),
            "iid": iid[:, :budget],
            "top3": three(pi, budget),
            "equal": np.repeat(allc, budget // 8, 1),
            "shuffle": np.take_along_axis(shuffle, three(pi, budget), axis=1),
        }[kind]
        v, seen = screen(z, read(np.arange(budget), z))
        b = np.where(seen, v, -1).argmax(1)
        b = np.where(seen[i, r] & (v[i, b] == v[i, r]), r, b)
    else:
        z = {
            "iid_confirm": iid[:, :8],
            "top3_confirm": three(pi, 8),
            "perm_confirm": shuffle,
        }.get(kind, allc)
        keys = (
            np.arange(8)
            if kind == "independent"
            else np.stack([(z[:, :j] == z[:, j, None]).sum(1) for j in range(8)], 1)
        )
        s, visited = screen(z, read(keys, z))
        prior = (
            np.take_along_axis(pi, shuffle, axis=1) if kind == "perm_confirm" else pi
        )
        value = s if kind == "pure" else 0.5 * (prior + s)
        legal = visited & (C != r[:, None])
        c = np.where(legal, value, -np.inf).argmax(1)
        c = np.where(legal.any(1), c, r)
        if budget == 8:
            b = r
        elif kind == "equal_again":
            j = budget // 8 - 1
            new = read(np.repeat(8 + np.arange(j), 8), np.tile(allc, (1, j))).reshape(
                N, j, 8
            )
            diff = new[i, :, c] - new[i, :, r]
            b = np.where(diff.mean(1) > 0, c, r)
        else:
            m = (budget - 8) // 2
            labels = np.tile(np.column_stack((r, c)), (1, m))
            k = np.broadcast_to(8 + np.repeat(np.arange(m), 2), labels.shape).copy()
            if kind == "independent":
                k[:] = 8 + np.arange(2 * m)
            # No challenger: keep r and spend distinct draws for the full budget.
            k[c == r] = 8 + np.arange(2 * m)
            res = read(k, labels).reshape(N, m, 2)
            diff = res[:, :, 1] - res[:, :, 0]
            b = np.where(diff.mean(1) > 0, c, r)
        if budget > 8:
            pair = (c, diff)
    keys, z, u = [np.concatenate(p, 1) for p in zip(*hist)]
    assert (
        z.shape == (N, budget)
        and (np.diff(np.sort(8 * keys + z, axis=1), axis=1) > 0).all()
    )
    return z, u, b, pair


def analyze(y, pi, r, budget, kind, seed):
    rng = np.random.default_rng(seed)
    N = len(r)
    i = np.arange(N)
    order = rng.random((N, 32)).argsort(1)
    z, u, b, pair = acquire(y[i[:, None], order], pi, r, budget, kind, rng)
    R = u[:, :, 0] * u[:, :, 7]
    high = (R >= 0.90) & (u[:, :, 8] == z)
    seen = (z[..., None] == C).any(1)
    w90 = ((z[..., None] == C) & high[..., None]).any(1)
    out = dict(
        pool=R.max(1),
        pass_rate=u[:, :, 7].mean(1),
        first_rate=high.any(1),
        high_classes=w90.sum(1),
        visited=seen.sum(1),
        first_cdf=np.maximum.accumulate(high, axis=1),
    )
    vals = select(y[:, 32:], b)
    base = select(y[:, 32:], r)
    q = y[:, 32:]
    Rq = q[..., 0] * q[..., 7]
    slices = [Rq[:, :8].mean(1), Rq[:, 8:].mean(1)]
    best = []
    opt = []
    for train, test in (slices, slices[::-1]):
        k = np.where(seen, train, -np.inf).argmax(1)
        best.append(test[i, k] - test[i, r])
        opt.append(train[i, r] >= train.max(1))
    out.update(discovery=np.mean(best, 0), ref_optimal=np.mean(opt, 0))
    if budget > 8:
        for k in ["R", "S", "F", "W", "WS", "W90"]:
            out[k] = vals[k].mean(1)
            out["gain_" + k] = out[k] - base[k].mean(1)
        out.update(
            regret=out["discovery"] - out["gain_R"],
            switch=b != r,
            wrong=(b != r) & (out["gain_R"] < 0),
            harm=np.maximum(0, -out["gain_R"]),
        )
        if pair is not None:
            c, diff = pair
            new = Rq[i, :, c] - Rq[i, :, r]
            avail = c != r
            out.update(
                available=avail,
                flip=avail & ((new.mean(1) > 0) != (diff.mean(1) > 0)),
                confirm_pairs=avail * diff.shape[1],
                estimated=avail * diff.mean(1),
                actual=avail * new.mean(1),
            )
    return {k: np.asarray(v, float) for k, v in out.items()}


def summary(a, g):
    plain = {k: v for k, v in a.items() if v.ndim == 1}
    pct = ci(plain, g)
    for k in ["high_classes", "visited", "confirm_pairs"]:
        if k in pct:
            pct[k] = [x / 100 for x in pct[k]]
    pct["first_cdf"] = groups(dict(enumerate(a["first_cdf"].T)), g).mean(0) * 100
    return pct


def run(tag):
    a = dict(np.load(ROOT / "pool" / tag / "scored.npz"))
    d = dict(np.load(ROOT / "pool/D0/scored.npz"))
    assert np.array_equal(a["row"], d["row"]) and np.array_equal(
        a["keys"], np.arange(715200, 715248)
    )
    ids = d["row"][128:]
    pi = d["pi"][128:].astype(float)
    pi /= pi.sum(1, keepdims=True)
    y = a["y"][128:]
    logs = GROUP[ids]
    route = np.load(ROOT / "routes.npz")
    idx = route["row"].argsort()[np.searchsorted(np.sort(route["row"]), ids)]
    np.testing.assert_array_equal(route["row"][idx], ids)
    np.testing.assert_array_equal(route["D0"][idx], pi.argmax(1))
    Q = y[:, 32:, :, 0] * y[:, 32:, :, 7]
    cov = (
        np.einsum(
            "nka,nkb->nab", Q - Q.mean(1, keepdims=True), Q - Q.mean(1, keepdims=True)
        )
        / 15
    )
    mat = np.mean([cov[logs == g].mean(0) for g in np.unique(logs)], 0)
    var = mat.diagonal()
    res = dict(
        model=tag,
        sha=str(a["sha"]),
        generated=int(np.prod(a["y"].shape[:-1])) + 384,
        scored=int(np.prod(a["y"].shape[:-1])),
        frames=len(ids),
        logs=len(np.unique(logs)),
        covariance=mat,
        paired_variance4=(var[:, None] + var - 2 * mat) / 4,
        independent_variance4=(var[:, None] + var) / 4,
        panels={},
    )
    for base in ("D0", "H2"):
        r = route[base][idx]
        res["panels"][base] = panel = {}
        panel["reference"] = ci(select(y[:, 32:], r), logs)
        for budget in [16, 8, 32]:
            rec = panel[str(budget)] = {}
            data = {}
            for kind in [
                "repeat",
                "iid",
                "top3",
                "equal",
                "shuffle",
                "guided",
                "pure",
                "independent",
                "iid_confirm",
                "top3_confirm",
                "equal_again",
                "perm_confirm",
            ]:
                runs = [
                    analyze(y, pi, r, budget, kind, 1119 + seed) for seed in range(4)
                ]
                v = {k: np.mean([u[k] for u in runs], axis=0) for k in runs[0]}
                rec[kind] = summary(v, logs)
                data[kind] = v
            rec["deltas"] = {}
            for method in data:
                if method == "guided":
                    continue
                diff = change(data["guided"], data[method])
                rec["deltas"][method] = summary(diff, logs)
            if budget == 16:
                print(tag, base, [(k, round(rec[k]["gain_R"][0], 2)) for k in data])
    dump(ROOT / (tag + "-discovery.json"), res)


if __name__ == "__main__":
    run(sys.argv[1])
