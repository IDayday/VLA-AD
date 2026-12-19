from execute19 import score, move, metric
from adapter import fit, apply, dist
from roadset import *
from blocks19 import co, last

dst = W / "ranges"
dst.mkdir(exist_ok=True)


def phi(x, b, u, p, k):
    y = b[:, 0] + u * (b[:, 1] - b[:, 0])
    c = y if k == "m" else u
    t = dist(p)
    return np.column_stack([x, b, t, c, c * x[:, 0], c * t])


def train():
    a = load(last / "a_base", co["all"], "p", "obs", "v", "vis")
    x = np.column_stack([a["v"], a["obs"], a["vis"]])[32:144]
    meta = get(last / "roadmeta.json")
    end = []
    for r in co["fit"]:
        with np.load(last / "roads" / f"{r['idx']}.npz") as t:
            e = meta[str(r["idx"])]["ends"]
            end.append([t["y"][e], t["plan"][e]])
    y, g = np.stack(end).transpose(1, 0, 2)
    logs = np.unique(list(map(group, co["fit"])), return_inverse=True)[1].ravel()
    o = np.zeros_like(y)
    for j in range(5):
        h = logs % 5 == j
        o[h] = apply(x[h], fit(x[~h], y[~h], 0.25))
    o = np.sort(o.clip(0), 1)
    ans = {}
    for s in range(3):
        gen = np.random.default_rng(88150 + s)
        i = np.repeat(np.arange(112), 16)
        u = np.concatenate([gen.permutation([0, 1] * 8) for _ in range(112)])
        p = a["p"][i + 32, gen.integers(16, size=len(i))]
        for k in ["m", "u"]:
            for tr, b in [("true", y), ("oof", o)]:
                ans[k, tr, s] = fit(phi(x[i], b[i], u, p, k), g[i, u] - dist(p))
    return ans


def work(i):
    dest = dst / f"{i}.npz"
    if dest.exists():
        return
    r = rows[i]
    buf = raw(r)
    assert r["idx"] == info["idx"][i] == base["idx"][i]
    x, truth, pred = [info[k][i] for k in ["x", "truth", "bounds"]]
    tests = {"true": truth, "pred": pred}
    plans = base["p"][i, :204].reshape(3, 68, 8, 3)
    grid = []
    op = []
    for s in range(3):

        def run(p, u, kind):
            if kind == "raw":
                return p
            if kind == "direct":
                d = truth[0] + u * np.diff(truth) - dist(p)
            else:
                k, tr, te = kind.split("-")
                d = apply(
                    phi(
                        np.tile(x, (len(p), 1)),
                        np.tile(tests[te], (len(p), 1)),
                        u,
                        p,
                        k,
                    ),
                    heads[k, tr, s],
                )
            return move(p, d)

        a = plans[s]
        rng = np.random.default_rng(19538 + i * 3 + s)
        u = np.arange(9) / 8
        q = np.repeat(a[20:24], 9, 0)
        names = [
            f"{k}-{tr}-{te}"
            for k in ["m", "u"]
            for tr in ["true", "oof"]
            for te in tests
        ] + ["direct", "raw"]
        m = score(
            buf,
            np.stack([run(q, np.tile(u, 4), k) for k in names]).reshape(
                len(names), 4, 9, 8, 3
            ),
        )
        grid.append(m)
        runs = []
        for kind in ["m-oof-pred", "u-oof-pred"]:
            if kind.startswith("m"):
                pts = rng.random(16)
            coords = [
                pts,
                np.tile(pts[:8], 2),
                np.tile([0.0, 1.0], 8),
                np.linspace(0, 1, 16),
            ]
            search = score(buf, np.stack([run(a[:16], c, kind) for c in coords]))
            goals = [(max(0.0, 4 * x[0] - 3), 0.35), (4 * x[0] + 2, 0.1)]
            results = []
            for target, w in goals:
                vals = metric(search, target, w)
                ranked = vals[0, :8].argsort()[::-1][:4]
                extra = score(buf, run(a[8:16], np.tile(pts[ranked], 2), kind))
                top = (
                    vals[0, ranked] + metric(extra, target, w).reshape(2, 4).sum(0)
                ) / 3
                options = [
                    (pts, vals[0]),
                    (pts[:8], vals[1].reshape(2, 8).mean(0)),
                    (pts[ranked], top),
                    (coords[2][:2], vals[2].reshape(8, 2).mean(0)),
                    (coords[3], vals[3]),
                ]
                winners = np.array([c[v.argmax()] for c, v in options])
                best = np.array([v.max() for c, v in options])
                fresh = score(
                    buf,
                    np.stack([run(a[56:64], np.full(8, u0), kind) for u0 in winners]),
                )
                direct = score(buf, move(a[56:64], target - dist(a[56:64])))
                native = score(buf, a[56:64])
                fresh = np.concatenate([fresh, direct[None], native[None]])
                good = ok(fresh[..., :7]) & (fresh[..., 7] > 0)
                results.append(
                    np.column_stack(
                        [
                            np.r_[best, 0, 0],
                            metric(fresh, target, w),
                            good,
                            (good & (abs(fresh[..., 8] - target) <= 0.4)),
                        ]
                    )
                )
            runs.append(results)
        op.append(runs)
    np.savez(dest, grid=grid, op=op, truth=truth, pred=pred, names=names)


if __name__ == "__main__":
    init()
    heads = train()
    rows = co["pilot"] + co["cal"] + co["eval"]
    base = load(last / "fresh16", rows, "p")
    info = dict(np.load(last / "context.npz"))
    with mp.get_context("fork").Pool(48, initializer=replay.init) as ex:
        ex.map(work, range(64, 144))
