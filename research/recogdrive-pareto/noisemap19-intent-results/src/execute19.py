"""Task feedback only chooses a scalar. Final execution always uses a fresh C2 draw."""

from roadset import *
from retime import retime
import adapter as ad
from adapter import names, methods, predict, budgets


def score(buf, plans):
    p = plans.reshape(-1, 8, 3)
    out = []
    for i in range(0, len(p), 256):
        z, c = physical(buf, p[i : i + 256])
        speed = z["speed"]
        accel = np.diff(speed, axis=1) * 10
        soft = np.exp(-np.sqrt((accel**2).mean(1)) / 2)
        out.append(
            np.column_stack(
                [z["score"], z["path"], z["y"], soft, z["track"], z["lateral"]]
            )
        )
    return np.concatenate(out).reshape(*plans.shape[:-2], 12)


def metric(s, target, w):
    valid = ok(s[..., :7]) & (s[..., 7] > 0)
    return valid * ((1 - w) * np.exp(-np.abs(s[..., 8] - target) / 3) + w * s[..., 9])


def move(p, d):
    return np.stack([retime(q, [di])[0] for q, di in zip(p, d)])


def process(i):
    r = rows[i]
    assert info["idx"][i] == r["idx"] == base["idx"][i]
    buf = raw(r)
    rng = np.random.default_rng(600000 + r["idx"])
    p = base["p"][i]
    req = p[204:].reshape(4, 3, 9, 8, 3)
    p = p[:204].reshape(3, 68, 8, 3)
    x, limits, truth, ordinary = (info[k][i] for k in ("x", "bounds", "truth", "p"))
    u = np.arange(9) / 8
    y = np.linspace(*truth, 9)
    trials = []
    for s in range(3):
        pp = np.repeat(ordinary[:4], 9, 0)
        a = np.tile(u, 4)
        eps = np.repeat(rng.normal(size=4), 9)
        generated = []
        for k in names:
            if k == "shift":
                new = req[:, s]
            else:
                delta = predict(
                    k,
                    s,
                    x,
                    limits,
                    pp,
                    a,
                    eps,
                    np.tile(y, 4) if k == "meters_given" else None,
                )
                new = move(pp, delta).reshape(4, 9, 8, 3)
            generated.append(new)
        trials.append(generated)
    stat = score(buf, np.asarray(trials))
    assert (
        np.max(
            np.abs(
                stat[:, names.index("raw"), :, 4, :7]
                - stat[:, names.index("shift"), :, 4, :7]
            )
        )
        < 1e-5
    )
    # New preferences: lower progress weighted by smoothness and brisk progress.
    goals = [(max(0.0, 4 * x[0] - 3), 0.35), (4 * x[0] + 2, 0.1)]
    search = []
    dep = []
    best = []
    us = []
    for s in range(3):
        rnd = rng.random(64)
        eps = rng.normal(size=64)
        last = rng.normal(size=4)
        points = np.stack(
            [
                np.arange(64)[rng.permutation(64)] / 63 if k == "dense" else rnd
                for k in methods
            ]
        )
        bank = np.stack(
            [
                move(p[s, :64], predict(k, s, x, limits, p[s, :64], a, eps))
                for k, a in zip(methods, points)
            ]
        )
        cost = score(buf, bank)
        search.append(cost)
        final = []
        high = []
        choices = []
        for t, w in goals:
            val = metric(cost, t, w)
            ix = np.stack([val[:, :n].argmax(1) for n in budgets], 1)
            winner = np.take_along_axis(points, ix, 1)
            high.append(np.take_along_axis(val, ix, 1))
            choices.append(winner)
            final.append(
                np.stack(
                    [
                        move(p[s, 64:], predict(k, s, x, limits, p[s, 64:], a, last))
                        for k, a in zip(methods, winner)
                    ]
                )
            )
        dep.append(final)
        best.append(high)
        us.append(choices)
    final = score(buf, np.array(dep))
    np.savez(
        W / "execute" / f"{i:03}.npz",
        stat=stat,
        deploy=final,
        best=best,
        search=search,
        chosen=us,
        goals=goals,
        truth=truth,
        limits=limits,
        idx=r["idx"],
    )
    return stat.shape


if __name__ == "__main__":
    st = time.monotonic()
    init()
    co = get(W / "acohort.json")
    rows = co["pilot"] + co["cal"] + co["eval"]
    if sys.argv[1] == "dev" and (W / "fresh" / "confirm00.json").exists():
        with np.load(W / "fresh" / "00.npz") as z:
            base = join([{k: z[k] for k in ("p", "idx", "token")}], rows)
    else:
        base = load(W / "fresh16", rows, "p")
    info = dict(np.load(W / "context.npz"))
    ad.heads = dict(np.load(W / "adapters.npz"))
    (W / "execute").mkdir(exist_ok=True)
    which = sys.argv[1]
    seq = range(64) if which == "dev" else range(64, len(rows))
    with mp.get_context("fork").Pool(48, initializer=replay.init) as ex:
        for i in range(0, len(seq), 32):
            batch = seq[i : i + 32]
            new = [j for j in batch if not (W / "execute" / f"{j:03}.npz").exists()]
            res = ex.map(process, new)
            print(which, i, len(new), time.monotonic() - st, flush=True)
