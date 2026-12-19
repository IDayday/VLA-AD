"""Materialize independent V1 execution and V2 map labels in one private catalog."""
from catalog import *
from numpy.lib.stride_tricks import sliding_window_view
import cache8, sys, time


def local_return(p):
    # A broad mask for an excursion in the initial ego frame, not evidence of passing a car.
    y = p[:, :, 1]
    end = np.abs(y[:, -2:]).max(1)
    peak = np.abs(y[:, :-2]).max(1)
    return (
        (end <= 0.6)
        & (peak >= 1.0)
        & (peak - end >= 0.8)
        & (np.abs(p[:, -1, 2]) <= np.deg2rad(12))
    )


def road_return(lanes, dist, proj, simple, freq):
    n = freq // 2 + 1
    start = lanes[:, 0]
    back = (start >= 0) & (lanes[:, -n:] == start[:, None]).all(1)
    w = sliding_window_view(lanes, n, axis=1)
    away = (
        (w[:, :, 0] >= 0) & (w[:, :, 0] != start[:, None]) & (w == w[:, :, :1]).all(2)
    )
    crossed = back & away.any(1)
    near = np.maximum(dist[:, 0], dist[:, -n:].max(1))
    peak = dist[:, 1:-n].max(1)
    offset = (
        simple
        & (near <= 0.5)
        & (peak >= 0.9)
        & (peak - near >= 0.7)
        & (np.diff(proj, axis=1).min(1) >= -0.1)
    )
    return crossed, offset


def references():
    t = tab("full")
    v = tab("v1")
    a = tab("expert")
    i = np.r_[t[:, 0], v[:, 0], a[:, 0]]
    src = np.r_[t[:, 4] * 2, np.choose(v[:, 2], [1, 3, 4]), np.full(len(a), 5)]
    num = np.r_[t[:, 1], v[:, 1], np.zeros(len(a), int)]
    slot = np.r_[t[:, 1], v[:, 7], np.zeros(len(a), int)]
    g = np.concatenate([ids(k) for k in ("full", "v1", "expert")])
    order = np.lexsort((num, src, i))
    return (
        np.r_[0, np.bincount(i, minlength=N).cumsum()],
        g[order],
        src[order],
        slot[order],
    )


def process(file, i, ref, data):
    stop = min(N, i + 128)
    offsets, g, src, slot = ref
    sl = slice(offsets[i], offsets[stop])
    key = g[sl]
    with np.load(file) as f:
        cnt = f["counts"]
        assert np.array_equal(cnt, np.diff(offsets[i : stop + 1]))
        assert np.array_equal(data["tokens"][i:stop], f["tokens"])
        assert np.array_equal(key.shape, f["slot"].shape) and np.array_equal(
            slot[sl], f["slot"]
        )
        assert np.array_equal(src[sl], f["source"]) and np.array_equal(
            data["plan"][key], f["plan"]
        )
        assert np.array_equal(data["row"][key], np.repeat(np.arange(i, stop), cnt))
        y = f["track"]
        score = f["score"]
        controlled = mf.classify(y)
        ok = cache8._passed(score)
        lane, dist, proj, simple = [f[k] for k in ("lane", "dist", "proj", "simple")]
        checks = int(f["checks"])
        fallback = int(f["fallback"])
        err = float(f["err"])
    a, b = road_return(lane[:, :41], dist[:, :41], proj[:, :41], simple, 10)
    pick = [0, *range(41, 49)]
    c, d = road_return(lane[:, pick], dist[:, pick], proj[:, pick], simple, 2)
    flag = (
        (a.astype("u1") << 2)
        | (b.astype("u1") << 3)
        | (c.astype("u1") << 4)
        | (d.astype("u1") << 5)
        | (local_return(y).astype("u1") << 6)
    )
    keep = (src[sl] < 2) & ok
    ctx = dict(
        group=key,
        source=src[sl].astype("b"),
        slot=slot[sl].astype("i"),
        offset=np.r_[0, cnt.cumsum()],
        track=y,
        score=score,
        F=ok,
        executed=controlled.astype("b"),
        continuous=motion(y),
        route_start=proj[:, 0],
        route_end=proj[:, 40],
    )
    assert (
        controlled
        == controlled[np.unique(key, return_inverse=True, return_index=True)[1]][
            np.unique(key, return_inverse=True)[1].ravel()
        ]
    ).all()
    return ctx, flag, keep, (checks, fallback, err)


def dedup(ctx, keep):
    y = ctx["track"]
    lab = ctx["executed"]
    out = np.zeros(len(y), bool)
    for a, b in zip(ctx["offset"][:-1], ctx["offset"][1:]):
        pool = np.flatnonzero(keep[a:b]) + a
        if not len(pool):
            continue
        # Greedy archive order within a class. Compare only the eight 2 Hz positions.
        for k in np.unique(lab[pool]):
            ids0 = pool[lab[pool] == k]
            if len(ids0) == 1:
                out[ids0] = True
                continue
            pos = y[ids0, :, :2]
            neighbors = (
                np.linalg.norm(pos[:, None] - pos[None, :], axis=-1).max(2) < 0.25
            )
            alive = np.ones(len(pos), bool)
            for j in range(len(pos)):
                if alive[j]:
                    out[ids0[j]] = True
                    alive[neighbors[j]] = False
    return out


def worker(i):
    ctx, flag, keep, stats = process(W / "raw" / f"{i:06d}.npz", i, ref, data)
    key = ctx["group"]
    excluded = (
        (flag != 0) | (data["official"][key] != 0) | local_return(data["plan"][key])
    )
    ctx.update(mask=flag, eligible=keep & ~excluded, kept=dedup(ctx, keep & ~excluded))
    np.savez(W / "execution" / f"{i:06d}.npz", **ctx)
    return i, flag, ctx["F"], ctx["executed"], ctx["kept"], stats


def run():
    global data, ref
    import multiprocessing as mp

    data = dict(np.load(W / "catalog.npz"))
    ref = references()
    n = len(data["row"])
    p = data["plan"]
    mask = data["official"].copy()
    raw = np.full(n, -1, "b")
    continuous = np.empty((n, 10), "f")
    for i in range(0, n, 100000):
        sl = slice(i, i + 100000)
        raw[sl] = mf.classify(p[sl])
        continuous[sl] = motion(p[sl])
        mask[sl] |= local_return(p[sl]).astype("u1") << 7
    print("Plan features", n, flush=True)
    tracked = np.full(n, -1, "b")
    passed = np.full(n, -1, "b")
    chosen = np.zeros(n, bool)
    stats = []
    (W / "execution").mkdir(exist_ok=True)
    tasks = list(range(0, N, 128))
    assert all((W / "raw" / f"{i:06d}.npz").is_file() for i in tasks)
    with mp.get_context("fork").Pool(6) as pool:
        for j, (i, flag, f, lab, kept, counts) in enumerate(
            pool.imap_unordered(worker, tasks), 1
        ):
            g = ref[1][ref[0][i] : ref[0][min(N, i + 128)]]
            np.bitwise_or.at(mask, g, flag)
            passed[g] = f
            tracked[g] = lab
            chosen[g[kept]] = True
            assert np.array_equal(f, passed[g]) and np.array_equal(lab, tracked[g])
            stats.append(counts)
            if j % 100 == 0:
                print("Executed", j, flush=True)
    assert not (chosen & (mask != 0)).any()
    assert np.isfinite(continuous).all()
    ix = np.argsort(data["row"], kind="stable").astype("i")
    off = np.r_[0, np.bincount(data["row"], minlength=N).cumsum()]
    # Distinct supervision protocols. No fallback from map to shape for ambiguous V2 rows.
    primary = np.where((mask == 0) & ((data["tier"] & 1) > 0), data["v2"], -1).astype(
        "b"
    )
    execution = np.where(chosen, tracked, -1).astype("b")
    for k, v in dict(
        **data,
        shape=raw,
        continuous=continuous,
        mask=mask,
        tracked=tracked,
        passed=passed,
        selected=execution,
        primary=primary,
        group=ix,
        offset=off,
    ).items():
        np.save(W / (k + ".npy"), v)
    for k in ORDER:
        np.save(W / (k + ".ids.npy"), ids(k))
    t = tab("sta")
    np.save(W / "sta.slot.npy", t[:, 1])
    counters = dict(
        comparisons=int(np.sum(np.array(stats)[:, 0])),
        fallback=int(np.sum(np.array(stats)[:, 1])),
        prior_max_error=float(np.max(np.array(stats)[:, 2])),
    )
    (W / "run.json").write_text(json.dumps(counters))
    print(counters)


if __name__ == "__main__":
    run()
