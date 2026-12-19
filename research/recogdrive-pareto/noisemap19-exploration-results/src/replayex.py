from protocol import *
from roadset import physical, raw, replay, init, ev, sh
from retime import retime, dist
import multiprocessing as mp


def evaluate(task):
    n, i = task
    dest = root(n) / f"{i:04}.npz"
    if dest.exists():
        return
    r = sets[n][i]
    buf = raw(r)
    with np.load(W / "generated" / n / f"{i//2:04}.npz") as a:
        p = a["p"][i % 2].reshape(-1, 8, 3)
        x = a["x"][i % 2]
        assert r["idx"] == a["idx"][i % 2]
        out = dict(cost=a["cost"] * 0.5, check=a["check"])
    start = time.monotonic()
    z, c = physical(buf, p)
    v = max(0.0, float(x[4]))
    line = c.centerline.linestring
    progress = sh.line_locate_point(line, sh.points(z["x"][..., :2]))
    progress -= progress[:, :1].copy()
    assert np.allclose(progress[:, -1], z["y"])
    out.update(
        p=p,
        x=x,
        v=v,
        progress=progress,
        score=z["score"],
        same=z["path"],
        F=z["F"],
        track=z["track"],
        lateral=z["lateral"],
        elapsed=time.monotonic() - start,
    )
    # Pre-existing traffic near the constant speed centerline, independent of model output.
    ref = z["x"][0, 0]
    s0 = sh.line_locate_point(line, sh.Point(ref[:2]))
    s = s0 + np.arange(41) * 0.1 * v
    xy = sh.get_coordinates(sh.line_interpolate_point(line, s))
    cruise = np.column_stack(
        [xy, np.arctan2(np.gradient(xy[:, 1]), np.gradient(xy[:, 0]))]
    )
    cars = ev.car_polygons(np.concatenate([cruise[None], z["x"][:48]]), c)
    gap = np.full((49, 41), 100.0)
    for j in range(41):
        frame = c.observation[j]
        tokens = [t for t in frame.tokens if t in c.observation.unique_objects]
        if tokens:
            obj = sh.union_all([frame[t] for t in tokens])
            gap[:, j] = sh.distance(cars[:, j], obj)
    out.update(
        gap=gap[1:].min(-1),
        cruise=gap[0].min(),
        support=(s[-1] <= line.length and z["route"].any()),
        margin=(gap[1:] < 1.0).sum(1) * 0.1,
    )
    if not n.endswith("_2"):
        start = time.monotonic()
        idx = np.arange(48)
        pert = np.stack([retime(q, [-0.15, 0.15]) for q in p[:48]]).reshape(-1, 8, 3)
        u, _ = physical(buf, pert)
        out.update(
            ps=u["score"].reshape(48, 2, 7),
            valid=(u["path"] & u["F"]).reshape(48, 2),
            py=u["y"].reshape(48, 2),
            pert_s=time.monotonic() - start,
        )
        start = time.monotonic()
        ac = np.r_[0:16, 32:48]
        e = []
        for which in [idx[:1], idx[:32], ac, idx, idx[32:33]]:
            ss, _, _ = replay.sim(buf, p[which], False)
            e.append(abs(ss - z["score"][which]).max())
        out.update(error=e, audit_s=time.monotonic() - start)
    np.savez(dest, **out)


if __name__ == "__main__":
    sets = {n: read(n.removesuffix("_2")) for n in sys.argv[1:]}
    init()
    for n in sets:
        root(n).mkdir(parents=True, exist_ok=True)
    with mp.get_context("fork").Pool(48, initializer=replay.init) as pool:
        for n, rr in sets.items():
            st = time.monotonic()
            pool.map(evaluate, [(n, i) for i in range(len(rr))])
            print(n, len(rr), time.monotonic() - st, flush=True)
