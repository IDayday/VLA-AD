"""Re-score threshold changes twice and perturb plans +/- 1 cm in ego y."""

from roadset import *


def margins(x, c):
    shape = ev.car_polygons(x, c)
    corners = sh.get_coordinates(shape).reshape(len(x), 41, 5, 2)[:, :, :4]
    m = c.drivable_area_map
    types = [L.ROADBLOCK, L.INTERSECTION, L.DRIVABLE_AREA, L.CARPARK_AREA]
    # Use the underlying road union for a geometric diagnostic separate from V1.
    world = sh.union_all(
        [poly for poly, t in zip(m._geometries, m.map_types) if t in types]
    )
    assert not world.is_empty
    pts = sh.points(corners)
    signed = sh.distance(pts, world.boundary) * np.where(
        sh.covers(world, pts), 1.0, -1.0
    )
    obj = np.full(len(x), 100.0)
    for j in range(41):
        o = c.observation[j]
        ids = [k for k, t in enumerate(o.tokens) if t in c.observation.unique_objects]
        if ids:
            d = sh.distance(shape[:, j, None], np.asarray(o._geometries)[None, ids])
            obj = np.minimum(obj, d.min(1))
    return signed.min((1, 2)), obj


def inspect_one(job):
    i, p, y = job
    buf = raw(rr[i])
    n = len(p)
    bp = np.concatenate([p, p + [0, 0.01, 0], p - [0, 0.01, 0]]).astype("f")
    z, c = physical(buf, bp)
    v, c1 = physical(buf, p)
    assert np.max(abs(v["score"] - y)) < 1e-6
    assert np.all(z["F"][:n] == v["F"])
    assert abs(v["score"] - z["score"][:n]).max() < 1e-6
    road, obstacle = margins(v["x"], c1)
    return np.stack(
        [road, obstacle, z["F"][:n], z["F"][n : 2 * n], z["F"][2 * n :], v["lateral"]],
        1,
    )


if __name__ == "__main__":
    st = time.monotonic()
    init()
    rr = samples["eval"]
    jobs = []
    data = {}
    for name, folder, pattern in [
        ("old", X / "deploy/eval", "cross_@_4_prefix_0.05"),
        ("new", W / "retest", "TT@"),
    ]:
        keys = get(folder / "arms.json")
        ix = [0] + [keys.index(pattern.replace("@", str(i))) for i in range(3)]
        parts = []
        for f in sorted(folder.glob("??.npz")):
            with np.load(f) as a:
                p = a["p"]
                s = a["score"]
                b = len(p)
                parts.append(
                    dict(
                        idx=a["idx"],
                        token=a["token"],
                        p=p.reshape(b, -1, len(keys), 8, 3)[:, :, ix],
                        score=s.reshape(b, -1, len(keys), 7)[:, :, ix],
                    )
                )
        v = join(parts, rr)
        n = 0
        for i in range(len(rr)):
            a = ok(v["score"][i])
            j, k = np.where(a[:, 0:1] & ~a[:, 1:])
            k = k + 1
            if len(j) == 0:
                continue
            jobs.append(
                (
                    i,
                    v["p"][i][j[:, None], np.stack([k * 0, k], 1)].reshape(-1, 8, 3),
                    v["score"][i][j[:, None], np.stack([k * 0, k], 1)].reshape(-1, 7),
                )
            )
            n += len(j)
        data[name] = n
    print("flips", data, flush=True)
    with mp.get_context("fork").Pool(8, initializer=replay.init) as pool:
        a = np.concatenate(pool.map(inspect_one, jobs)).reshape(-1, 2, 6)
    np.savez(W / "flips.npz", rows=a)
    report = {}
    for label, b in zip(["old", "new"], [a[: data["old"]], a[data["old"] :]]):
        report[label] = dict(
            n=len(b),
            road_median=np.median(b[:, :, 0], axis=0),
            contact=(b[:, :, 1] < 1e-7).sum(0),
            within_cm=(abs(b[:, :, 0]) < 0.01).sum(0),
            change_1cm=(b[:, :, 2:3] != b[:, :, 3:5]).any(2).sum(0),
            retained=(((b[:, 0, 3:5] == 1) & (b[:, 1, 3:5] == 0)).all(1)).sum(),
        )
    put(W / "margins.json", report)
    print(report, time.monotonic() - st)
