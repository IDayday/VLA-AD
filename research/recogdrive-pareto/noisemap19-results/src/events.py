"""10 Hz V1 trace and conservative event proxy. Run in checkout environment on CPUs."""

from data19 import *
from topology import *
import multiprocessing as mp, pickle, lzma, sqlite3, sys

sys.path.insert(0, str(kit.parent / "code/noisemap19"))
import run, shapely as sh
from run import replay
from nuplan.common.maps.maps_datatypes import SemanticMapLayer as L
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType


def maps():
    ans = {}
    for f in Path(os.environ["NUPLAN_MAPS_ROOT"]).glob("*/*/map.gpkg"):
        with sqlite3.connect("file:" + str(f) + "?mode=ro&immutable=1", uri=True) as db:
            edges = db.execute(
                "select fid,exit_lane_fid,entry_lane_fid from lane_connectors"
            ).fetchall()
            ans[f.parents[1].name] = corridor(edges)
    assert len(ans) == 4
    return ans


def city(y):
    # UTM northing. These four map regions have disjoint ranges.
    return (
        "sg-one-north"
        if y < 1e6
        else "us-nv-las-vegas-strip"
        if y < 4.2e6
        else "us-pa-pittsburgh-hazelwood"
        if y < 4.6e6
        else "us-ma-boston"
    )


def lane_lookup(mp, corr, xy):
    out = np.full(len(xy), -1)
    i, j = mp.query(sh.points(xy), predicate="within")
    ids = corr[j]
    ok = ids >= 0
    i, ids = i[ok], ids[ok]
    out[i] = ids
    out[i[out[i] != ids]] = -2
    return out


def actor_data(c, mp, corr):
    obs = c.observation
    objects = {
        t
        for t, o in obs.unique_objects.items()
        if o.tracked_object_type == TrackedObjectType.VEHICLE
    }
    if not objects:
        return [], None
    keys = sorted(objects.intersection(*(set(obs[i].tokens) for i in range(41))))
    if not keys:
        return [], None
    polys = np.array([[obs[i][t] for t in keys] for i in range(41)], object)
    pos = sh.get_coordinates(sh.centroid(polys)).reshape(41, len(keys), 2)
    labels = lane_lookup(mp, corr, pos.reshape(-1, 2)).reshape(41, -1)
    return keys, (polys, pos, labels)


def car_polygons(x, c):
    p = c.ego_state.car_footprint.vehicle_parameters
    corner = np.array(
        [
            [p.front_length, p.width / 2],
            [p.front_length, -p.width / 2],
            [-p.rear_length, -p.width / 2],
            [-p.rear_length, p.width / 2],
        ]
    )
    u = np.stack([np.cos(x[..., 2]), np.sin(x[..., 2])], -1)
    v = u[..., ::-1] * [-1, 1]
    return sh.polygons(
        x[..., None, :2]
        + u[..., None, :] * corner[:, 0, None]
        + v[..., None, :] * corner[:, 1, None]
    )


def label(c, x):
    mp = c.drivable_area_map
    graph = graphs[city(c.ego_state.rear_axle.y)]
    corr = np.array(
        [
            graph.get(int(id), int(id)) if kind in [L.LANE, L.LANE_CONNECTOR] else -1
            for id, kind in zip(mp.tokens, mp.map_types)
        ]
    )
    route = {graph.get(int(i), int(i)) for i in c.route_lane_ids}
    ids = lane_lookup(mp, corr, x[:, :, :2].reshape(-1, 2)).reshape(len(x), 41)
    a = np.array([stable(v) for v in ids])
    dest, entry = a.T
    route_ok = np.isin(dest, list(route))
    dest[~route_ok] = -1
    keys, data = actor_data(c, mp, corr)
    order = np.full(len(x), -1)
    gaps = [None] * len(x)
    windows = np.full((len(x), 4), -1)
    if keys:
        polys, pos, labels = data
        for i, (d, t) in enumerate(zip(dest, entry)):
            if d < 0 or t < 4 or not (ids[i, 0] >= 0 and ids[i, 0] != d):
                continue
            # Require a stable different corridor, plus the same neighbours for 3 consecutive samples.
            found = []
            for j in range(t, t + 3):
                loc = x[i, j]
                r = pos[j] - loc[:2]
                cs = np.cos(loc[2])
                sn = np.sin(loc[2])
                along = r @ [cs, sn]
                eligible = (
                    (labels[j] == d) & (np.abs(r @ [-sn, cs]) < 3.5) & (abs(along) < 45)
                )
                back = np.flatnonzero(eligible & (along < 0))
                front = np.flatnonzero(eligible & (along > 0))
                if not len(back) or not len(front):
                    break
                found.append(
                    (
                        d,
                        int(back[along[back].argmax()]),
                        int(front[along[front].argmin()]),
                    )
                )
            if len(found) == 3 and len(set(found)) == 1:
                gaps[i] = found[0]
        # One conflict per target corridor, picked without looking at model output.
        for d in sorted(set(dest[:4]) - {-1}):
            ref = np.where(dest[:4] == d)[0][0]
            lane = sh.union_all(np.asarray(mp._geometries)[corr == d])
            s = x[ref]
            near = sh.LineString(s[:, :2])
            if near.length < 3:
                continue
            eligible = np.flatnonzero(np.linalg.norm(pos[-1] - pos[0], axis=1) > 4.0)
            if not len(eligible):
                continue
            sweeps = sh.linestrings(pos[:, eligible].transpose(1, 0, 2))
            for j in eligible[sh.intersects(sweeps, near)]:
                j0 = np.unravel_index(
                    np.linalg.norm(pos[:, None, j] - s[None, :, :2], axis=-1).argmin(),
                    (41, 41),
                )
                turn = pos[-1, j] - pos[0, j]
                if abs(
                    turn @ [np.cos(s[j0[1], 2]), np.sin(s[j0[1], 2])]
                ) > 0.866 * np.linalg.norm(turn):
                    continue
                zone = sh.intersection(lane, sh.union_all(polys[:, j]))
                if zone.is_empty or zone.area < 1.0:
                    continue
                b = interval(sh.intersects(polys[:, j], zone))
                if b is None:
                    continue
                mask = np.where(dest == d)[0]
                occ = sh.intersects(car_polygons(x[mask], c), zone)
                for i, over in zip(mask, occ):
                    u = interval(over)
                    val = relation(u, b)
                    if u is not None:
                        windows[i] = [*u, *b]
                    if val >= 0:
                        order[i] = 2 * d + val
                break
    return dict(
        corridor=dest,
        event=signatures(gaps),
        order=order,
        windows=windows,
        entry=entry,
        start=ids[:, 0],
        raw_end=ids[:, -1],
        actors=len(keys),
        progress=np.linalg.norm(np.diff(x[..., :2], axis=1), axis=2).sum(1),
    )


def one(i):
    r = rr[i]
    p = np.concatenate([np.asarray(r["target"], "f"), aa["p"][i, :64], bb["p"][i, :64]])
    buf = lzma.decompress(run.k.c.retry(lambda: run.k.metric(r).read_bytes()))
    scores, _, c = replay.sim(buf, p, False)
    x = replay.tr.sim.latest[1:, :, :3].copy()
    assert x.shape == (132, 41, 3)
    a = c.ego_state.rear_axle
    cs, sn = np.cos(a.heading), np.sin(a.heading)
    check = (x[:, 5::5, :2] - [a.x, a.y]) @ np.array([[cs, -sn], [sn, cs]])
    ref = lambda k: np.concatenate([aa[k][i, 112:], aa[k][i, :64], bb[k][i, :64]])
    err = np.max(abs(check.astype("f") - ref("xy")))
    assert err < 1.0e-5 and np.array_equal(ok(scores), ok(ref("score")))
    return dict(idx=r["idx"], token=r["token"], error=err, **label(c, x))


if __name__ == "__main__":
    start = time.monotonic()
    graphs = maps()
    out = root / "P1/P1.1" / sys.argv[1]
    out.mkdir(exist_ok=True, parents=True)
    rr = rows()
    aa, bb = [archive("base1", s, rr) for s in "AB"]
    with mp.get_context("fork").Pool(48, initializer=replay.init) as pool:
        for j, ix in enumerate(
            np.array_split(np.arange(min(len(rr), int(sys.argv[2]))), 16)
        ):
            path = out / f"{j:02d}.npz"
            if not len(ix) or path.exists():
                continue
            res = pool.map(one, ix)
            with path.with_suffix(".tmp").open("wb") as f:
                np.savez(f, **{k: np.stack([t[k] for t in res]) for k in res[0]})
            path.with_suffix(".tmp").replace(path)
            print(j, len(ix), time.monotonic() - start, flush=True)
