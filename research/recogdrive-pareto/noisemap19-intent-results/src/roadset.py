"""Strict common-path diagnostic. Do not export row identifiers or geometries."""

from common19 import *
import events as ev, lzma, multiprocessing as mp, inspect
from run import replay
from events import L, sh
from audit_anchors import lengths, separated

exec(inspect.getsource(ev.label).replace("dest[:4]", "dest"), ev.__dict__)


def raw(r):
    return lzma.decompress(replay.retry(lambda: replay.metric(r).read_bytes()))


def path(c, x):
    line = c.centerline.linestring
    graph = ev.graphs[ev.city(c.ego_state.rear_axle.y)]
    m = c.drivable_area_map
    corr = np.array(
        [
            graph.get(int(i), int(i)) if t in [L.LANE, L.LANE_CONNECTOR] else -1
            for i, t in zip(m.tokens, m.map_types)
        ]
    )
    route = {graph.get(int(i), int(i)) for i in c.route_lane_ids}
    pts = sh.points(x[:, :, :2])
    ids = ev.lane_lookup(m, corr, x[:, :, :2].reshape(-1, 2)).reshape(x.shape[:2])
    stat = (
        np.all(ids == ids[:, :1], 1)
        & np.isin(ids[:, 0], list(route))
        & (ids[:, 0] >= 0)
    )
    # Require a simple centerline and a locally monotone, nearby projection.
    proj = sh.line_locate_point(line, pts)
    dist = sh.distance(line, pts).max(1)
    length = np.linalg.norm(np.diff(x[:, :, :2], axis=1), axis=2)
    change = np.diff(proj, axis=1)
    valid = (
        bool(line.is_simple)
        & (dist < 1.65)
        & (change.min(1) > -0.1)
        & (abs(change - length).max(1) < 0.35)
    )
    return dict(
        y=proj[:, -1] - proj[:, 0],
        track=length.sum(1),
        lateral=1.65 - dist,
        lane=ids,
        route=stat,
        simple=valid,
        path=valid & stat,
    )


def physical(buf, p):
    score, _, c = replay.sim(buf, p, False)
    full = replay.tr.sim.latest[1:].copy()
    x = full[:, :, :3]
    z = path(c, x)
    z.update(
        score=score,
        F=ok(score),
        p=p,
        x=x,
        plan=lengths(p),
        speed=np.linalg.norm(full[:, :, 3:5], axis=2),
    )
    return z, c


def screen(i):
    r = rows[i]
    p, n = inputs[i]
    a, c = physical(raw(r), np.concatenate((p, np.asarray(r["gt"], "f")[None])))
    e = ev.label(c, a["x"])
    assert np.array_equal(a["F"][:-1], prior[i].get("F", []))
    source = np.repeat([0, 1, 2], [*n, 1])
    a.update(
        source=source, **{j: e[j] for j in ("event", "order", "windows", "corridor")}
    )
    # A single conservative route atom. Unknown order and unknown gap stay unknown.
    ids = np.flatnonzero(a["path"] & a["F"] & (source != 2))
    keep = []
    near = 0
    for j in ids:
        if any(
            np.linalg.norm(a["x"][j, :, :2] - a["x"][k, :, :2], axis=1).max() < 0.25
            for k in keep
        ):
            near += 1
            continue
        keep.append(j)
    cand = []
    for j in keep:
        for k in keep:
            width = a["y"][k] - a["y"][j]
            if (
                width < 3
                or a["y"][j] < 0
                or any(a[h][j] != a[h][k] for h in ["event", "order"])
            ):
                continue
            cand.append((width, int(j), int(k)))
    meta = dict(
        n=len(p),
        gt=int(a["F"][-1]),
        F=int(a["F"][:-1].sum()),
        path=int(a["path"][:-1].sum()),
        ambiguous=int((~a["simple"][:-1]).sum()),
        route=int(a["route"][:-1].sum()),
        duplicate=near,
        kept=len(keep),
        eligible=int(bool(cand)),
        ordered=int(np.any(a["order"] >= 0)),
    )
    for m in (2, 3, 5):
        meta["ge" + str(m)] = int(len(separated(a["y"][keep], 1)) >= m)
    if cand:
        width, j, k = max(cand)
        y = a["y"][[j, k]]
        mid = [
            t
            for t in keep
            if 0.4 <= (a["y"][t] - y[0]) / width <= 0.6
            and all(a[h][j] == a[h][t] for h in ["event", "order"])
        ]
        meta.update(
            ends=[j, k],
            width=width,
            mid=int(bool(mid)),
            cross=int(source[j] != source[k]),
        )
    np.savez(W / "roads" / f"{i}.npz", **a)
    return meta


def init():
    ev.graphs = ev.maps()


if __name__ == "__main__":
    st = time.monotonic()
    init()
    rows = {r["idx"]: r for k in ("natural", "turn") for r in samples[k]}
    prior = {e["idx"]: e for f in (X / "events").glob("*.json") for e in get(f)}
    (W / "roads").mkdir(exist_ok=True)
    with np.load(X / "library.npz") as b:
        inputs = {i: (b[str(i)], b["n" + str(i)]) for i in rows}
    with mp.get_context("fork").Pool(48, initializer=replay.init) as pool:
        for n in (2, 32, len(rows)):
            out = pool.map(
                screen,
                list(rows)[:n]
                if n == 2
                else list(rows)[2:n]
                if n == 32
                else list(rows)[32:],
            )
            if n == 2:
                allrows = []
            allrows.extend(out)
            print(
                n,
                sum(z["eligible"] for z in allrows),
                time.monotonic() - st,
                flush=True,
            )
    put(W / "roadmeta.json", {str(i): z for i, z in zip(rows, allrows, strict=True)})
