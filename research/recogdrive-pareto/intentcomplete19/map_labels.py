"""Score evidence using both planned and tracked poses. Never infer permission from a lane ID."""

from core import *
import sqlite3
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, str(BASE / "gridstart18/snapshot/gridpilot18"))
import graph
from graph import lanes


def setup():
    global origin, city
    if os.environ.get("NAVSIM_MAPS"):
        lanes.M = Path(os.environ["NAVSIM_MAPS"])
    graph.setup()
    for name, m in graph.maps.items():
        f = next((lanes.M / name).glob("*/map.gpkg"))
        with sqlite3.connect("file:" + str(f) + "?mode=ro&immutable=1", uri=True) as db:
            turns = dict(db.execute("select fid,turn_type_fid from lane_connectors"))
        m.turn = np.array(
            [turns.get(k, 0) if j >= m.regular else 0 for j, k in enumerate(m.info[:, 0])] + [0], "i1"
        )
    with np.load(W / "frozen.npz") as z:
        origin, city = z["origin"], z["city"]


def evidence(m, idx, p):
    reg = (idx >= 0) & (idx < m.regular)
    back = (idx[:, -6:] == idx[:, :1]).all(1) & reg[:, 0]
    diff = reg & (idx != idx[:, :1])
    away = (diff[:, :-5] & (sliding_window_view(idx, 6, axis=1) == idx[:, :-5, None]).all(2)).any(1)
    returned = back & away
    # A 2-sample stable shared boundary change, allowing ambiguous points close to the line.
    last = np.maximum.accumulate(np.where(reg, np.arange(idx.shape[1]), -1), 1)
    last = np.take_along_axis(idx, np.maximum(last, 0), axis=1)
    before, after = last[:, :-2], idx[:, 1:-1]
    cross = (before >= 0) & (before < m.regular) & (before != after) & reg[:, 1:-1] & (after == idx[:, 2:])
    u, v = m.info[before], m.info[after]
    adjacent = (
        cross
        & (u[:, :, 1] == v[:, :, 1])
        & (abs(u[:, :, 2] - v[:, :, 2]) == 1)
        & (u[:, :, 5] == 0)
        & (v[:, :, 5] == 0)
    )
    left = (adjacent & (u[:, :, 3] == v[:, :, 4]) & (u[:, :, 3] > 0)).any(1)
    right = (adjacent & (u[:, :, 4] == v[:, :, 3]) & (u[:, :, 4] > 0)).any(1)
    kinds = m.turn[idx]
    lt, rt, ut = [(kinds == j).sum(1) for j in [1, 2, 3]]
    h = np.rad2deg(p[:, -1, 2])
    simple = lt + rt + ut == 0
    turn = ~(left | right) & (ut == 0)
    y = np.select(
        [
            turn & (lt >= 6) & (rt == 0) & (h >= 20),
            turn & (rt >= 6) & (lt == 0) & (h <= -20),
            left & ~right & simple,
            right & ~left & simple,
        ],
        [5, 7, 4, 6],
        default=-1,
    )
    uncertain = (~simple) | left | right | ((idx < 0).sum(1) > 10) | (np.abs(h) > 20)
    return y, uncertain, returned


def labels(i, p, z):
    m = graph.maps[city[i]]
    o = origin[i]
    poly = np.concatenate([p, z])
    a = np.pad(poly[:, :, :2], ((0, 0), (1, 0), (0, 0)))
    t = np.arange(1, 6) / 5
    xy = (
        a[:, :-1, None, :] * (1 - t[None, None, :, None]) + a[:, 1:, None, :] * t[None, None, :, None]
    ).reshape(len(a), 40, 2)
    idx = lanes.lookup(m, lanes.world(np.pad(xy, ((0, 0), (1, 0), (0, 0))), o), False)
    y, unknown, returned = evidence(m, idx, poly)
    k = len(p)
    planned, tracked = y[:k], y[k:]
    both = (planned >= 4) & (tracked == planned)
    speed = pace(p)
    # Unknown or incomplete junction actions only provide a speed target.
    cls = np.where(both, planned, speed).astype("i1")
    weak = unknown[:k] | unknown[k:] | (speed != pace(z))
    conf = np.where(both, 1, np.where(weak, 3, 2)).astype("i1")
    back = returned[:k] | returned[k:] | out_back(p) | out_back(z)
    return cls, conf, back, planned.astype("i1"), tracked.astype("i1")


def annotate(src, out):
    with np.load(io.BytesIO(raw(src))) as a:
        rows = a["row"]
        p = a["plan"]
        tr = a["track"]
    offsets = np.r_[0, np.flatnonzero(np.diff(rows)) + 1, len(rows)]
    blocks = [labels(rows[k], p[k:b], tr[k:b]) for k, b in zip(offsets, offsets[1:])]
    result = {
        k: np.concatenate(v)
        for k, v in zip(["intent", "evidence", "back", "plan_topo", "track_topo"], zip(*blocks))
    }
    packed(out, row=rows, **result)


if __name__ == "__main__":
    setup()
    dest = W / "evidence"
    dest.mkdir(exist_ok=True)
    pending = set(f"{k:05}.npz" for k in range(0, len(np.load(W / "gaps.npy")), 32)) - set(
        i.name for i in dest.glob("*.npz")
    )
    print("ready", len(pending), time.ctime(), flush=True)
    while pending:
        files = sorted(pending & set(i.name for i in (W / "replays").glob("*.npz")))
        if not files:
            time.sleep(5)
            continue
        for file in files:
            annotate(W / "replays" / file, dest / file)
            pending.remove(file)
            if len(pending) % 24 == 0:
                print("pending", len(pending), time.ctime(), flush=True)
