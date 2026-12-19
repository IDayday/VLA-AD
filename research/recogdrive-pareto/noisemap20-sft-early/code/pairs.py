"""Select observed matched pairs before loading any model or its outcomes."""
import os, json, sys, pickle, lzma, time
from pathlib import Path
import multiprocessing as mp
import numpy as np
from shapely.geometry import Point
from score_curve import root, rows, replay, group
from cache8 import _relative
from maneuvers import classify
import tracking19 as tr
from navsim.evaluate.pdm_score_batch import (
    _trajectory_arrays_to_state_array_interpolated_exact as fast,
    get_trajectory_as_array,
)

nav = Path(os.environ["NAV8"])
des = root / "design"
hist = np.load(nav / "split.npy")
val = np.load(des / "split.npy")
offset = np.load(nav / "offset.npy")
plan = np.load(nav / "plan.npy", mmap_mode="r")
label = np.load(des / "label.npy", mmap_mode="r")
st = np.memmap(
    Path(os.environ["FEATURE_LOCAL"]) / "small.dat",
    mode="r",
    dtype="float32",
    shape=(len(rows), 24),
)


def frame(i):
    car = pickle.loads(
        lzma.decompress(replay.retry(lambda: replay.metric(rows[i]).read_bytes()))
    )
    ego = car.ego_state
    o = ego.rear_axle
    path = car.centerline.linestring
    s = path.project(Point(o.x, o.y))
    if s + 20 > path.length:
        return
    front = path.interpolate(s + 20)
    a = np.array([np.cos(o.heading), np.sin(o.heading)])
    lat = np.array([-a[1], a[0]])
    xy = np.array([front.x - o.x, front.y - o.y])
    if abs(xy @ lat) > 2.0 or xy @ a < 18:
        return
    obs = car.observation
    gaps = []
    for tok in obs[0].tokens:
        obj = obs.unique_objects.get(tok)
        if obj is None or obj.tracked_object_type.name != "VEHICLE":
            continue
        pos = np.array([obj.center.x - o.x, obj.center.y - o.y])
        if (
            abs(pos @ lat) > 1.6
            or pos @ a <= 0
            or np.cos(obj.center.heading - o.heading) < np.cos(np.deg2rad(20))
        ):
            continue
        gaps.append(
            float(
                pos @ a
                - obj.box.length / 2
                - ego.car_footprint.vehicle_parameters.front_length
            )
        )
    if not gaps or not 1 < min(gaps) < 55:
        return
    l, h = offset[i : i + 2]
    p = plan[l:h]
    y = label[l:h]
    pdm = get_trajectory_as_array(car.trajectory, tr.sampling, ego.time_point)
    states = fast(car, p.astype(float), tr.sampling)
    tracks = tr.sim.simulate_proposals(np.concatenate([pdm[None], states]), ego)[
        1:, 5::5, :3
    ]
    x = _relative(tracks, [o.x, o.y, o.heading])
    np.testing.assert_array_equal(classify(x), y)
    speed = np.linalg.norm(st[i, 20:22])
    assert np.isfinite(speed)
    navdir = st[i, 12:16].tolist()
    intervals = {}
    for k in range(4):
        where = y == k
        if not where.any():
            continue
        v = x[where, -1, 0]
        intervals[k] = [float(v.min()), float(v.max())]
    return dict(
        i=int(i),
        g=int(group[i]),
        v=float(speed),
        cmd=navdir,
        gap=min(gaps),
        intervals=intervals,
    )


def make(data):
    candidates = []
    for x in data:
        for y in data:
            if (
                x["g"] == y["g"]
                or x["cmd"] != y["cmd"]
                or y["gap"] - x["gap"] < 5
                or abs(x["v"] - y["v"]) > 0.75
            ):
                continue
            for k, (a, b) in x["intervals"].items():
                if k not in y["intervals"]:
                    continue
                c, d = y["intervals"][k]
                if c - b >= 0.5:
                    candidates.append(
                        (
                            abs(x["v"] - y["v"]),
                            x["i"],
                            y["i"],
                            k,
                            y["gap"] - x["gap"],
                            c - b,
                        )
                    )
    taken = set()
    keep = []
    for v, i, j, k, g, m in sorted(candidates):
        if i not in taken and j not in taken:
            taken.update([i, j])
            keep.append([i, j, k, v, g, m])
    return keep


if __name__ == "__main__":
    out = root / "ordered"
    out.mkdir(exist_ok=True)
    with mp.get_context("fork").Pool(14, initializer=tr.init) as pool:
        for fold in (1, 2):
            ids = np.flatnonzero((hist == fold) & (val == 1))
            start = time.time()
            data = [q for q in pool.imap(frame, ids, chunksize=12) if q]
            pairs = make(data)
            print(
                fold,
                len(ids),
                len(data),
                len(pairs),
                np.bincount([q[2] for q in pairs], minlength=8),
                round(time.time() - start, 2),
                flush=True,
            )
            (out / f"fold{fold}.json").write_text(
                json.dumps(dict(eligible=len(ids), front=len(data), pairs=pairs))
            )
