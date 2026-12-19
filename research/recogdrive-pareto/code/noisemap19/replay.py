"""All generated and reference plans are re-scored in the same NAVSIM V1 simulator."""

import numpy as np, os, time, pickle, lzma
import tracking19 as tr
from unittest.mock import patch
from broadphase import PDMDrivableMap, nearby
from core import metric, retry
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from navsim.evaluate.pdm_score import pdm_score
from navsim.common.dataclasses import Trajectory
import shapely as sh


def init():
    global fast, count
    fast = True
    count = 0
    tr.init()


def metrics(q):
    return np.array(
        [
            [
                a.score,
                a.no_at_fault_collisions,
                a.drivable_area_compliance,
                a.ego_progress,
                a.time_to_collision_within_bound,
                a.comfort,
                a.driving_direction_compliance,
            ]
            for a in q
        ]
    )


def sim(raw, p, mode):
    c = pickle.loads(raw)
    ans = tr.pdm_score_batch_same_cache(
        c, p, tr.sampling, tr.sim, tr.scorer, use_exact_array_conversion=mode
    )
    return metrics(ans), tr.sim.latest[1:, 5::5, :3].copy(), c


def run(row, p):
    global fast, count
    t = time.monotonic()
    raw = lzma.decompress(retry(lambda: metric(row).read_bytes()))
    count += 1
    check = count <= 2 or count % 256 == 0
    if fast:
        try:
            with patch.object(PDMDrivableMap, "points_in_polygons", nearby):
                y, x, c = sim(raw, p, True)
            if check:
                yy, xx, _ = sim(raw, p, False)
                if not (np.array_equal(y, yy) and np.array_equal(x, xx)):
                    raise ValueError("disagreement")
        except Exception as err:
            print("FALLBACK", os.getpid(), count, repr(err), flush=True)
            fast = False
    if not fast:
        y, x, c = sim(raw, p, False)
    scalar_error = -1.0
    if count == 1:
        u = metrics(
            [
                pdm_score(
                    pickle.loads(raw), Trajectory(p[j]), tr.sampling, tr.sim, tr.scorer
                )
                for j in (0, -1)
            ]
        )
        scalar_error = np.max(abs(y[[0, -1]] - u))
        assert scalar_error < 1e-6, scalar_error
    assert (
        y.shape == (len(p), 7)
        and x.shape == (len(p), 8, 3)
        and np.isfinite(y).all()
        and np.isfinite(x).all()
    )
    # Distinguish lane identity only when a unique polygon contains the tracked endpoint.
    mp = c.drivable_area_map
    types = {SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR}
    lanes = np.full(len(p), -1, dtype=np.int64)
    i, j = mp.query(sh.points(x[:, -1, :2]), predicate="within")
    for n, k in zip(i, j):
        if mp.map_types[k] in types:
            lanes[n] = int(mp.tokens[k]) if lanes[n] == -1 else -2
    a = c.ego_state.rear_axle
    v = max(0.0, c.ego_state.dynamic_car_state.rear_axle_velocity_2d.x)
    cs, sn = np.cos(a.heading), np.sin(a.heading)
    xy = (x[:, :, :2] - [a.x, a.y]) @ np.array([[cs, -sn], [sn, cs]])
    return dict(
        score=y,
        xy=xy.astype("f"),
        lane=lanes,
        v=v,
        checked=int(check),
        fast=int(fast),
        scalar_error=scalar_error,
        cpu=time.monotonic() - t,
    )
