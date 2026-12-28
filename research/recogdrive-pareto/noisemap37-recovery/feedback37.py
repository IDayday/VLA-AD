"""Training-only R37 pilot attribution, using the R32 CPU worker and NAVSIM V1.

feedback(row, plans[K,8,3]) scores one scene and returns a plain dict:
  scores [K,9]  PDMS, NC, DAC, progress, TTC, comfort, direction, pass, label.
  tracked [K,40,5]  world centre x/y, yaw, full length/width at 0.1..4.0 s.
  yaw  initial world heading.  kind [K]  principal component below its ceiling.
  valid [K]  a time and a usable translation axis exist. Apply your own low-score
      threshold separately. No extrapolation of t=0 events to an invented time.
  time [K]  seconds on tracked trajectory (TTC uses time of *prediction*).
  lead [K]  TTC projection horizon in seconds, 0 for all other components.
  normal [K,2]  suggested unit translation in world axes, a proxy only.
  Invalid entries have time=lead=0 and normal=(0,0). No object IDs leave the worker.

rescore(row, plans) returns only scores and tracked boxes. Initialize with
sim32.init_cpu() once in each CPU worker. No future information at deployment.
"""
import numpy as np


def rescore(row, plans):
    import sim32
    from replay36 import tracked_boxes

    plans = np.asarray(plans)
    if plans.ndim != 3 or plans.shape[1:] != (8, 3) or not len(plans):
        raise ValueError("need nonempty [K,8,3] plans for one scene")
    scores = sim32.score((row, plans))
    return scores, tracked_boxes(sim32.replay.tr.scorer)


def _kind(s):
    # Avoid labelling the zeroed progress of an at-fault/off-road plan as slow.
    for k, tag in ((1, "NC"), (2, "DAC"), (4, "TTC"), (5, "comfort")):
        if s[k] < .999999:
            return tag
    if s[6] >= .999999 and s[3] < .999999:
        return "progress"
    return "unlocalized"


def _unit(vec):
    if vec is None:
        return None
    v = np.asarray(vec, dtype=float)
    norm = np.linalg.norm(v)
    return v / norm if v.shape == (2,) and np.isfinite(norm) and norm > 1e-8 else None


def _contact(ego, polygon):
    from events36 import sat_margin
    from replay36 import box

    if not hasattr(polygon, "exterior"):
        return None
    corners = np.asarray(polygon.exterior.coords, float)
    if corners.shape != (5, 2):
        return None
    # OBBs only. Do not approximate arbitrary static shapes by rectangles.
    edges = np.diff(corners, axis=0)
    if (np.max(np.abs(edges[:2] + edges[2:])) > 1e-6
            or abs(edges[0] @ edges[1]) > 1e-6):
        return None
    gap, n = sat_margin(ego, box(corners))
    return n if gap <= 1e-6 else None


def _fault_target(q, j, tracked, faults):
    # q index 0 is the PDM reference. R36 fault logs index futures from zero.
    tick = q._collision_time_idcs[j]
    if not 1 <= tick <= 40:
        return None
    t = int(tick)
    ids = sorted(uid for uid, index in faults if index + 1 == t)
    if not ids:
        return None
    return t, 0, _contact(tracked[t - 1], q._observation[t][ids[0]])


def _project(ego, speed, dt):
    out = np.asarray(ego, float).copy()
    out[:2] += speed * np.array([np.cos(out[2]), np.sin(out[2])]) * dt
    return out


def _ttc_targets(q, rows, tracked):
    """Replay PDMScorer._calculate_ttc through the first flagged base tick.

    The recorded TTC time alone does not identify the projected actor. Include
    earlier contacts that blacklist tokens and the original ahead/behind rules.
    The proposed axis holds speed and heading fixed on the projected box.
    """
    ids = [j for j in rows if 1 <= q._ttc_time_idcs[j] <= 40]
    if not ids:
        return {}
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import (
        creation, StateSE2, is_agent_ahead, is_agent_behind, SemanticMapLayer,
        EgoAreaIndex,
    )
    obs = q._observation
    hits, blocked = {}, {j: set(obs.collided_track_ids) for j in ids}
    dt = q.proposal_sampling.interval_length
    stops = q._ttc_time_idcs[ids].astype(int)
    end = int(stops.max()) + 1
    states = q._states[ids, :end]
    speeds = np.hypot(states[..., 3], states[..., 4])
    delta = np.stack((np.cos(states[..., 2]), np.sin(states[..., 2])), -1) * speeds[..., None]
    vertices = q._ego_coords[ids, :end, :4, :]
    lead = np.array([0, 3, 6, 9])
    polys = creation.polygons(vertices[:, :, None] +
                              delta[:, :, None, None] * (dt * lead)[:, None, None])
    for t in range(end):
        for k, shift in enumerate(lead):
            frame = obs[t + int(shift)]
            for ix, b in zip(*frame.query(polys[:, t, k], predicate="intersects")):
                j = ids[ix]
                uid = frame.tokens[b]
                if (j in hits or t > stops[ix] or uid in blocked[j] or obs.red_light_token in uid
                        or speeds[ix, t] < q._config.stopped_speed_threshold):
                    continue
                rear = StateSE2(*states[ix, t, :3])
                poly = frame[uid]
                centre = poly.centroid
                actor = StateSE2(centre.x, centre.y, obs.unique_objects[uid].box.center.heading)
                off = (q._ego_areas[j, t, EgoAreaIndex.MULTIPLE_LANES] or
                       q._ego_areas[j, t, EgoAreaIndex.NON_DRIVABLE_AREA])
                if is_agent_ahead(rear, actor) or (
                    (off or q._drivable_area_map.is_in_layer(rear.point, layer=SemanticMapLayer.INTERSECTION))
                    and not is_agent_behind(rear, actor)
                ):
                    # Any disagreement in the first event time disables local targeting.
                    if t == stops[ix]:
                        ego = _project(tracked[j - 1, t - 1], speeds[ix, t], dt * shift)
                        hits[j] = (t, int(shift), _contact(ego, poly))
                    else:
                        hits[j] = None
                else:
                    blocked[j].add(uid)
    return hits


def _road_target(q, j):
    """First DAC failure. Translate the worst outside corner toward the road."""
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import (
        EgoAreaIndex, SemanticMapLayer as Layer,
    )
    import shapely as sh
    from shapely.ops import nearest_points

    idx = np.flatnonzero(q._ego_areas[j, :, EgoAreaIndex.NON_DRIVABLE_AREA])
    if not len(idx) or not idx[0]:
        return None
    t = int(idx[0])
    m = q._drivable_area_map
    road = m.get_indices_of_map_type(
        [Layer.ROADBLOCK, Layer.INTERSECTION, Layer.DRIVABLE_AREA, Layer.CARPARK_AREA])
    if not len(road):
        return None
    corners = q._ego_coords[j, t, :4]
    shapes = np.asarray(m._geometries, dtype=object)[road]
    points = sh.points(corners)
    dist = sh.distance(points[:, None], shapes[None, :])
    if not np.isfinite(dist).all():
        return None
    i = int(dist.min(axis=1).argmax())
    if dist[i].min() <= 1e-8:   # on a polygon boundary with no resolvable offset
        return None
    target = nearest_points(points[i], shapes[dist[i].argmin()])[1]
    return t, 0, np.array([target.x, target.y]) - corners[i]


def _progress_target(q, j):
    # Progress is measured using endpoint centre projection onto the route.
    # This gives a route tangent, not evidence that higher speed is safe.
    from shapely import Point

    line = q._centerline.linestring
    xy = q._ego_coords[j, -1, -1]
    s = float(line.project(Point(*xy)))
    if not (np.isfinite(s) and .05 < s < line.length - .05):
        return None
    a, b = line.interpolate(s - .05), line.interpolate(s + .05)
    return 40, 0, np.array([b.x - a.x, b.y - a.y])


def _attribute(q, scores, tracked):
    from replay36 import fault_times

    k = len(scores)
    if scores.shape != (k, 9) or tracked.shape != (k, 40, 5) or not np.isfinite(scores).all():
        raise ValueError("need R32 score columns and R36 tracked boxes")
    dt = q.proposal_sampling.interval_length
    if not np.isclose(dt, .1):
        raise ValueError("need V1 10 Hz sampling")
    kind = np.array([_kind(s) for s in scores])
    normal, valid = np.zeros((k, 2)), np.zeros(k, bool)
    time, lead = np.zeros(k), np.zeros(k)
    faults = fault_times(q) if (kind == "NC").any() else None
    ttc = _ttc_targets(q, np.flatnonzero(kind == "TTC") + 1, tracked)
    for i, reason in enumerate(kind):
        j = i + 1
        if reason == "NC":
            target = _fault_target(q, j, tracked[i], faults[i])
        elif reason == "DAC":
            target = _road_target(q, j)
        elif reason == "TTC":
            target = ttc.get(j)
        elif reason == "progress":
            target = _progress_target(q, j)
        else:
            # V1 comfort tests filtered acceleration/jerk/yaw over the horizon.
            # A failed comfort bit alone cannot define a translation direction.
            continue
        if target is None:
            continue
        tick, lookahead, axis = target
        n = _unit(axis)
        if n is not None and 1 <= tick <= 40:
            time[i], lead[i] = tick * dt, lookahead * dt
            normal[i], valid[i] = n, True
    return dict(scores=scores, tracked=tracked, yaw=float(q._states[1, 0, 2]),
                kind=kind, valid=valid, time=time, lead=lead, normal=normal)


def feedback(row, plans):
    import sim32
    scores, tracked = rescore(row, plans)
    return _attribute(sim32.replay.tr.scorer, scores, tracked)
