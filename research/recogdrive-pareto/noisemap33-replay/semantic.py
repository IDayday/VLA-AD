"""Offline, request-specific evidence on NAVSIM tracked states. No policy input.

observe() emits additive scalars. Unknown observations never count as negatives.
Speed, actual lane transitions and directed junction traversal are distinct axes.
The old rule margins are auxiliary diagnostics, never semantic inputs.
"""
import numpy as np


_FIELDS = """
known success unknown speed_known lane_known turn_known source_state_velocity
source_pose_speed speed_start speed_end speed_delta speed_span slow cruise accel decel
map_available route_available centerline_known lane_endpoints_unique roadblock_same
lane_id_changed within_block_change junction route_endpoints cross_delta_m
route_turn_deg change_left change_right turn_left turn_right
margin_known stop_margin_m yaw_margin_deg trend_margin_m near_stop near_yaw
near_trend trend_mid trend_far near_request
""".split()


def _states(cache, world):
    """World rear axle poses and simulator speed over the 4 s horizon."""
    x = np.asarray(world, dtype=float)
    if x.ndim != 2 or x.shape[1] < 3 or len(x) not in (8, 9, 40, 41):
        raise ValueError("Expected NAVSIM poses or tracked states over 4 s")
    if len(x) in (8, 40):
        rear = cache.ego_state.rear_axle
        poses = np.vstack(([rear.x, rear.y, rear.heading], x[:, :3]))
    else:
        poses = x[:, :3]
    dt = 4. / (len(poses) - 1)
    if x.shape[1] >= 5:
        # StateIndex.VELOCITY_X / VELOCITY_Y in the V1 PDM simulator.
        return poses, np.linalg.norm(x[:, 3:5], axis=1), dt, True
    speed = np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1) / dt
    return poses, speed, dt, False


def _speed(out, speed, dt, request, from_state):
    if not np.isfinite(speed).all():
        return None
    n = max(1, round(.5 / dt))
    start = float(np.median(speed[:n]))
    end = float(np.median(speed[-n:]))
    delta = end - start
    lo, hi = np.quantile(speed, [.1, .9])
    span = hi - lo
    # Grey bands are unobserved for the affected request only.
    slow = True if hi <= 1.5 else False if hi >= 2 else None
    cruise = (True if lo >= 2 and abs(delta) <= 1 and span <= 1.5 else
              False if lo <= 1.5 or abs(delta) >= 1.5 or span >= 2 else None)
    accel = True if delta >= 1.5 else False if delta <= 1 else None
    decel = True if delta <= -1.5 else False if delta >= -1 else None
    out.update(speed_known=1, source_state_velocity=from_state, source_pose_speed=not from_state,
               speed_start=start, speed_end=end, speed_delta=delta, speed_span=span,
               slow=slow is True, cruise=cruise is True, accel=accel is True, decel=decel is True)
    if request < 4:
        return (slow, cruise, accel, decel)[request]
    return None


def _map_hits(mp, xy):
    """PDMDrivableMap uses Shapely 2 STRtree; support its dense API too."""
    if hasattr(mp, "query"):
        import shapely
        ix, polygon = mp.query(shapely.points(xy), predicate="within")
    else:
        polygon, ix = np.nonzero(mp.points_in_polygons(xy))
    hits = [dict(LANE=set(), ROADBLOCK=set(), junction=False) for _ in xy]
    for i, j in zip(ix, polygon):
        t = mp.map_types[j]
        name = getattr(t, "name", str(t).split(".")[-1])
        if name in ("LANE", "ROADBLOCK"):
            hits[i][name].add(str(mp.tokens[j]))
        if name in ("INTERSECTION", "LANE_CONNECTOR"):
            hits[i]["junction"] = True
    return hits


def _projection(cache, xy):
    """Project onto a directed route polyline; avoid end extension and U-turn ties."""
    line = getattr(getattr(cache, "centerline", None), "linestring", None)
    if line is None:
        return None
    coords = np.asarray(line.coords, dtype=float)
    if len(coords) < 2 or not np.isfinite(coords).all():
        return None
    start = coords[:-1, :2]
    direction = np.diff(coords[:, :2], axis=0)
    length = np.linalg.norm(direction, axis=1)
    ok = length > 1e-5
    if not ok.any():
        return None
    start, length, direction = start[ok], length[ok], direction[ok] / length[ok, None]
    station = np.cumsum(length) - length
    rel = xy[:, None, :] - start
    s = np.clip(np.sum(rel * direction, axis=-1), 0., length)
    residual = rel - direction * s[..., None]
    dist = np.linalg.norm(residual, axis=-1)
    nearest = np.argmin(dist, axis=1)
    ii = np.arange(len(xy))
    abs_s = station + s
    path_s = abs_s[ii, nearest]
    d = dist[ii, nearest]
    tangent = direction[nearest]
    forward = np.sum(tangent * residual[ii, nearest], axis=1)
    tied = (dist <= d[:, None] + .2) & (np.abs(abs_s - path_s[:, None]) > 5.)
    if (d.max() > 8 or np.any(tied) or np.abs(forward[[0, -1]]).max() > 1.5
            or path_s[-1] - path_s[0] < 4 or np.min(np.diff(path_s)) < -1):
        return None
    cross = tangent[:, 0] * residual[ii, nearest, 1] - tangent[:, 1] * residual[ii, nearest, 0]
    theta = np.arctan2(tangent[:, 1], tangent[:, 0])
    yaw = np.rad2deg(np.arctan2(np.sin(theta[-1]-theta[0]), np.cos(theta[-1]-theta[0])))
    return cross, yaw, d.max()


def _unique(s):
    return next(iter(s)) if len(s) == 1 else None


def _lanes(out, cache, xy, dt):
    """None = unobservable, 0 = known negative, +/-1 = left/right."""
    mp = getattr(cache, "drivable_area_map", None)
    if mp is None or not hasattr(mp, "map_types") or not hasattr(mp, "tokens"):
        return None, None
    hits = _map_hits(mp, xy)
    lanes = [_unique(h["LANE"]) for h in hits]
    blocks = [_unique(h["ROADBLOCK"]) for h in hits]
    endpoints = lanes[0] is not None and lanes[-1] is not None
    junction = any(h["junction"] for h in hits)
    same_block = None not in blocks and len(set(blocks)) == 1
    route_ids = getattr(cache, "route_lane_ids", None)
    route = set(map(str, route_ids)) if route_ids is not None else set()
    on_route = endpoints and lanes[0] in route and lanes[-1] in route
    projection = _projection(cache, xy)
    out.update(map_available=1, lane_endpoints_unique=endpoints, junction=junction,
               roadblock_same=same_block, lane_id_changed=endpoints and lanes[0] != lanes[-1],
               route_available=bool(route), route_endpoints=on_route)
    if projection is not None:
        cross, angle, dist = projection
        n = max(1, round(.5 / dt))
        shift = np.median(cross[-n:]) - np.median(cross[:n])
        out.update(centerline_known=1, cross_delta_m=shift, route_turn_deg=angle)
    lane, turn = None, None
    # A new segment ID after a roadblock boundary is not evidence of a lane change.
    # Only accept two distinct, stable lane footprints in the same roadblock.
    if same_block and endpoints and not junction:
        turn = 0
        seq = [x for x in lanes if x is not None]
        runs = [x for i, x in enumerate(seq) if i == 0 or x != seq[i-1]]
        nstable = 1 + round(.5 / dt)
        stable = (lanes[:nstable] == [lanes[0]] * nstable and
                  lanes[-nstable:] == [lanes[-1]] * nstable)
        # Tolerate one missing lane hit exactly on a polygon boundary.
        if stable and len(seq) >= len(xy) - 1:
            if len(runs) == 1 and len(seq) == len(xy):
                lane = 0
            if len(runs) == 2:
                out["within_block_change"] = 1
                if projection is not None and abs(shift) >= 1.5:
                    lane = 1 if shift > 0 else -1
    if (junction and on_route and not hits[0]["junction"] and not hits[-1]["junction"]
            and projection is not None and dist <= 3.0):
        if 30 <= abs(angle) <= 150:
            turn = 1 if angle > 0 else -1
        elif abs(angle) <= 15:
            turn = 0
    out.update(lane_known=lane is not None, turn_known=turn is not None,
               change_left=lane == 1, change_right=lane == -1,
               turn_left=turn == 1, turn_right=turn == -1)
    return lane, turn


def _old_margins(out, poses, request):
    # Separate diagnostic for label sensitivity. No old classifier call.
    if not np.isfinite(poses).all():
        return
    p = poses[::(len(poses)-1)//8]
    steps = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1)
    delta_yaw = p[1:, 2] - p[0, 2]
    yaw = abs(np.rad2deg(np.arctan2(np.sin(delta_yaw), np.cos(delta_yaw)).mean()))
    trend = abs(steps[4:].mean() - steps[:4].mean())
    md = abs(np.linalg.norm(p[-1, :2] - p[1, :2]) - 5)
    my = min(abs(yaw - 4.5), abs(yaw - 13))
    mt = abs(trend - .25)
    near = md <= .5 or (request != 0 and (my <= 1 or (request in (1, 2, 3) and mt <= .05)))
    out.update(margin_known=1, stop_margin_m=md, yaw_margin_deg=my, trend_margin_m=mt,
               near_stop=md <= .5, near_yaw=my <= 1, near_trend=mt <= .05,
               trend_mid=.05 < mt <= .15, trend_far=mt > .15, near_request=near)


def observe(cache, world, initial, request):
    """One post-tracking sequence -> scalar observations, no private geometry."""
    del initial  # Scores and the original classifier do not define the second label.
    if not 0 <= request < 8:
        raise ValueError("Expected request in [0,7]")
    out = dict.fromkeys(_FIELDS, 0.)
    poses, speed, dt, state = _states(cache, world)
    hit = _speed(out, speed, dt, request, state)
    if np.isfinite(poses[:, :2]).all():
        lane, turn = _lanes(out, cache, poses[:, :2], dt)
        if request >= 4:
            direction = lane if request in (4, 6) else turn
            hit = None if direction is None else direction == (1 if request in (4, 5) else -1)
        _old_margins(out, poses, request)
    out.update(known=hit is not None, success=bool(hit), unknown=hit is None)
    return {k: float(v) for k, v in out.items()}
