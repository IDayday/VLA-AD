"""CPU only. Keep all per-object and per-scene information in the private run."""
import numpy as np
from events36 import pair_metrics, select_event
from couple36 import ARMS


def tracked_boxes(scorer):
    # Reference is proposal 0; time 0 is present. Inputs are rear-axle states.
    x = scorer._states[1:,1:]
    p = scorer._vehicle_parameters
    a = x[...,2]
    delta = np.stack((np.cos(a), np.sin(a)), axis=-1)*p.rear_axle_to_center
    y = np.empty((*a.shape,5))
    y[...,:2], y[...,2] = x[...,:2]+delta, a
    y[...,3], y[...,4] = 2*p.half_length, 2*p.half_width
    if y.shape[1] != 40:
        raise ValueError("expected 40 tracked future states")
    return y


def box(corners):
    # Ordered perimeter, either orientation. Axis order does not affect SAT.
    xy = np.asarray(corners, dtype=float)[:4,:2]
    a, b = xy[1]-xy[0], xy[2]-xy[1]
    return [*xy.mean(axis=0), np.arctan2(a[1],a[0]), np.linalg.norm(a), np.linalg.norm(b)]


def actors_for_pilots(obs):
    from nuplan.common.actor_state.tracked_objects_types import AGENT_TYPES
    data = {}
    for t in range(1,41):
        frame = obs[t]
        for uid in frame.tokens:
            if uid in obs.collided_track_ids or obs.red_light_token in uid:
                continue
            if obs.unique_objects[uid].tracked_object_type not in AGENT_TYPES:
                continue
            if uid not in data:
                data[uid] = np.full((40,5),np.nan)
            data[uid][t-1] = box(frame[uid].exterior.coords)
    return data


def fault_times(q):
    """Read-only transcription of PDMScorer._calculate_no_at_fault_collision.
    Include t=0 for the per-proposal exclusion state. Record future IDs at t-1.
    All classes count for secondary faults. Primary pilot targets are agents only.
    """
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import (
        get_collision_type, EgoAreaIndex, CollisionType)
    obs = q._observation
    blocked = [set(obs.collided_track_ids) for _ in range(q._num_proposals)]
    faults = [[] for _ in blocked]
    for ti in range(41):
        polys = q._ego_polygons[:,ti]
        frame = obs[ti]
        hits = frame.query(polys,predicate="intersects")
        if not len(hits):
            continue
        for i, j in zip(*hits):
            uid = frame.tokens[j]
            if not i or obs.red_light_token in uid or uid in blocked[i]:
                continue
            invalid = (q._ego_areas[i,ti,EgoAreaIndex.MULTIPLE_LANES] or
                       q._ego_areas[i,ti,EgoAreaIndex.NON_DRIVABLE_AREA])
            typ = get_collision_type(q._states[i,ti],polys[i],obs.unique_objects[uid],frame[uid])
            if (typ in (CollisionType.ACTIVE_FRONT_COLLISION,CollisionType.STOPPED_TRACK_COLLISION)
                or (invalid and typ == CollisionType.ACTIVE_LATERAL_COLLISION)):
                if ti:
                    faults[i].append((uid, int(ti-1)))
            else:
                blocked[i].add(uid)
    return faults[1:]


def pilot(row, plans, top):
    import sim32
    scores = sim32.score((row,plans))
    q = sim32.replay.tr.scorer
    boxes = tracked_boxes(q)
    actors = actors_for_pilots(q._observation)
    faults = fault_times(q)
    events = [select_event(boxes[int(i)],actors,faults[int(i)]) for i in top]
    # Send only the two relevant actor traces back to the generation job.
    subset = {e.actor_id:actors[e.actor_id] for e in events if e is not None}
    return events, subset, scores, float(q._states[1,0,2])


def leaves(row, plans, events, subset):
    import sim32
    scores = sim32.score((row,plans.reshape(-1,8,3)))
    q = sim32.replay.tr.scorer
    tracked = tracked_boxes(q)
    speed = np.linalg.norm(q._states[1:,1:,3:5],axis=-1)
    faults = fault_times(q)
    rows = []
    for i in range(4*len(ARMS)):
        event = events[(i%4)//2]
        sl = slice(2*i,2*i+2)
        metrics = pair_metrics(event,subset,tracked[sl],scores[sl],faults[sl],speed=speed[sl])
        rows.append(metrics)
    return scores.reshape(len(ARMS),4,2,-1), tracked.reshape(len(ARMS),4,2,40,5), rows
