"""Require an actor-specific need. Generate follow, pass, or take a real gap, without free excursions."""

from traffic19 import *
from st19 import clock, project, T


def need(x, r, live):
    # A nominal lane follower at current speed would compress the leader clearance.
    # Evaluate only the first such vehicle and retain its ID for the entire encounter.
    targets = []
    for kind, tag in relevant(x, r, live):
        if kind != "lead":
            continue
        a = live[tag]
        gap = a.s - a.half - x.car.front_length
        forward = x.speed * np.cos(r.phi) * np.arange(41) * 0.1
        if min(gap[1:] - forward[1:]) > max(2.0, 0.8 * x.speed):
            continue
        targets.append(tag)
    return targets


def spaces(x, r, live, leader):
    v0 = max(0.05, x.speed * np.cos(r.phi))
    a0 = float(np.clip(x.c.ego_state.dynamic_car_state.rear_axle_acceleration_2d.x, -3, 2.5))
    start = live[leader]
    pos, vs = project(start)
    front = x.car.front_length
    back = x.car.rear_length
    gap = pos - front - start.half[0]
    vlim = hp.map_edges(r.m.name)[0]
    # Choosing to follow is tied to the same vehicle, with a physical terminal gap.
    for headway in (0.65, 1.3, 2.1):
        b = np.minimum(gap - 0.75, r.limit - 1.0)
        lower = T * 0
        lower[-1] = max(0.0, gap[-1] - min(22.0, max(11.0, v0 * 2.4)))
        target = gap[-1] - headway * vs[-1] - 2.2
        s = clock(v0, a0, max(0.5, target), vs[-1], np.full(16, 24.7), lower, b, (gap - 0.5, vs))
        if s is not None:
            yield s, None, 0.0, 3.0, 0.0, "follow", (), ()
    for k, d in r.adj.items():
        if r.m.btypes.get(d.fid) != 0:
            continue
        limit = vlim.get(d.id, np.nan)
        if not np.isfinite(limit):
            pr = lookup().get(r.m.name, {}).get(str(d.id))
            if not pr or pr["distance"] > 3.25:
                continue
            limit = pr["cap"]
        # A free interval has a persistent rear/front boundary. No token replacement when traffic reorders.
        cars = sorted([(tag, car) for tag, car in live.items() if car.k == k], key=lambda p: p[1].s[-1])
        for cut in range(len(cars) + 1):
            behind = cars[:cut]
            ahead = cars[cut:]
            if behind and behind[-1][1].s[-1] > min(r.limit, 4 * v0 + 27):
                continue
            if ahead and ahead[0][1].s[-1] < max(4.0, 1.6 * v0):
                continue
            for onset, dur in [(0.0, 2.65), (0.0, 3.1), (0.0, 3.65), (0.52, 3.0), (1.15, 2.65)]:
                # Two overlapping body corridors. Explicitly bind order from the first lateral occupation.
                start_t = onset + 0.23 * dur
                leave_t = onset + 0.74 * dur
                across = T >= start_t
                remain = T <= leave_t
                lo = np.zeros(16)
                hi = np.full(16, r.limit - 0.75)
                cap = np.where(T >= onset + 0.4 * dur, min(24.8, limit + 0.05), 24.8)
                hf = np.full(16, np.inf)
                hr = np.full(16, -np.inf)
                vf = np.zeros(16)
                vr = np.zeros(16)
                hi[remain] = np.minimum(hi[remain], gap[remain] - 0.35)
                hf[remain] = gap[remain] - 0.1
                vf[remain] = vs[remain]
                for token, other in ahead:
                    st, vel = project(other)
                    upper = st - front - other.half[0] - 1.0
                    hit = across & (upper < hf)
                    hi[hit] = np.minimum(hi[hit], upper[hit])
                    hf[hit] = upper[hit]
                    vf[hit] = vel[hit]
                for token, other in behind:
                    st, vel = project(other)
                    lower = st + back + other.half[0] + 1.0
                    hit = across & (lower > hr)
                    lo[hit] = np.maximum(lo[hit], lower[hit])
                    hr[hit] = lower[hit]
                    vr[hit] = vel[hit]
                # Distinguish a complete pass from a justified lane transfer which is still behind.
                bound = pos + back + start.half[0] + 0.8
                for branch in ("pass", "transfer"):
                    if branch == "transfer" and gap[-1] > min(4 * v0 + 20, r.limit):
                        continue
                    low = lo.copy()
                    if branch == "pass":
                        low[-2:] = np.maximum(low[-2:], bound[-2:] - 0.55)
                        # Require completion shortly before the last sample, even between knots.
                        low[-2] = max(low[-2], bound[-2] - 0.55 + 0.05 * max(0, v0 - vs[-2]))
                    else:
                        low[-1] = max(low[-1], gap[-1] + 0.65)
                    if np.any(low > hi):
                        continue
                    for pad in [0, 1, 2]:
                        if branch == "pass":
                            aim = bound[-1] + [2.0, 5.0, 8.0][pad]
                        else:
                            aim = gap[-1] + [1.35, 4.0, 7.0][pad]
                        aim = np.clip(aim, low[-1], hi[-1])
                        v1 = max(0.3, aim * 0.5 - v0)
                        end_speed = min(
                            cap[-1] - 0.22, v1 if pad != 1 else 0.67 * v1 + 0.33 * (vs[-1] + 2.5)
                        )
                        # Original-lane lead must be cleared laterally before closing on it.
                        af = hf.copy()
                        af[T < start_t] = np.inf
                        if not ahead:
                            af[:] = np.inf
                        s = clock(v0, a0, aim, end_speed, cap, low, hi, (af, vf), (hr, vr), delay=0.0)
                        if s is None:
                            continue
                        for off in (0.0, -0.38):
                            yield (
                                s,
                                k,
                                onset,
                                dur,
                                off,
                                branch,
                                tuple(t for t, _ in behind),
                                tuple(t for t, _ in ahead),
                            )


def build(x, r, live, leader):
    ss = []
    ds = []
    meta = []
    for s, k, delay, dur, off, key, rear, front in spaces(x, r, live, leader):
        t = planner.T
        vd = x.speed * np.sin(r.phi)
        u = planner.blend((t - delay) / dur)
        shift = 0 if k is None else np.interp(s, r.adj[k].ts, r.adj[k].dist) + r.adj[k].side * off
        lat = r.d0 * (1 - planner.blend(t / 2.7)) + 2.7 * vd * planner.slope(t / 2.7) + shift * u
        ss.append(s)
        ds.append(lat)
        meta.append(
            dict(leader=leader, kind=key, k=k, front=front, rear=rear, onset=delay, duration=dur)
        )
    if not ss:
        return np.empty((0, 8, 3), "f"), []
    return make(x, r, np.stack(ss), np.stack(ds)), meta
