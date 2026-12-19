"""Separate audit of transverse conflicts. Never call a hold an executed second crossing."""

from study19 import *
from st19 import clock, T


def contact_interval(t, point):
    # Swept oriented vehicle boxes over [i/10,(i+1)/10], including a 1.25 m conflict disk.
    u = np.stack([np.cos(t[:, 3]), np.sin(t[:, 3])], axis=-1) * (0.5 * t[:, 4:5])
    v = np.stack([-np.sin(t[:, 3]), np.cos(t[:, 3])], axis=-1) * (0.5 * t[:, 5:6])
    corners = np.stack([u + v, u - v, -u - v, -u + v], axis=1) + t[:, None, 1:3]
    sweeps = sh.convex_hull(sh.multipoints(np.concatenate([corners[:-1], corners[1:]], axis=1)))
    hits = np.flatnonzero(sh.distance(sweeps, point) <= 1.25)
    if not len(hits) or hits[-1] - hits[0] + 1 != len(hits):
        return
    if hits[0] == 0 or hits[-1] == 39:
        return
    return int(hits[0]), int(hits[-1] + 1)


def event_label(x, line, s, point, window, z):
    # A stable passage must clear the same conflict disk, with a 0.3 s guard.
    hits = np.flatnonzero(sh.distance(body_sweeps(x.c, z[None])[0], point) <= 1.25)
    stations = sh.line_locate_point(line, sh.points(z[:, :2]))
    if max(sh.distance(line, sh.points(z[:, :2]))) > 1.35 or min(np.diff(stations)) < -0.05:
        return
    if stations[0] + x.car.front_length >= s - 1.25:
        return
    if not len(hits):
        if max(stations) + x.car.front_length < s - 1.25:
            return "upstream"
        return
    if hits[-1] - hits[0] + 1 != len(hits) or min(stations[-2:]) - x.car.rear_length < s + 1.25:
        return
    if hits[-1] + 1 + 3 <= window[0]:
        return "first"
    if hits[0] >= window[1] + 3:
        return "second"


def requests(x, r, d, window):
    v = x.speed * np.cos(r.phi)
    a = float(np.clip(x.c.ego_state.dynamic_car_state.rear_axle_acceleration_2d.x, -3, 2.5))
    pre = d - 1.5 - x.car.front_length
    post = d + 1.5 + x.car.rear_length
    if pre <= 0 or v < 0.12:
        return
    for order in ["upstream", "first", "second"]:
        lo = T * 0
        hi = lo + min(r.limit - 0.5, 4 * v + 30)
        if order == "upstream":
            hi[:] = np.minimum(hi, pre)
        if order == "first":
            deadline = np.floor((window[0] * 0.1 - 0.3) * 4) * 0.25
            if deadline <= 0:
                continue
            lo[T >= deadline] = post
        if order == "second":
            hi[T <= np.ceil((window[1] * 0.1 + 0.3) * 4) * 0.25] = pre
            lo[-1] = post
        for extra in [1.0, 3.0, 6.0]:
            end = pre - extra if order == "upstream" else max(post + extra, 4 * v)
            end = min(hi[-1], end)
            for ve in [max(0.2, end * 0.5 - v), 0.15 if order == "upstream" else v + 4]:
                p = clock(v, a, end, ve, np.full(16, 24.7), lo, hi)
                if p is not None:
                    yield p, order


def crossing(i):
    x = scene(i)
    line = x.c.centerline.linestring
    tracking = tracks(x)
    ev = cross_events(x, tracking)
    out = dict(row=i, window_count=0, meetings=[], found=len(ev))
    if not ev:
        return out
    obstacles(x)
    x.official(original(x))
    ctx = rel.annot(x, reasons(x))
    start = line.project(sh.Point(x.o[:2]))
    end = min(start + 105.0, line.length)
    if rel.early_filter(x, ctx) or end < start + 5:
        return out
    ts = np.arange(max(0.0, start - 3), end, 0.15)
    xy = sh.get_coordinates(sh.line_interpolate_point(line, ts))
    spline = CubicSpline(ts, gaussian_filter1d(xy, 1.5, axis=0), axis=0)
    u = spline(start, 1)
    h = np.arctan2(u[1], u[0])
    phi = wrap(x.o[2] - h)
    if abs(phi) > 0.45:
        return out
    r = NS(curve=spline, start=start, limit=ts[-1] - start, phi=phi)
    t = np.arange(1, 9) * 0.5
    lat = (x.o[:2] - spline(start)) @ np.array([-np.sin(h), np.cos(h)])
    ds = lat * (1 - planner.blend(t / 2.7)) + x.speed * np.sin(phi) * 2.7 * planner.slope(t / 2.7)
    for token, d, j, _ in ev:
        point = line.interpolate(start + d)
        win = contact_interval(tracking[token], point)
        if win is None:
            continue
        out["window_count"] += 1
        jobs = list(requests(x, r, d, win))
        detail = dict(
            actor=token, window=win, proposed=Counter(k for s, k in jobs), accepted=[], stats=Counter()
        )
        out["meetings"].append(detail)
        if not jobs:
            continue
        p = make(x, r, np.stack([s for s, k in jobs]), ds[None])
        ok = np.flatnonzero(valid(x, p))
        stats = detail["stats"]
        if not len(ok):
            continue
        good, _ = rel.run_checks(x, ctx, p[ok], np.zeros(len(ok)), ok, stats)
        if not good:
            continue
        refs = plan_dynamics(x, np.stack([v["plan"] for v in good]))
        for q, plan in zip(good, refs):
            a = event_label(x, line, start + d, point, win, plan)
            b0 = event_label(x, line, start + d, point, win, q["z"])
            if not a or a != b0 or a != jobs[q["origin"]][1]:
                continue
            err = independent(x, dict(plan=q["plan"][None], z=q["z"][None], met=q["met"][None]), [0])
            assert err <= 1e-6 and q["gap"] >= 0.1 and all(q["raw"][l] == 1 for l in [0, 1, 2, 3, 5])
            detail["accepted"].append(
                dict(action=a, plan=q["plan"].tolist(), grade=q["grade"], gap=q["gap"], error=err)
            )
    return out


if __name__ == "__main__":
    load19()
    init()
    folder = DIR / "junction"
    folder.mkdir(exist_ok=True)
    for record in map(json.loads, open(DIR / "actors.jsonl")):
        if record["cross"]:
            res = crossing(record["row"])
            write(res, folder)
            for d in res["meetings"]:
                print(d["proposed"], d["stats"], Counter(v["action"] for v in d["accepted"]))
