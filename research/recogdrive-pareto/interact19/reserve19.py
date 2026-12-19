"""Recover the previous useful initializations. Add cruise-bounded, actor-conditioned timing."""

from study19 import *
from gap19 import directed
from st19 import clock, project, T


def warm(x, r):
    # Reproduce only the old stay, switch and identified-gap proposals. No via-point excursions.
    s = clocks(x, r)
    t = np.arange(1, 9) * 0.5
    v = x.speed * np.sin(r.phi)
    q = []
    if len(s):
        lat = r.d0 * (1 - planner.blend(t / 3)) + 3 * v * planner.slope(t / 3)
        q.append(np.broadcast_to(lat, s.shape))
        for k, d in r.adj.items():
            w = np.interp(s, d.ts, d.dist)
            for end in [2.7, 3.35, 4.0]:
                for delta in [0.0, -0.44]:
                    b0 = planner.blend(t / end)
                    q.append(
                        (w + delta * d.side) * b0 + r.d0 * (1 - b0) + end * v * planner.slope(t / end)
                    )
    pg, _ = directed(x, r)
    if not q:
        return pg
    return np.concatenate([make(x, r, np.tile(s, (len(q), 1)), np.vstack(q)), pg])


def preserve(x, r, live, lead):
    # Compute independent time intervals with no extra forward speed available.
    a = live[lead]
    pos, vs = project(a)
    v = x.speed * np.cos(r.phi)
    vd = x.speed * np.sin(r.phi)
    a0 = float(np.clip(x.c.ego_state.dynamic_car_state.rear_axle_acceleration_2d.x, -3, 2.5))
    front = x.car.front_length
    back = x.car.rear_length
    barrier = pos - a.half[0] - front
    out = []
    md = []
    for k, d in r.adj.items():
        if r.m.btypes.get(d.fid) != 0:
            continue
        cars = sorted([(tag, car) for tag, car in live.items() if car.k == k], key=lambda a: a[1].s[-1])
        for cut in range(len(cars) + 1):
            rear = cars[:cut]
            ahead = cars[cut:]
            for enter, final in [(0.0, 2.6), (0.0, 3.0), (0.0, 3.45), (0.45, 3.65), (0.85, 3.85)]:
                land = final - enter
                # Occupancy of both lanes overlaps. Never solve a gap by swapping its boundary vehicles.
                same = T <= enter + land * 0.69
                across = T >= enter + land * 0.22
                lo = T * 0.0
                hi = np.minimum(T * v, r.limit - 1.0)
                hi[same] = np.minimum(hi[same], barrier[same] - 0.5)
                for token, u in rear:
                    su, vu = project(u)
                    lo[across] = np.maximum(lo[across], su[across] + back + u.half[0] + 0.85)
                for token, u in ahead:
                    su, vu = project(u)
                    hi[across] = np.minimum(hi[across], su[across] - front - u.half[0] - 0.85)
                if (lo > hi).any():
                    continue
                # Place the switch just beyond first contact with the leader's projected footprint.
                for goal in (hi[-1], barrier[-1] + 0.45):
                    if goal > hi[-1] + 0.001 or goal < lo[-1] or goal < 0.4:
                        continue
                    s = clock(
                        v, min(a0, 0.5), goal, min(v, max(0.2, 0.5 * goal - v)), np.full(16, v), lo, hi
                    )
                    if s is None:
                        continue
                    t = planner.T
                    for off in (0.0, -0.27, 0.18):
                        target = np.interp(s, d.ts, d.dist) + d.side * off
                        blend = planner.blend((t - enter) / land)
                        lat = (
                            target * blend
                            + r.d0 * (1 - planner.blend(t / final))
                            + final * vd * planner.slope(t / final)
                        )
                        out.append((s, lat))
                        md.append(
                            dict(
                                k=k,
                                kind="cruise",
                                front=[a for a, u in ahead],
                                rear=[a for a, u in rear],
                            )
                        )
    if not out:
        return np.empty((0, 8, 3), "f"), []
    ss, ds = zip(*out)
    return make(x, r, np.stack(ss), np.stack(ds)), md


def mark(x, r, items, source):
    if not items:
        return
    t = np.arange(41) * 0.1
    free = x.speed * np.cos(r.phi) * t
    for a in items:
        a["origin"] = source
        states = np.stack([a["z"][:, :2], a["pl"][:, :2]])
        progress = sh.line_locate_point(r.line, sh.points(states)) - r.start
        a["excess"] = float(np.max(progress - free[None]))
        a["meters"] = float(progress[:, -1].min())


def countset(items, live, cruise):
    f = facts(items, live)
    # A stronger subset. In nominal motion a collision already exists and neither tracked
    # nor planned displacement may exceed cruise by more than the tolerance, at ANY step.
    follows = [q for q in items if q["action"] == "follow"]
    changes = [q for q in items if q["action"] != "follow" and q["conflict"]]
    gentle = [q for q in changes if q["excess"] <= 0.50 and cruise]
    f.update(
        nominal=bool(cruise and f["choice"]),
        paced=bool(follows and gentle),
        full_paced=bool(follows and any(q["action"] == "pass" for q in gentle)),
        paced_traffic=bool(
            follows and any(any(live[t].move > 4 for t, d in q["order"]) for q in gentle)
        ),
    )
    return f


def complete(i, compare=False):
    x = scene(i)
    r = corridor(x)
    record = dict(row=i, token=x.r["token"], log=x.r["log"], active=False)
    if not r or not r.adj or x.speed < 4 or r.limit < 3 * x.speed + 2:
        return record
    tr = tracks(x)
    live = neighbors(x, r, tr)
    targets = need(x, r, live)
    if not targets:
        return record
    lead = targets[0]
    x.official(original(x))
    obstacles(x)
    ctx = reasons(x)
    cruise = cruise_conflict(x, r, lead)
    why = Counter()
    pa = warm(x, r)
    pb, mb = build(x, r, live, lead)
    pc, mc = preserve(x, r, live, lead) if cruise else (np.empty((0, 8, 3), "f"), [])
    ls = [len(pa), len(pb), len(pc)]
    ps = np.concatenate([pa, pb, pc])
    good = audit(x, r, ctx, ps, why) if len(ps) else []
    parts = []
    lo = 0
    for n, meta, source in zip(ls, (None, mb, mc), ("legacy", "time", "cruise")):
        batch = [d.copy() for d in good if lo <= d["q"] < lo + n]
        for d in batch:
            d["q"] -= lo
        hit = attest(x, r, live, lead, batch, meta)
        mark(x, r, hit, source)
        parts.append(hit)
        lo += n
    first, second, third = parts
    merged = first + second + third
    ms = lambda z: countset(z, live, cruise)
    if compare:
        prev, nold = carried(i, x, r, ctx, live, lead)
        mark(x, r, prev, "legacy")
        record.update(
            prior_reproduced=ms(prev) == ms(first), prior_count=len(prev), warm_count=len(first)
        )
    labels = witness(x, r, lead, live, merged)
    for item, link in zip(labels, merged):
        item.update(source=link["origin"], ahead_of_cruise_m=link["excess"], s4=link["meters"])
        item["evidence"] = (
            "following"
            if link["action"] == "follow"
            else (
                "cruise_and_matched"
                if link["conflict"] and cruise and link["excess"] <= 0.5
                else "matched_only"
                if link["conflict"]
                else "ordering_only"
            )
        )
    record.update(
        active=True,
        actor=lead,
        moving=bool(live[lead].move > 4),
        cruise=cruise,
        budget=ls,
        verified=len(good),
        why=why,
        old=ms(first),
        time=ms(second),
        joint=ms(first + second),
        all=ms(merged),
        labels=labels,
    )
    return record


def replay_hold(i):
    # The legacy and time-corridor results are frozen. Restore their exact accepted proposals,
    # replay their motion, and solve only the additional cruise-constrained branch.
    a = json.loads(gzip.decompress(report.read(DIR / "validation" / (str(i) + ".json.gz"))))
    assert a["row"] == i and a["token"] == old.rows[i]["token"]
    if not a["active"]:
        return a
    x = scene(i)
    r = corridor(x)
    live = neighbors(x, r, tracks(x))
    lead = need(x, r, live)[0]
    x.official(original(x))
    obstacles(x)
    ctx = reasons(x)
    cruise = cruise_conflict(x, r, lead)
    assert cruise == a["cruise"] and lead == a["actor"]
    prev = json.loads(
        gzip.decompress(report.read(PREV / "expansion/data" / f"{i // 512:04d}" / (str(i) + ".json.gz")))
    )
    assert prev["token"] == a["token"]
    refs = [dict(prev["labels"][d["index"]], **d) for d in a["refs"]]
    for l in refs:
        l["branch"] = None
    why = Counter(a["why"])
    groups = []
    labels = []
    for rows, name, key in [(refs, "legacy", "old"), (a["labels"], "time", "new")]:
        items = []
        if rows:
            p = np.array([d["plan"] for d in rows], "f")
            for l, z, pl in zip(rows, sim(x.c, p), plan_dynamics(x, p)):
                items.append(
                    dict(
                        lead=lead,
                        mode=l["mode"],
                        action=l["action"],
                        conflict=l["counterfactual"],
                        order=l["order"],
                        z=z,
                        pl=pl,
                    )
                )
        assert facts(items, live) == a[key]
        mark(x, r, items, name)
        groups.append(items)
        for l in rows:
            labels.append(
                {
                    k: l[k]
                    for k in (
                        "plan",
                        "raw",
                        "met",
                        "gap",
                        "action",
                        "mode",
                        "order",
                        "counterfactual",
                        "branch",
                        "grade",
                    )
                }
            )
            labels[-1].update(
                lead=lead,
                lane=int(l.get("other") or l["lane"]),
                error=l.get("error", prev.get("err", 0.0)),
            )
    first, second = groups
    assert facts(first + second, live) == a["union"]
    pc, mc = preserve(x, r, live, lead) if cruise else ([], [])
    checked = audit(x, r, ctx, pc, why) if len(pc) else []
    third = attest(x, r, live, lead, checked, mc)
    mark(x, r, third, "cruise")
    labels.extend(witness(x, r, lead, live, third))
    merged = first + second + third
    for l, q in zip(labels, merged):
        l.update(source=q["origin"], ahead_of_cruise_m=q["excess"], s4=q["meters"])
        l["evidence"] = (
            "following"
            if q["action"] == "follow"
            else (
                "cruise_and_matched"
                if q["conflict"] and cruise and q["excess"] <= 0.5
                else "matched_only"
                if q["conflict"]
                else "ordering_only"
            )
        )
    ms = lambda z: countset(z, live, cruise)
    return dict(
        row=i,
        token=x.r["token"],
        log=x.r["log"],
        active=True,
        actor=lead,
        moving=bool(live[lead].move > 4),
        cruise=cruise,
        prior_reproduced=True,
        cached=True,
        budget=[len(warm(x, r)), a["candidates"], len(pc)],
        verified=a["verified"] + len(checked) + len(first),
        why=why,
        old=ms(first),
        time=ms(second),
        joint=ms(first + second),
        all=ms(merged),
        labels=labels,
    )


def trial(i):
    if sys.argv[2] == "hold" and (DIR / "validation" / (str(i) + ".json.gz")).is_file():
        return replay_hold(i)
    return complete(i, True)


if __name__ == "__main__":
    group, split, n = sys.argv[1:4]
    folder = DIR / group
    folder.mkdir(exist_ok=True)
    jobs = [i for i in selected(split) if not (folder / (str(i) + ".json.gz")).exists()]
    print("batch", len(jobs), time.ctime(), flush=True)
    load19()
    with mp.get_context("fork").Pool(int(n), initializer=init) as pool:
        for j, d in enumerate(pool.imap_unordered(trial, jobs)):
            write(d, folder)
            if j % 10 == 0:
                print(j, time.ctime(), flush=True)
