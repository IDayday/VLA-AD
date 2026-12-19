"""Compare plans and tracker output against the same actor, using whole-box ordering."""

from branches19 import *
from interactions19 import track_events


def audit(x, r, ctx, p, why):
    idx = np.flatnonzero(valid(x, p))
    why["invalid"] += len(p) - len(idx)
    if not len(idx):
        return []
    p = p[idx]
    z, raw, met = x.batch(p)
    pl = plan_dynamics(x, p)
    mask, _, gap = screen(x, p, z, raw)
    for bit, key in zip((1, 2, 4, 8, 16, 32), ("safety", "ttc", "dynamics", "tracking", "road", "gap")):
        why[key] += int(((mask & bit) != 0).sum())
    good = np.flatnonzero(mask == 0)
    if not len(good):
        return []
    ea = evaluate_rules(x.c, z[good])
    eb = evaluate_rules(x.c, pl[good])
    a = []
    for l, j in enumerate(good):
        sig = signature(r, z[j])
        plan = signature(r, pl[j])
        if sig is None or sig[0] not in ("stay", "change") or sig != plan:
            why["miss"] += 1
            continue
        if any(vv[q][l] for vv in (ea, eb) for q in ("offroute", "overspeed", "rear_risk")):
            why["traffic"] += 1
            continue
        why0 = validate(x, r, ctx, z[j], sig) or validate(x, r, ctx, pl[j], sig)
        if why0:
            why[why0] += 1
            continue
        a.append(
            dict(
                q=int(idx[j]),
                z=z[j],
                pl=pl[j],
                p=p[j],
                met=met[j],
                raw=raw[j],
                gap=float(gap[j].min()),
                k=sig[1],
                mode=family(sig, r),
            )
        )
    return a


def ordered(s, r, live, x, k, margin=0.4):
    if k == r.j:
        return ()
    # Begin the test on first body contact with the destination lane.
    poly = r.m.poly[k]
    swept = body_sweeps(x.c, s[None])[0]
    q = np.flatnonzero(sh.intersects(swept, poly))
    if not len(q):
        return None
    start = int(q[0])
    if len(q) != 40 - start:
        return None
    station = sh.line_locate_point(r.line, sh.points(s[:, :2])) - r.start
    seq = []
    for tag, a in live.items():
        if a.k != k:
            continue
        lo = station - a.s - x.car.rear_length - a.half
        hi = a.s - station - x.car.front_length - a.half
        if min(lo[start:]) >= margin:
            seq.append((tag, "ahead"))
        elif min(hi[start:]) >= margin:
            seq.append((tag, "behind"))
        else:
            return None
    return tuple(sorted(seq))


def attest(x, r, live, lead, candidates, meta=None):
    if not candidates:
        return []
    z = np.stack([q["z"] for q in candidates])
    p = np.stack([q["pl"] for q in candidates])
    marks = track_events(x, r, z, p)
    out = []
    for d, ev in zip(candidates, marks):
        k = d["k"]
        action = None
        if k == r.j:
            if lead in ev["behind_lead"]:
                action = "follow"
        else:
            if lead in ev["pass_lead"] or lead in ev["pass_parked"]:
                action = "pass"
            elif lead in ev["blocks"]:
                action = "divert"
        if action is None:
            continue
        a = ordered(d["z"], r, live, x, k)
        b0 = ordered(d["pl"], r, live, x, k)
        if a is None or a != b0:
            continue
        if meta is not None:
            m = meta[d["q"]]
            if (m["k"] if m["k"] is not None else r.j) != k:
                continue
            if m["kind"] in ("follow", "pass") and m["kind"] != action:
                continue
            if k != r.j and (
                set(m["rear"]) != {tag for tag, direction in a if direction == "ahead"}
                or set(m["front"]) != {tag for tag, direction in a if direction == "behind"}
            ):
                continue
            d["requested"] = m["kind"]
        d["lead"] = lead
        d["action"] = action
        d["order"] = a
        d["conflict"] = lead in ev["blocks"]
        out.append(d)
    return out


def witness(x, r, lead, live, items):
    out = []
    if items:
        checks = dict(
            plan=np.stack([d["p"] for d in items]),
            z=np.stack([d["z"] for d in items]),
            met=np.stack([d["met"] for d in items]),
        )
        err = independent(x, checks, list(range(len(items))))
        assert err <= 1e-6
        for d in items:
            assert d["gap"] >= 0.1 and all(d["raw"][k] == 1.0 for k in (0, 1, 2, 3, 5))
            out.append(
                dict(
                    plan=d["p"].tolist(),
                    raw=d["raw"].tolist(),
                    met=d["met"].tolist(),
                    gap=d["gap"],
                    lead=lead,
                    action=d["action"],
                    mode=d["mode"],
                    order=d["order"],
                    counterfactual=d["conflict"],
                    branch=d.get("requested"),
                    error=err,
                    grade="conditional" if d["k"] != r.j else "strict",
                    lane=int(r.m.info[d["k"], 0]),
                )
            )
    return out


def facts(items, live):
    has = lambda action: any(u["action"] == action for u in items)
    behind = has("follow")
    passing = has("pass")
    shift = has("divert")
    ways = {u["mode"] for u in items if u["action"] == "pass"}
    orders = defaultdict(set)
    for u in items:
        for token, opt in u["order"]:
            if live[token].move > 4:
                orders[token].add(opt)
    clash = [u for u in items if u["action"] != "follow" and u["conflict"]]
    mobile = lambda u: [
        v
        for token, v in u["order"]
        if live[token].move > 4 and abs(live[token].s[-1] - live[u["lead"]].s[-1]) < 35
    ]
    return dict(
        choice=behind and bool(clash),
        traffic_choice=behind and any(mobile(u) for u in clash),
        bounded=behind and any(len(set(mobile(u))) == 2 for u in clash),
        follow=behind,
        passed=passing,
        both=behind and passing,
        blocked=behind and any(u["action"] == "pass" and u["conflict"] for u in items),
        follow_or_shift=behind and (passing or shift),
        two_sides=len(ways) > 1,
        gap_pair=any(len(v) == 2 for v in orders.values()),
    )


def carried(i, x, r, ctx, live, lead):
    f = PREV / "expansion/data" / f"{i // 512:04d}" / (str(i) + ".json.gz")
    d = json.loads(gzip.decompress(report.read(f)))
    assert d["token"] == x.r["token"]
    indices = [
        j for j, u in enumerate(d["labels"]) if u["mode"] == "stay" or u["mode"].startswith("change")
    ]
    labels = [d["labels"][j] for j in indices]
    if not labels:
        return [], 0
    p = np.array([v["plan"] for v in labels], "f")
    accepted = attest(x, r, live, lead, audit(x, r, ctx, p, Counter()))
    for item in accepted:
        item["prior_index"] = indices[item["q"]]
    return accepted, len(labels)


def cruise_conflict(x, r, lead):
    """Test for a swept collision on the original lane without any acceleration."""
    t = np.arange(41) * 0.1
    s = r.start + t * x.speed * np.cos(r.phi)
    # Keep only complete 100 ms intervals with map support.
    n = np.flatnonzero(s <= r.start + r.limit - 0.05)
    if len(n) < 7:
        return False
    sample = np.zeros((1, 41, 3))
    sample[0, :, :2] = sh.get_coordinates(sh.line_interpolate_point(r.line, s))
    sample[0, 0, :] = x.o[:3]
    # Replay the same centering geometry as the fixed-schedule ablation, truncating at the lane end.
    phi = 1 - planner.blend(t / 2.0)
    d = r.d0 * phi + 2 * x.speed * np.sin(r.phi) * planner.slope(t / 2.0)
    u = r.curve(s[n], 1)
    h = np.arctan2(u[:, 1], u[:, 0])
    sample[0, n, :2] = r.curve(s[n]) + d[n, None] * np.stack([-np.sin(h), np.cos(h)], -1)
    sample[0, n, 2] = h + phi[n] * r.phi
    sample[0, 0] = x.o[:3]
    sweeps = body_sweeps(x.c, sample)[0]
    for j in range(5, n[-1]):
        if len(x.objects[j]):
            ids = x.objects[j].query(sweeps[j], predicate="intersects")
            if any(x.actors[j][k] == lead for k in ids):
                return True
    return False
