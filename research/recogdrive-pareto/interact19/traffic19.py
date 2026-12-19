"""Mining driving decisions using only map, actor tracks and initial state (no proposal scores)."""

from pathlib import Path
import sys

DIR = Path(__file__).resolve().parent
PREV = DIR.parent / "behavior19"
sys.path.insert(0, str(PREV))
from planner19 import *
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from collections import defaultdict


def tracks(x):
    # Track identity is never inferred across gaps. Retain box dimensions and actual headings.
    a = defaultdict(list)
    for t, frame in enumerate(x.c.observation.detections_tracks[:41]):
        for v0 in frame.tracked_objects.tracked_objects:
            if v0.tracked_object_type != TrackedObjectType.VEHICLE or not v0.metadata.track_token:
                continue
            c = v0.center
            if (c.x - x.o[0]) ** 2 + (c.y - x.o[1]) ** 2 < 100**2:
                a[v0.metadata.track_token].append([t, c.x, c.y, c.heading, v0.box.length, v0.box.width])
    return {
        tag: np.array(rows, float)
        for tag, rows in a.items()
        if len(rows) == 41 and [r[0] for r in rows] == list(range(41))
    }


def neighbors(x, r, track):
    live = {}
    for tag, t in track.items():
        if np.linalg.norm(x.o[:2] - t[0, 1:3]) > 65:
            continue
        lane = g.lanes.lookup(r.m, t[:, 1:3], False)
        k = int(lane[0])
        if k not in (r.j, *r.adj) or not (lane == k).all():
            continue
        ss = sh.line_locate_point(r.line, sh.points(t[:, 1:3]))
        if ss.min() < 0.25 or ss.max() > r.line.length - 0.25:
            continue
        der = r.curve(ss, 1)
        ang = np.arctan2(der[:, 1], der[:, 0])
        if (np.cos(t[:, 3] - ang) < 0.90).any():
            continue
        live[tag] = NS(s=ss - r.start, k=k, half=t[:, 4] * 0.5, dim=t, move=ss[-1] - ss[0])
    return live


def relevant(x, r, live):
    out = []
    v0 = x.speed
    for tag, u in live.items():
        if u.k == r.j:
            if u.s[0] <= x.car.front_length + u.half[0] or u.s[0] > max(18.0, 4 * v0 + 13):
                continue
            if u.s[-1] > min(r.limit - 1.0, 4 * v0 + 19.0):
                continue
            # Confirm the first obstacle in this lane, not an arbitrary vehicle beyond it.
            if any(v.k == r.j and 0 < v.s[0] < u.s[0] for v in live.values()):
                continue
            out.append(("lead", tag))
        elif (
            4 * v0 - 17.0 < u.s[-1] < min(4 * v0 + 17.0, r.limit - 2.0)
            and u.s[-1] > max(5.0, v0 * 1.45)
            and u.move > 4.0
        ):
            out.append(("adj", tag))
    return out


def cross_events(x, track):
    # A physical crossing point of two distinct directions, not a close parallel approach.
    line = x.c.centerline.linestring
    u0 = sh.line_locate_point(line, sh.Point(x.o[:2]))
    if sh.distance(line, sh.Point(x.o[:2])) > 1.25:
        return []
    out = []
    for tag, t in track.items():
        if np.linalg.norm(t[0, 1:3] - t[-1, 1:3]) < 6:
            continue
        a = sh.LineString(t[:, 1:3])
        p = a.intersection(line)
        if p.geom_type != "Point" or p.is_empty:
            continue
        s = line.project(p)
        d = s - u0
        if not 5.0 < d < min(72.0, x.speed * 4 + 15):
            continue
        j = np.linalg.norm(t[:, 1:3] - sh.get_coordinates(p)[0], axis=1).argmin()
        xy = sh.get_coordinates(sh.line_interpolate_point(line, [s - 0.5, s + 0.5]))
        h = np.arctan2(*(xy[1] - xy[0])[::-1])
        if abs(np.cos(h - t[j, 3])) > 0.72 or j < 4 or j > 36:
            continue
        # Space-time gate. An unmodified cruise or a moderate acceleration could interact.
        if abs(d - x.speed * j * 0.1) > max(11.0, x.speed * 1.6):
            continue
        out.append((tag, float(d), int(j), float(h)))
    return out


def profile(i):
    x = scene(i)
    tr = tracks(x)
    r = corridor(x)
    a = relevant(x, r, neighbors(x, r, tr)) if r and r.adj else []
    return dict(
        row=i,
        log=x.r["log"],
        v=float(x.speed),
        lead=sum(k == "lead" for k, t in a),
        adj=sum(k == "adj" for k, t in a),
        cross=len(cross_events(x, tr)),
    )


def main():
    load19()
    sets = {k: json.loads((PREV / (k + ".json")).read_bytes()) for k in ["dev", "hold"]}
    old_dev = {old.rows[i]["log"] for i in sets["dev"]}
    oldhold = {old.rows[i]["log"] for i in sets["hold"]}
    assert not old_dev & oldhold
    prev_ids = {
        int(f.name.split(".")[0]) for k in ("hold3", "dev3") for f in (PREV / k).glob("*.json.gz")
    }
    ids = json.loads((PREV / "expansion/selected.json").read_bytes())
    fixed = [i for i in ids if i not in prev_ids][:1050]
    more = [i for i in sets["dev"][:750] + sets["hold"][:1500] if i not in prev_ids and i not in fixed]
    jobs = [(i, "road") for i in fixed] + [(i, "mixed") for i in more]
    seen = set()
    dest = DIR / "actors.jsonl"
    if dest.exists():
        seen = {json.loads(ln)["row"] for ln in open(dest)}
    jobs = [j for j in jobs if j[0] not in seen]
    with mp.get_context("fork").Pool(4, initializer=init) as pool, open(dest, "a") as f:
        for j, r in enumerate(pool.imap(profile, [i for i, t in jobs])):
            assert r["row"] == jobs[j][0]
            r.update(sample=jobs[j][1], split="dev" if r["log"] in old_dev else "hold")
            f.write(json.dumps(r) + "\n")
            f.flush()
            if j % 200 == 0:
                print(j, len(jobs), time.ctime(), flush=True)


if __name__ == "__main__":
    main()
