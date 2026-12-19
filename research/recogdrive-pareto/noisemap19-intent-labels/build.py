"""Private, disjoint NavTrain replay. Never publish output shards."""
import json, os, time, gzip, lzma, sys, multiprocessing as mp
from pathlib import Path
import numpy as np
import cache8, bridge

bridge._environment()
import events as ev
from events import sh, replay, L
from unittest.mock import patch

B = Path(os.environ["BANK_ROOT"])
W = Path(os.environ["LABEL_ROOT"]) / "raw"
N = 103288


def read(p):
    return replay.retry(lambda: p.read_bytes())


def get(p):
    return json.loads(read(p))


def prepare():
    global rows, seg, events
    rows = get(B / "meta/train103.json")
    tokens = set(r["token"] for r in rows)
    assert len(tokens) == len(rows) == N and not tokens.intersection(
        r["token"] for r in get(B / "meta/test_s0.json")
    )
    seg = {}
    for q in get(B / "gridstart18/manifest.json")["segments"]:
        for i, t in zip(q["ids"], q["tokens"], strict=True):
            assert i not in seg and t == rows[i]["token"]
            seg[i] = (q["owner"], q["name"])
    events = {
        (o, n): d
        for m in "AB"
        for o, n, d in map(
            json.loads, read(B / "full19" / m / "events.jsonl").splitlines()
        )
    }
    assert (
        set(seg) == set(range(N))
        and set(seg.values()) == set(events)
        and len(events) == 18072
    )
    ev.graphs = ev.maps()


def archive(ij):
    i, j = ij
    nav = {}
    for o, k in sorted({seg[l] for l in range(i, j)}):
        for n, grade in [(0, "strict"), (2, "conditional")]:
            count = events[o, k].get("labels_" + grade, 0)
            if not count:
                continue
            a = json.loads(
                gzip.decompress(
                    read(B / "full19" / grade / o / k[:2] / (k + ".json.gz"))
                )
            )
            assert sum(len(u["labels"]) for u in a) == count
            for r in a:
                idx = r["row"]
                assert (
                    seg[idx] == (o, k)
                    and r["token"] == rows[idx]["token"]
                    and (idx, n) not in nav
                )
                assert all(t["grade"] == grade for t in r["labels"])
                if i <= idx < j:
                    nav[idx, n] = [t["plan"] for t in r["labels"]]
    with np.load(B / "intentfull17/shards" / f"{i:06d}.npz", allow_pickle=False) as d:
        assert d["tokens"].tolist() == [r["token"] for r in rows[i:j]]
        index, plans, bank, slot = [d[k] for k in ["index", "plans", "bank", "slot"]]
        assert np.isin(bank, [0, 1, 2]).all() and ((index >= i) & (index < j)).all()
        past = d["executed"]
        orig = d["origin"]
    for idx in range(i, j):
        src = []
        p = []
        slots = []
        prev = []
        for n in range(6):
            if n in (0, 2):
                a = nav.get((idx, n), [])
                b = range(len(a))
            elif n == 5:
                a = [rows[idx]["gt"]]
                b = [0]
            else:
                mask = (index == idx) & (bank == {1: 0, 3: 1, 4: 2}[n])
                a = plans[mask]
                b = slot[mask]
                prev.extend(past[mask])
            p.extend(a)
            src.extend([n] * len(a))
            slots.extend(b)
        yield idx, np.array(p, "f"), np.array(src, "b"), np.array(slots, "i"), np.array(
            prev
        ), orig[idx - i]


def init():
    global fast, step
    replay.init()
    fast = True
    step = 0


def simulate(idx, p):
    global fast, step
    raw = lzma.decompress(read(replay.metric(rows[idx])))
    step += 1

    def one(use):
        score, _, c = replay.sim(raw, p, use)
        return score, replay.tr.sim.latest[1:, :, :3].copy(), c

    check = step <= 2 or step % 256 == 0
    if fast:
        try:
            with patch.object(
                replay.PDMDrivableMap, "points_in_polygons", replay.nearby
            ):
                q, x, c = one(True)
            if check:
                u, y, _ = one(False)
                if not (np.array_equal(q, u) and np.array_equal(x, y)):
                    fast = False
        except Exception:
            fast = False
    if not fast:
        q, x, c = one(False)
    assert (
        q.shape == (len(p), 7)
        and x.shape == (len(p), 41, 3)
        and all(np.isfinite(t).all() for t in (q, x, p))
    )
    return q, x, c, check, not fast


def geometry(c, x, p):
    m = c.drivable_area_map
    graph = ev.graphs[ev.city(c.ego_state.rear_axle.y)]
    corr = np.array(
        [
            graph.get(int(t), int(t)) if k in (L.LANE, L.LANE_CONNECTOR) else -1
            for t, k in zip(m.tokens, m.map_types)
        ]
    )
    origin = x[0, 0]
    cs, sn = np.cos(origin[2]), np.sin(origin[2])
    world = p[:, :, :2] @ np.array([[cs, sn], [-sn, cs]]) + origin[:2]
    xy = np.concatenate((x[:, :, :2], world), 1)
    ids = ev.lane_lookup(m, corr, xy.reshape(-1, 2)).reshape(xy.shape[:2])
    line = c.centerline.linestring
    pts = sh.points(xy)
    dist = sh.distance(line, pts)
    proj = sh.line_locate_point(line, pts)
    assert np.isfinite(dist).all() and np.isfinite(proj).all()
    return ids, dist.astype("f"), proj.astype("f"), line.is_simple


def shard(i):
    file = W / f"{i:06d}.npz"
    if file.is_file():
        return
    j = min(N, i + 128)
    entries = []
    counts = []
    errors = []
    checks = 0
    fallback = 0
    for idx, p, src, slot, old, o in archive((i, j)):
        q, x, c, check, fb = simulate(idx, p)
        assert np.allclose(x[:, 0], o, rtol=0, atol=1e-5)
        active = np.isin(src, [1, 3, 4])
        if active.any():
            errors.append(np.abs(old - x[active, 5::5]).max())
        lanes, dist, proj, simple = geometry(c, x, p)
        track = cache8._relative(x[:, 5::5], x[-1, 0])
        entries.append(
            dict(
                plan=p,
                source=src,
                slot=slot,
                score=q,
                track=track,
                lane=lanes,
                dist=dist,
                proj=proj,
                simple=np.full(len(src), simple, bool),
            )
        )
        counts.append(len(src))
        checks += check
        fallback += fb
    data = {k: np.concatenate([r[k] for r in entries]) for k in entries[0]}
    tmp = file.with_suffix(".part")
    with open(tmp, "wb") as f:
        np.savez(
            f,
            **data,
            counts=counts,
            tokens=[r["token"] for r in rows[i:j]],
            checks=checks,
            fallback=fallback,
            err=max(errors, default=0.0),
        )
    tmp.replace(file)
    return len(data["plan"]), max(errors, default=0.0), fallback


if __name__ == "__main__":
    assert __debug__
    t = time.monotonic()
    machine, mode = sys.argv[1:3]
    assert machine in ("A", "B") and mode in ("smoke", "all")
    prepare()
    W.mkdir(exist_ok=True)
    tasks = list(range(0, N, 128))["AB".index(machine) :: 2]
    if mode == "smoke":
        init()
        print("smoke", shard(tasks[0]), time.monotonic() - t)
    else:
        with mp.get_context("fork").Pool(
            int(os.environ.get("WORKERS", "80")), initializer=init
        ) as workers:
            for n, status in enumerate(workers.imap_unordered(shard, tasks), 1):
                if n % 10 == 0 or n == len(tasks):
                    print(n, len(tasks), status, time.monotonic() - t, flush=True)
