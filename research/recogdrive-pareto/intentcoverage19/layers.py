"""Read unmodified archives. All row-level data and exact-match keys remain local."""

from pathlib import Path
import os, sys, json, gzip, csv, io, time, sqlite3
import numpy as np
from collections import Counter
from multiprocessing import get_context

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = Path(os.environ.get("INTENT_CACHE", str(HERE / "local")))
OUT.mkdir(exist_ok=True, parents=True)
sys.path.insert(
    0,
    os.environ.get(
        "MF8_PATH", str(ROOT / "follow19/repo/research/recogdrive-pareto/noisemap19-intent-learning")
    ),
)
from maneuvers import classify, NAMES as NAMES


def blob(path):
    for j in range(8):
        try:
            return path.read_bytes()
        except OSError:
            if j == 7:
                raise
            time.sleep(0.3 * (j + 1))


def unzip(path):
    return json.loads(gzip.decompress(blob(path)))


def setup():
    global segments, grid, city, tokens, turns, lines, fullstat, ori
    grid = ROOT / "gridstart18"
    m = json.loads(blob(grid / "manifest.json"))
    segments = m["segments"]
    assert len(segments) == 18072
    refs = list(
        csv.DictReader(io.StringIO(gzip.decompress(blob(ROOT / "full19/coverage19.csv.gz")).decode()))
    )
    assert len(refs) == 103288 and all(int(q["row"]) == k for k, q in enumerate(refs))
    city = [q["city"] for q in refs]
    tokens = [q["token"] for q in refs]
    fullstat = {}
    for k in "AB":
        for line in blob(ROOT / "full19" / k / "events.jsonl").splitlines():
            o, n, u = json.loads(line)
            fullstat[o, n] = u
    turns = {}
    lines = {}
    maproot = os.getenv("NAVSIM_MAPS")
    if not maproot:
        sys.path.insert(0, str(grid / "snapshot/prior17"))
        import lanes

        maproot = lanes.M
    for name in set(city):
        path = next((Path(maproot) / name).glob("*/map.gpkg"))
        with sqlite3.connect("file:" + str(path) + "?mode=ro&immutable=1", uri=True) as c:
            tr = dict(c.execute("select fid,turn_type_fid from lane_connectors"))
            a = np.zeros(max(tr) + 1, dtype="i1")
            for k, v in tr.items():
                a[k] = v
            turns[name] = a
            lines[name] = {
                k: (left, right)
                for k, left, right in c.execute(
                    "select lane_fid,left_boundary_fid,right_boundary_fid from lanes_polygons"
                )
            }


def relative(z):
    xy = z[:, 5::5, :2] - z[:, :1, :2]
    h = z[:, 0:1, 2]
    cs, sn = np.cos(h), np.sin(h)
    yaw = z[:, 5::5, 2] - h
    return np.stack(
        [
            xy[..., 0] * cs + xy[..., 1] * sn,
            xy[..., 1] * cs - xy[..., 0] * sn,
            np.arctan2(np.sin(yaw), np.cos(yaw)),
        ],
        axis=2,
    )


def pace(z):
    step = np.linalg.norm(np.diff(z[:, :, :2], axis=1, prepend=0.0), axis=-1)
    dv = step[:, 4:].mean(1) - step[:, :4].mean(1)
    return np.select(
        [np.linalg.norm(z[:, -1, :2] - z[:, 0, :2], axis=1) < 5, dv > 0.25, dv < -0.25],
        [0, 2, 3],
        default=1,
    )


def topo(z, flags, change):
    # Positive evidence only. Require >=0.5 s of directional connector and >=20 deg of realized yaw.
    # Ambiguous or incomplete turning evidence is not promoted to a direction label.
    left, right, uturn = flags.T
    angle = np.rad2deg(z[:, -1, 2])
    y = pace(z)
    base = np.where(change >= 0, change, y)
    turn = np.where(
        (left >= 6) & (right == 0) & (angle >= 20),
        5,
        np.where((right >= 6) & (left == 0) & (angle <= -20), 7, -1),
    )
    touched = (left + right + uturn) > 0
    return np.where(touched, np.where((change < 0) & (uturn == 0), turn, -1), base)


def grid_one(q):
    n = q["name"]
    num = q["ids"]
    info = Counter()
    path = grid / "data" / q["owner"] / n[:2] / (n + ".npz")
    with np.load(io.BytesIO(blob(path)), allow_pickle=False) as f:
        assert f["token"].tolist() == q["tokens"] == [tokens[i] for i in num] and f["row"].tolist() == num
        ds = json.loads(str(f["diagnostics"]))
        m = np.diff(f["single_ptr"])
        assert len(m) == len(ds)
        for i, d, l in zip(num, ds, m):
            assert (
                d["token"] == tokens[i]
                and l == d["single"] == d["new_kept"] + d["previous_kept"] + d["sta_kept"]
            )
            for k in [
                "previous_kept",
                "new_kept",
                "sta_kept",
                "sta_input",
                "sta_strict",
                "sta_rules",
                "sta_physics",
            ]:
                val = d.get(k, 0)
                info[k] += val
                info[k + "_frames"] += int(val > 0)
            info["pre_sta_frames"] += int(d["previous_kept"] + d["new_kept"] > 0)
            info["frames"] += 1
            info["with_labels"] += int(l > 0)
            info["sta_only"] += int(l > 0 and l == d["sta_kept"])
            info["sta_only_strict"] += int(
                bool(d.get("sta_strict")) and d["new_kept"] + d["previous_kept"] == 0
            )
        if not m.sum():
            return info, None, None
        p = f["single_plan"]
        z = f["single_z"]
        lid = f["single_lane"]
        source = f["single_source"]
        assert (f["single_gap"] >= 0.1).all() and (f["single_raw"][:, [0, 1, 2, 3, 5]] == 1.0).all()
        assert (source == 30).sum() == info["sta_kept"]
        assert (source == 21).sum() == info["previous_kept"]
        assert len(p) == m.sum() and np.isfinite(z).all()
        tr = relative(z)
        assert all(city[i] == city[num[0]] for i in num)
        kinds = np.take(turns[city[num[0]]], lid, mode="clip")
        kinds[(lid < 0) | (lid >= len(turns[city[num[0]]]))] = 0
        flags = np.stack([(kinds == k).sum(1) for k in [1, 2, 3]], axis=1)
        y = topo(tr, flags, np.full(len(p), -1))
        tab = np.column_stack(
            [
                np.repeat(num, m),
                np.arange(len(p)) - np.repeat(f["single_ptr"][:-1], m),
                source,
                classify(p),
                classify(tr),
                y,
                pace(tr),
                f["single_ret"],
                f["single_adj"],
                f["single_shifted"],
                topo(p, flags, np.full(len(p), -1)),
                flags,
            ]
        ).astype("i4")
        return info, tab, p


def block(arg):
    key, b, jobs = arg
    dst = OUT / f"{key}_{b:05d}.npz"
    if dst.exists():
        return b
    count = Counter()
    aa = []
    pp = []
    method = globals()[key + "_one"]
    for q in jobs:
        st, tab, p = method(q)
        count.update(st)
        if tab is not None:
            aa.append(tab)
            pp.append(p)
    temp = dst.with_suffix(".tmp")
    with temp.open("wb") as fd:
        np.savez(fd, table=np.vstack(aa), plans=np.vstack(pp), stats=json.dumps(count, default=int))
    temp.replace(dst)
    return b


def launch(key, n):
    setup()
    jobs = segments
    blocksize = 48
    if key == "v1":
        jobs = sorted((ROOT / "intentfull17/shards").glob("*.npz"))
        blocksize = 6
        assert len(jobs) == 807
    if key == "interaction":
        jobs = [
            json.loads(ln)[0]
            for ln in blob(ROOT / "interact19/interaction_bank/events.jsonl").splitlines()
            if json.loads(ln)[1].get("labels")
        ]
        blocksize = 40
    if key == "behavior":
        jobs = [
            json.loads(ln)[0]
            for ln in blob(ROOT / "behavior19/expansion/events.jsonl").splitlines()
            if json.loads(ln)[1].get("labels")
        ]
        blocksize = 40
    if key == "archive":
        history_index()
    if key == "sta":
        jobs = list(enumerate(json.loads(blob(grid / "snapshot/gridready18/sta.json"))))
        blocksize = 160
        assert len(jobs) == 103288
    tasks = [(key, k, jobs[k : k + blocksize]) for k in range(0, len(jobs), blocksize)]
    print(key, "start", len(jobs), len(tasks), time.ctime(), flush=True)
    with get_context("fork").Pool(n) as pool:
        for j, b in enumerate(pool.imap_unordered(block, tasks)):
            if j % 15 == 0:
                print(j, time.ctime(), flush=True)
    print(key, "done", len(tasks), time.ctime(), flush=True)


def v1_one(f):
    with np.load(io.BytesIO(blob(f)), allow_pickle=False) as a:
        first = int(f.stem)
        for i, t in enumerate(a["tokens"]):
            assert tokens[first + i] == t
        ix, bank, p, z, o = [a[k] for k in ("index", "bank", "plans", "executed", "origin")]
        pos = o[ix - first]
        c, s = np.cos(pos[:, 2:3]), np.sin(pos[:, 2:3])
        x = z[:, :, 0] - pos[:, :1]
        y = z[:, :, 1] - pos[:, 1:2]
        h = z[:, :, 2] - pos[:, 2:3]
        tr = np.stack([x * c + y * s, y * c - x * s, np.arctan2(np.sin(h), np.cos(h))], axis=2)
        assert np.allclose(
            np.linalg.norm(np.diff(tr[:, :, :2], axis=1, prepend=0.0), axis=-1).sum(1),
            a["d4"],
            rtol=0.002,
            atol=0.05,
        )
        tab = np.column_stack(
            [ix, np.arange(len(ix)), bank, classify(p), classify(tr), a["action"], pace(tr), a["slot"]]
        ).astype("i4")
        return dict(frames=len(o)), tab, p


def full_one(q):
    n = q["name"]
    own = q["owner"]
    st = fullstat[own, n]
    assert st["frames"] == len(q["ids"])
    data = []
    plans = []
    stats = Counter()
    for g, grade in enumerate(["strict", "conditional"]):
        if not st.get("labels_" + grade):
            continue
        labels = unzip(ROOT / "full19" / grade / own / n[:2] / (n + ".json.gz"))
        for rec in labels:
            i = rec["row"]
            name = city[i]
            assert rec["token"] == tokens[i] and i in q["ids"] and rec["city"] == name
            kinds = turns[name]
            lane = lines[name]
            for j, l in enumerate(rec["labels"]):
                assert (
                    l["grade"] == grade
                    and l["gap"] >= 0.1
                    and all(l["raw"][v] == 1.0 for v in [0, 1, 2, 3, 5])
                )
                mode = -1
                if l["jump"] is not None:
                    u, v = l["jump"]
                    a, b = lane[u]
                    left, right = lane[v]
                    if a == right and a not in (None, -1, 0):
                        mode = 4
                    elif b == left and b not in (None, -1, 0):
                        mode = 6
                    else:
                        mode = -2
                assert len(l["proof"]) == 2
                flags = []
                for h in l["proof"]:
                    assert len(h) == 41
                    tags = Counter(
                        (int(kinds[lv[0]]) if lv[0] < len(kinds) else 0) for lv in h if len(lv) == 1
                    )
                    flags.append([tags[k] for k in [1, 2, 3]])
                plans.append(l["plan"])
                data.append([i, j, l["source"], g, mode, *flags[0], *flags[1]])
                stats[grade] += 1
        assert st["labels_" + grade] == stats[grade]
    if not plans:
        return stats, None, None
    d = np.array(data, "i4")
    p = np.array(plans, "f")
    ev = np.minimum(d[:, 5:8], d[:, 8:11])
    y = topo(p, ev, d[:, 4])
    y[(d[:, 4] == -2) | ((ev.sum(1) == 0) & (d[:, 5:11].sum(1) > 0))] = -1
    tab = np.column_stack([d[:, 0:3], classify(p), d[:, 3], y, pace(p), d[:, 4:]]).astype("i4")
    return stats, tab, p


def interaction_one(i):
    a = unzip(ROOT / "interact19/interaction_bank/data" / f"{i // 512:04d}" / (str(i) + ".json.gz"))
    assert a["row"] == i and a["token"] == tokens[i]
    p = np.array([l["plan"] for l in a["labels"]], "f")
    tab = np.column_stack(
        [
            np.full(len(p), i),
            np.arange(len(p)),
            [{"legacy": 0, "time": 1, "cruise": 2}[l["source"]] for l in a["labels"]],
            classify(p),
            [l["grade"] == "conditional" for l in a["labels"]],
        ]
    ).astype("i4")
    return {}, tab, p


def behavior_one(i):
    a = unzip(ROOT / "behavior19/expansion/data" / f"{i // 512:04d}" / (str(i) + ".json.gz"))
    assert a["row"] == i and a["token"] == tokens[i]
    p = np.array([l["plan"] for l in a["labels"]], "f")
    choices = {
        "stay": -1,
        "change_left": 4,
        "change_right": 6,
        "return_left": 8,
        "return_right": 9,
        "offset": 10,
        "offset_touch": 11,
    }
    tab = np.column_stack(
        [
            np.full(len(p), i),
            np.arange(len(p)),
            [choices[l["mode"]] for l in a["labels"]],
            classify(p),
            [l["grade"] == "conditional" for l in a["labels"]],
        ]
    ).astype("i4")
    return {}, tab, p


def history_index():
    global historians, recovers
    historians = {
        (o, n): k
        for o, n, h, t, k in [
            json.loads(s) for s in blob(ROOT / "grow18/history_layer/events.jsonl").splitlines()
        ]
    }
    recovers = {
        d["row"]: d
        for d in map(json.loads, gzip.decompress(blob(ROOT / "recover18/recovered.jsonl.gz")).splitlines())
    }
    assert len(recovers) == 871 and len(historians) == 18072


def archive_one(q):
    o, n = q["owner"], q["name"]
    f = Path(n[:2]) / (n + ".json.gz")
    previous = unzip(ROOT / "grow18" / o / "labels" / f)
    assert [a["token"] for a in previous] == q["tokens"] and [a["row"] for a in previous] == q["ids"]
    history = unzip(ROOT / "grow18/history_layer" / o / f) if historians[o, n] else []
    assert len(history) == historians[o, n]
    row = []
    plans = []
    count = Counter()
    relations = []
    uncertain = []
    for cur, sources in [
        (previous, [("extra", 1), ("corridor", 2)]),
        (history, [("corridor", 3)]),
        ([recovers[i] for i in q["ids"] if i in recovers], [("items", 4)]),
    ]:
        for r in cur:
            i = r["row"]
            assert tokens[i] == r["token"] and i in q["ids"]
            for key, src in sources:
                for j, l in enumerate(r.get(key, [])):
                    assert l["gap"] >= 0.1 and all(l["raw"][a] == 1 for a in [0, 1, 2, 3, 5])
                    codes = turns[city[i]]
                    lane = l.get("lane")
                    if lane is not None:
                        info = Counter(int(codes[u]) for u in lane if 0 <= u < len(codes))
                        rel = [info[k] for k in (1, 2, 3)]
                        ambiguous = False
                    else:
                        assert len(l["proof"]) == 2
                        evid = []
                        for path in l["proof"]:
                            assert len(path) == 41
                            h = Counter(
                                int(codes[a[0]]) for a in path if len(a) == 1 and 0 <= a[0] < len(codes)
                            )
                            evid.append([h[k] for k in (1, 2, 3)])
                        rel = [min(a, b) for a, b in zip(*evid)]
                        ambiguous = sum(rel) == 0 and sum(map(sum, evid)) > 0
                    relations.append(rel)
                    uncertain.append(ambiguous)
                    row.append([i, j, src])
                    plans.append(l["plan"])
                    count[str(src)] += 1
    with np.load(io.BytesIO(blob(grid / "data" / o / n[:2] / (n + ".npz"))), allow_pickle=False) as a:
        assert a["token"].tolist() == q["tokens"]
        length = np.diff(a["sequence_ptr"])
        count["sequences"] += len(length)
        if len(length):
            seq = a["sequence_p"]
            start = a["sequence_start"]
            pos = np.repeat(start, length) + np.arange(len(seq)) - np.repeat(a["sequence_ptr"][:-1], length)
            ix = np.array(q["ids"])[pos]
            assert (a["sequence_raw"][:, [0, 1, 2, 3, 5]] == 1).all() and (a["sequence_ec"] == 1).all()
            tc = turns[city[q["ids"][0]]]
            lid = a["sequence_lane"]
            kind = np.take(tc, lid, mode="clip")
            kind[(lid < 0) | (lid >= len(tc))] = 0
            relations.extend(np.stack([(kind == k).sum(1) for k in (1, 2, 3)], axis=1))
            uncertain.extend([False] * len(ix))
            row.extend(zip(ix, np.arange(len(seq)), np.zeros(len(seq), int)))
            plans.extend(seq)
            count["0"] += len(seq)
    if not row:
        return count, None, None
    pp = np.array(plans, "f")
    ev = np.asarray(relations)
    y = topo(pp, ev, np.full(len(pp), -1))
    y[uncertain] = -1
    return count, np.column_stack([np.asarray(row), classify(pp), pace(pp), y, ev]).astype("i4"), pp


def sta_one(j):
    i, rec = j
    t, path, indices = rec
    assert t == tokens[i]
    totals = Counter(frames=1)
    if not indices:
        return totals, None, None
    f = Path(os.environ["DRIVESTA_ROOT"]) / path / "candidates.npy"
    a = np.load(io.BytesIO(blob(f)), allow_pickle=False)
    p = np.ascontiguousarray(a[indices]["trajectories"], dtype="f")
    assert p.shape == (len(indices), 8, 3)
    tbl = np.column_stack(
        [np.full(len(indices), i), indices, np.zeros(len(indices), int), classify(p)]
    ).astype("i4")
    return totals, tbl, p
