"""Reconstruct tracked class and verify each archived interaction proposal against its receipt."""

import sys, json, os, gzip, time, pickle
from pathlib import Path
import numpy as np
from collections import Counter
from multiprocessing import get_context

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BANK = ROOT / "interact19/interaction_bank"
sys.path.insert(0, str(ROOT / "gridstart18/snapshot/gridpilot18"))
import replay

sys.path.insert(
    0,
    os.environ.get(
        "MF8_PATH", str(ROOT / "follow19/repo/research/recogdrive-pareto/noisemap19-intent-learning")
    ),
)
from maneuvers import classify


def read(i):
    f = BANK / "data" / f"{i // 512:04d}" / f"{i}.json.gz"
    for attempt in range(4):
        try:
            return json.loads(gzip.decompress(f.read_bytes()))
        except (OSError, EOFError, ValueError):
            if attempt == 3:
                raise
            time.sleep(attempt + 0.25)


def run_one(i):
    a = read(i)
    lab = a["labels"]
    r = refs[i]
    assert a["row"] == i and a["token"] == r["token"] and a["active"] and a["schema"] == "interaction-19.1"
    st = Counter(records[i])
    assert len(lab) == st["labels"] and int(a["moving"]) == st["moving"]
    for prefix in ["old", "joint", "all"]:
        for key, n in st.items():
            if key.startswith(prefix + "_"):
                assert a[prefix][key[len(prefix) + 1 :]] == n
    if not lab:
        return i, {}, None
    for l in lab:
        assert l["lead"] == a["actor"] and l["error"] <= 1.0e-6 and l["gap"] >= 0.10
        assert all(l["raw"][j] == 1.0 for j in [0, 1, 2, 3, 5])
        assert (l["grade"] == "strict") == (l["mode"] == "stay") == (l["action"] == "follow")
    assert st["strict"] == sum(l["grade"] == "strict" for l in lab)
    p = np.array([l["plan"] for l in lab], "f")
    for attempt in range(4):
        try:
            c = pickle.loads(replay.raw(r))
            break
        except (OSError, EOFError):
            if attempt == 3:
                raise
            time.sleep(attempt + 0.5)
    z = replay.sim(c, p)
    xy = z[:, 5::5, :2] - z[:, :1, :2]
    h = z[0, 0, 2]
    cs, sn = np.cos(h), np.sin(h)
    yaw = z[:, 5::5, 2] - h
    tr = np.concatenate(
        [xy @ np.array([[cs, -sn], [sn, cs]]), np.arctan2(np.sin(yaw), np.cos(yaw))[..., None]], axis=2
    )
    mode = np.array([{"stay": -1, "change_left": 4, "change_right": 6}[l["mode"]] for l in lab])
    y = classify(tr)
    trend = np.linalg.norm(np.diff(tr[:, :, :2], axis=1, prepend=0.0), axis=2)
    dv = trend[:, 4:].mean(1) - trend[:, :4].mean(1)
    speed = np.select(
        [np.linalg.norm(tr[:, -1, :2] - tr[:, 0, :2], axis=1) < 5, dv > 0.25, dv < -0.25],
        [0, 2, 3],
        default=1,
    )
    semantic = np.where(mode < 0, speed, mode)
    cols = [
        np.full(len(lab), i),
        np.arange(len(lab)),
        classify(p),
        y,
        semantic,
        speed,
        [int(l["grade"] == "strict") for l in lab],
        [{"legacy": 0, "time": 1, "cruise": 2}[l["source"]] for l in lab],
        [{"follow": 0, "divert": 1, "pass": 2}[l["action"]] for l in lab],
        [int(l["counterfactual"]) for l in lab],
        [int(l["evidence"] == "cruise_and_matched") for l in lab],
        [int(l["raw"][7] == 1) for l in lab],
        [int(l["raw"][6] == 1) for l in lab],
    ]
    vals = np.column_stack(cols).astype("i4")
    return (
        i,
        dict(labels=len(lab), max_error=max(l["error"] for l in lab), min_gap=min(l["gap"] for l in lab)),
        vals,
    )


def main():
    global refs, records
    refs = json.loads((ROOT / "gridstart18/snapshot/meta/train103.json").read_bytes())
    assert len(refs) == 103288
    events = [json.loads(t) for t in (BANK / "events.jsonl").read_bytes().splitlines()]
    records = dict(events)
    stats = json.loads((BANK / "status.json").read_bytes())
    assert stats["phase"] == "complete" and stats["errors"] == 0 and len(events) == len(records) == 11993
    assert set(records) == set(json.loads((ROOT / "behavior19/expansion/selected.json").read_bytes()))
    totals = Counter()
    for c in records.values():
        totals.update(c)
    assert all(stats[k] == v for k, v in totals.items())
    ids = sorted(i for i, s in records.items() if s.get("active", 0))
    assert len(ids) == stats["active"]
    print("checking", len(ids), "records", time.ctime(), flush=True)
    dst = HERE / "local"
    dst.mkdir(exist_ok=True)
    data = []
    check = []
    with get_context("fork").Pool(int(os.environ.get("NWORK", "6")), initializer=replay.init) as pool:
        for j, (i, t, z) in enumerate(pool.imap_unordered(run_one, ids)):
            if z is not None:
                data.append(z)
                check.append(t)
            if j % 200 == 0:
                print(j, len(data), time.ctime(), flush=True)
    out = np.vstack(data)
    out = out[np.lexsort((out[:, 1], out[:, 0]))]
    assert len(out) == stats["labels"] and len(check) == stats["with_labels"]
    np.save(dst / "round.npy", out)
    info = dict(
        ledger=dict(totals),
        queue=stats["queue"],
        source=stats["source"],
        errors=stats["errors"],
        finished=stats["utc"],
        max_error=max(v["max_error"] for v in check),
        min_gap=min(v["min_gap"] for v in check),
    )
    (dst / "verified.json").write_text(json.dumps(info, indent=2))
    print("complete", out.shape, time.ctime(), flush=True)


if __name__ == "__main__":
    main()
