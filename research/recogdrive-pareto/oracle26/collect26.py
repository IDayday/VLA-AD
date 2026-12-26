"""Reconcile pre-scored V2 plans by frame and all 24 coordinates, independent of generation layer."""

from base26 import R, W, raw, read, save
from pathlib import Path
import os, json, io, time
import numpy as np
import base26 as b
import gzip, multiprocessing as mp


def setup():
    global histories, recovered, full, interaction, behavior, sources
    b.common()
    histories = {
        (o, n): k
        for o, n, _, _, k in map(json.loads, raw(R / "grow18/history_layer/events.jsonl").splitlines())
    }
    recovered = {
        x["row"]: x
        for x in map(json.loads, gzip.decompress(raw(R / "recover18/recovered.jsonl.gz")).splitlines())
    }
    full = {
        (o, n): d
        for s in "AB"
        for o, n, d in map(json.loads, raw(R / "full19" / s / "events.jsonl").splitlines())
    }
    sources = read("sources", "labels8_19/private")[read("parent")]
    sources[read("kind") >= 3] = 0
    assert len(full) == len(histories) == len(b.segments) == 18072


def obj(path):
    return json.loads(gzip.decompress(raw(path)))


def grid(q):
    t = q["name"]
    return np.load(io.BytesIO(raw(R / "gridstart18/data" / q["owner"] / t[:2] / (t + ".npz"))))


def key(arr):
    a = np.array(arr, dtype="<f4", copy=True, order="C")
    a[a == 0] = 0
    return a.reshape(len(a), 24).view("V96").ravel()


def one(q):
    o = q["owner"]
    n = q["name"]
    f = Path(n[:2]) / (n + ".json.gz")
    frames = np.asarray(q["ids"])
    assert b.tokens[frames].tolist() == q["tokens"]
    gp = grid(q)
    assert np.array_equal(gp["row"], frames) and gp["token"].tolist() == q["tokens"]
    picked = []
    summ = []
    init = np.full((len(frames), 11), np.nan)
    keys = {}
    for r, i in enumerate(frames):
        ix = np.arange(b.off[i], b.off[i + 1])
        ix = ix[sources[ix] != 0]
        if len(ix):
            h = {k.tobytes(): j for j, k in zip(ix, key(b.plan[ix]))}
            assert len(h) == len(ix)
            keys[i] = h

    def add(i, plans, met):
        if not len(plans) or i not in keys:
            return
        h = keys[i]
        for k, m in zip(key(plans), met):
            j = h.pop(k.tobytes(), None)
            if j is None:
                continue
            picked.append(j)
            summ.append(m)

    def add_records(i, records):
        if records and i in keys and keys[i]:
            add(i, [z["plan"] for z in records], [z["met"] for z in records])

    ptr = gp["single_ptr"]
    if ptr[-1]:
        p, m, z = gp["single_plan"], gp["single_met"], gp["single_z"]
        for r, (l, t) in enumerate(zip(ptr, ptr[1:])):
            if t > l:
                init[r] = z[l, 0]
                add(frames[r], p[l:t], m[l:t])
    ptr = gp["sequence_ptr"]
    if ptr[-1]:
        loc = (
            np.repeat(gp["sequence_start"], np.diff(ptr))
            + np.arange(ptr[-1])
            - np.repeat(ptr[:-1], np.diff(ptr))
        )
        p, m, z = gp["sequence_p"], gp["sequence_met"], gp["sequence_states"]
        for r in np.unique(loc):
            ids = np.flatnonzero(loc == r)
            init[r] = z[ids[0], 0]
            add(frames[r], p[ids], m[ids])
    gp.close()

    def need(k):
        return any((sources[j] & k) != 0 for h in keys.values() for j in h.values())

    if need(2):
        for d in obj(R / "grow18" / o / "labels" / f):
            assert d["token"] == b.tokens[d["row"]]
            for stage in ["extra", "corridor"]:
                add_records(d["row"], d.get(stage, []))
        if histories[o, n] and need(2):
            for d in obj(R / "grow18/history_layer" / o / f):
                add_records(d["row"], d.get("corridor", []))
        for i in frames:
            if i in recovered:
                add_records(i, recovered[i].get("items", []))
    if need(4):
        for grade in ["strict", "conditional"]:
            if not full[o, n].get("labels_" + grade):
                continue
            for d in obj(R / "full19" / grade / o / f):
                assert d["token"] == b.tokens[d["row"]]
                add_records(d["row"], d["labels"])
    for i, h in keys.items():
        for bit, path in [(8, "behavior19/expansion"), (16, "interact19/interaction_bank")]:
            if any(sources[j] & bit for j in h.values()):
                d = obj(R / path / "data" / f"{i // 512:04d}" / (str(i) + ".json.gz"))
                assert d["token"] == b.tokens[i]
                add_records(i, d["labels"])
        assert len(h) == 0, (i, len(h))
    return np.array(picked, "i4"), np.array(summ, dtype=float).reshape(-1, 8), frames, init


def block(k):
    f = W / "existing" / f"{k:05}.npz"
    if f.exists():
        return k
    parts = [one(q) for q in b.segments[k : k + 24]]
    ix, met, idx, initial = [np.concatenate(v) for v in zip(*parts)]
    assert np.isfinite(met).all() and ((met >= 0) & (met <= 1.00001)).all()
    save(f, ix=ix, met=met, idx=idx, initial=initial)
    return k


if __name__ == "__main__":
    (W / "existing").mkdir(exist_ok=True)
    setup()
    print("start", time.ctime(), flush=True)
    with mp.get_context("fork").Pool(int(os.getenv("COUNT", "4"))) as pool:
        for n, j in enumerate(pool.imap_unordered(block, range(0, len(b.segments), 24))):
            if n % 20 == 0:
                print(n, j, time.ctime(), flush=True)
    print("done", time.ctime())
