"""Use only frozen data. No network outputs inform target selection."""

from pathlib import Path
import numpy as np, json, gzip, concurrent.futures as cf, os, hashlib
from collections import Counter

D = Path(__file__).resolve().parent
R = D.parent
load = lambda p: json.loads(p.read_bytes())
n = 103288
rows = load(R / "meta/train103.json")
assert len(set(r["token"] for r in rows)) == len(rows) == n
assert not {r["token"] for r in rows}.intersection(
    r["token"] for r in load(R / "meta/test_s0.json")
)
seg = {
    i: (v["owner"], v["name"])
    for v in load(R / "gridstart18/manifest.json")["segments"]
    for i in v["ids"]
}
events = {
    (s, k): v
    for l in "AB"
    for s, k, v in map(
        json.loads, (R / "full19" / l / "events.jsonl").read_text().splitlines()
    )
}
assert len(events) == 18072
rng = np.random.default_rng(20261219)
order = rng.permutation(n)[:6144].tolist()
wanted = set(order)


def bank(i):
    with np.load(R / "intentfull17/shards" / f"{i:06d}.npz") as d:
        assert d["tokens"].tolist() == [r["token"] for r in rows[i : i + 128]]
        ix = d["index"]
        ok = d["bank"] == 0
        p = d["plans"]
        b = d["slot"]
        y = d["metrics"]
        return {
            j: (p[m], b[m], y[m, 0])
            for j in wanted.intersection(range(i, i + 128))
            if (m := (ix == j) & ok).sum() >= 2
        }


def full(key):
    s, name = key
    if not events[key].get("labels_strict", 0):
        return {}
    data = json.loads(
        gzip.decompress(
            (R / "full19/strict" / s / name[:2] / (name + ".json.gz")).read_bytes()
        )
    )
    assert sum(len(v["labels"]) for v in data) == events[key]["labels_strict"]
    out = {}
    for v in data:
        i = v["row"]
        assert (
            v["token"] == rows[i]["token"]
            and seg[i] == key
            and all(a["grade"] == "strict" for a in v["labels"])
        )
        q = v["labels"]
        if len(q) >= 2 and i in wanted:
            out[i] = (
                np.array([a["plan"] for a in q], "f"),
                np.arange(len(q)),
                np.array([a["met"][4] for a in q]),
            )
    return out


def combine(f, ls):
    out = {}
    with cf.ThreadPoolExecutor(12) as pool:
        for i, q in enumerate(pool.map(f, ls)):
            if i % 500 == 0:
                print(f.__name__, i, len(out), flush=True)
            out.update(q)
    return out


sta = combine(bank, sorted(set(i // 128 * 128 for i in order)))
nav = combine(full, sorted(set(seg[i] for i in sta)))


def pair(v):
    p, b, y = v
    a = int(y.argmax())
    ade = np.linalg.norm(p[:, :, :2] - p[a, :, :2], axis=-1).mean(1)
    j = int(ade.argmax())
    return p[[a, j]], b[[a, j]], float(ade[j])


kept = []
stats = Counter()
for i in order:
    stats["draw"] += 1
    if i not in sta:
        continue
    stats["sta2"] += 1
    if i not in nav:
        continue
    stats["both2"] += 1
    a, b, da = pair(nav[i])
    u, v, du = pair(sta[i])
    if min(da, du) < 1:
        continue
    s, name = seg[i]
    kept.append(
        dict(
            rows[i],
            idx=i,
            owner=s,
            segment=name,
            nav=b.tolist(),
            sta=v.tolist(),
            sep=[da, du],
            target=np.concatenate([a, u]).tolist(),
        )
    )
    if len(kept) == 2048:
        break
print(stats, len(kept), flush=True)
assert len(kept) >= 512
for name, q in [
    ("paired", kept),
    ("random", [dict(rows[i], idx=i) for i in order[:2048]]),
]:
    p = D / (name + ".json")
    buf = json.dumps(q, separators=(",", ":")).encode()
    p.write_bytes(buf)
    stats[name] = len(q)
    stats[name + "_sha256"] = hashlib.sha256(buf).hexdigest()
(D / "cohort.json").write_text(json.dumps(stats, indent=2))
