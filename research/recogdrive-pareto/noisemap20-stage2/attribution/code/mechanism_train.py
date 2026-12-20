"""Describe empirical support and the two targets paired at each masked training slot."""

from pathlib import Path
import argparse
import json
import numpy as np
from controls_g import panel, ci
from summary_h import write
from generator_table import NAV, K, N, sources, digest, load, sha
from boundary import geometry


def distribution(low, high, n, lo, hi, mask):
    ix = mask & (n > 0)
    nonempty = int(ix.sum())
    assert nonempty > 0
    return dict(
        groups=nonempty,
        at_least_two=int((ix & (n >= 2)).sum()),
        range10=int((ix & ((hi - lo) >= 0.10)).sum()),
        low_high=int((ix & (low >= 1) & (high >= 1)).sum()),
        repeated=int((ix & (low >= 2) & (high >= 2)).sum()),
        median_size=float(np.median(n[ix])),
    )


def support(split, keys, f, score, panels):
    shape = (N, K)

    def count(c):
        return np.bincount(keys[f & c], minlength=N * K).reshape(shape)

    n = count(True)
    low = count(score[:, 0] < 0.8)
    high = count(score[:, 0] >= 0.90)
    lo, hi = np.full(N * K, 2.0), np.full(N * K, -1.0)
    np.minimum.at(lo, keys[f], score[f, 0])
    np.maximum.at(hi, keys[f], score[f, 0])
    lo, hi = lo.reshape(shape), hi.reshape(shape)
    d = {"train": np.flatnonzero(split == 0)}
    for v in panels:
        ids = v["ids"]
        assert (split[ids] == 1).all()
        d[str(len(ids))] = ids
        np.testing.assert_array_equal(n[ids] > 0, v["passed"])
        np.testing.assert_array_equal(high[ids] > 0, v["high"])
    result = {}
    for name, rows in d.items():
        sel = np.zeros(N, bool)
        sel[rows] = True
        result[name] = {
            k: distribution(low, high, n, lo, hi, sel[:, None] & z)
            for k, z in (
                ("all", True),
                ("moving", np.arange(K) != 0),
                *[(str(i), np.arange(K) == i) for i in range(K)],
            )
            if np.any(sel[:, None] & z & (n > 0))
        }
    return result


def length(p):
    path = np.concatenate((np.zeros((len(p), 1, 2)), p[..., :2].astype(float)), 1)
    arc = np.linalg.norm(np.diff(path, axis=1), axis=2).cumsum(1)
    return path, np.column_stack((np.zeros(len(p)), arc))


def at_distance(path, arc, u):
    i = np.sum(arc[:, None, :] < u[:, :, None], axis=2).clip(1, 8)
    j = np.arange(len(arc))[:, None]
    a = arc[j, i - 1]
    w = np.clip((u - a) / np.maximum(arc[j, i] - a, 1e-12), 0.0, 1.0)
    return path[j, i - 1] + w[..., None] * (path[j, i] - path[j, i - 1])


def stats(x):
    return dict(
        mean=float(x.mean()), q10_q50_q90=np.quantile(x, [0.10, 0.50, 0.90]).tolist()
    )


def paths(plan, a, b):
    p, q = plan[a], plan[b]
    ap, cp = length(p)
    aq, cq = length(q)
    short = np.minimum(cp[:, -1], cq[:, -1])
    u = short[:, None] * np.arange(1, 5) / 4.0
    x, y = at_distance(ap, cp, u), at_distance(aq, cq, u)
    rms = np.sqrt(np.square(x - y).sum(-1).mean(1))
    end = q[:, -1, :2].astype(float) - p[:, -1, :2]
    return dict(
        L1=cp[:, -1],
        L2=cq[:, -1],
        length_delta=cq[:, -1] - cp[:, -1],
        end_distance=np.linalg.norm(end, axis=1),
        abs_dy=np.abs(end[:, 1]),
        path_rms=rms,
        common_arc=short,
        planned_change=geometry(p)[:, 4] != geometry(q)[:, 4],
        same_plan=np.equal(p, q).all(axis=(1, 2)),
    )


def describe(table, y, score, f, key, g):
    z = table["z"]
    ids = table["rows"]
    w = table["mask"]
    a, b = [table[k][w] for k in ("G1", "G2")]
    codes = (K * ids[None, :] + z)[w]
    assert len(a) == 107712 and np.sum(a != b) == 88358 and np.all(codes % K != 0)
    assert (
        f[a].all()
        and f[b].all()
        and np.array_equal(key[a], codes)
        and np.array_equal(key[b], codes)
    )
    assert np.array_equal(y[a], y[b])
    assert np.min(score[b, 3] - score[a, 3]) >= -1.0e-6
    mapping, pace, kind = [load(k, NAV) for k in ("intent", "pace", "kind")]
    data = paths(load("plan", NAV), a, b)
    strict = (kind[a] <= 2) & (kind[b] <= 2)
    flags = dict(
        semantic_change=mapping[a] != mapping[b],
        pace_change=pace[a] != pace[b],
        source_change=kind[a] != kind[b],
        planned_change=data.pop("planned_change"),
        same_plan=data.pop("same_plan"),
        row_change=a != b,
        via_drivesta=(kind[a] == 4) | (kind[b] == 4),
        score_tie=score[a, 0] == score[b, 0],
        both_strict_or_conditional=strict,
    )
    data.update(
        progress_delta=score[b, 3].astype(float) - score[a, 3],
        score_delta=score[b, 0].astype(float) - score[a, 0],
    )

    def group(keep):
        n = int(keep.sum())
        if not n:
            return None
        m = keep & (data["common_arc"] >= 5.0)
        strict_group = keep & strict
        result = dict(
            slots=n,
            raw={k: int((v & keep).sum()) for k, v in flags.items()},
            raw_on_v2_semantic=int((flags["semantic_change"] & strict_group).sum()),
            common_5m=int(m.sum()),
            over_rms=[int((m & (data["path_rms"] > cut)).sum()) for cut in (0.5, 1, 2)],
            values={k: stats(v[keep]) for k, v in data.items()},
        )
        logs = g[codes[keep] // K]
        result["log_equal_percent"] = ci({k: v[keep] for k, v in flags.items()}, logs)
        result["logs"] = int(len(np.unique(logs)))
        return result

    out = {}
    for e in (55, 60):
        first = np.arange(len(a)) < w[: e - 50].sum()
        out[str(e)] = {
            "masked": group(first),
            "changed": group(first & (a != b)),
            "classes": {
                str(i): group(first & (codes % K == i) & (a != b)) for i in range(1, K)
            },
        }
    return out


def test():
    p = np.zeros((3, 8, 3))
    p[0, :, 0] = np.arange(1, 9)
    p[1, :, 0] = np.arange(1, 9) * 2.0
    r = paths(p, np.array([0, 1, 2, 0]), np.array([1, 0, 2, 0]))
    np.testing.assert_allclose(r["path_rms"], 0.0)
    np.testing.assert_allclose(r["end_distance"], [8, 8, 0, 0])
    np.testing.assert_allclose(r["length_delta"], [8, -8, 0, 0])


def main(root):
    test()
    panels = [panel(root, i) for i in (0, 1)]
    split, g, y, score, f, key, _ = sources()
    d = root / "g19"
    meta = json.loads((d / "table.json").read_bytes())
    with np.load(d / "targets.npz") as r:
        table = dict(r)
    for k, v in table.items():
        assert digest(v) == meta["fingerprints"][k]
    a = support(split, key, f, score, panels)
    b = describe(table, y, score, f, key, g)
    write(
        root / "mechanism/training.json",
        dict(
            data=sha(d / "table.json"),
            code=sha(__file__),
            plan=sha(Path(__file__).with_name("mechanism.md")),
            support=a,
            targets=b,
        ),
    )
    print(a["train"]["all"], b["60"]["changed"]["raw"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    main(p.parse_args().root)
