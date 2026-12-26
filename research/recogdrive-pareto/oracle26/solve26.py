"""Exact path selection for per-frame V1, per-log V2, and V2 under a V1 optimum constraint."""

import json, time, sys
import numpy as np
import base26 as b
from base26 import N, W, R, H, save, load
from merge26 import packed

S = 24
MODES = ["full", "high", "matched", "pdms_first", "balanced"]


def path(candidates, links, m, pdms, mode):
    """Backtrack the exact additive optimum on a contiguous run. Links point from left to right."""
    acc = None
    back = []
    vals = []
    for t, j in enumerate(candidates):
        x = m[j]
        mult = x[:, :4].prod(axis=1)
        weighted = x[:, 4:] @ np.array([5.0, 5.0, 2.0, 2.0])
        if t == 0:
            step = (mult * weighted / 14)[None, :]
            joint = step.copy()
        else:
            step = (mult[None, :] / 16) * (weighted[None, :] + links[t] * 2.0)
            joint = acc[:, None] + step
        if mode == "balanced":
            joint += pdms[j]
        pred = np.argmax(joint, axis=0)
        k = np.arange(len(j))
        acc = joint[pred, k]
        back.append(pred)
        vals.append((step, float(step.max()), int(pdms[j].argmax())))
    u = int(acc.argmax())
    record = []
    for t in reversed(range(len(candidates))):
        j = candidates[t]
        prev = back[t][u]
        step, relax, best = vals[t]
        v1pick = step[vals[t - 1][2] if t else 0, best]
        record.append((j[u], step[prev, u], int(links[t][prev, u]) if t else -1, relax, v1pick))
        u = prev
    return record[::-1]


def solve(ids, E, mode, off, high, M, v1):
    out = []
    nodes = []
    links = []
    rows = []
    last = None

    def flush():
        if rows:
            results = path(nodes, links, M, v1, mode)
            out.extend((i, *q) for i, q in zip(rows, results))
        nodes.clear()
        links.clear()
        rows.clear()

    for i, e in zip(ids, E):
        j = np.arange(off[i], off[i + 1])
        if mode in ["high", "matched"] and not high[j].any():
            flush()
            continue
        if mode == "high":
            pick = np.flatnonzero(high[j])
        elif mode == "pdms_first":
            pick = np.flatnonzero(v1[j] == v1[j].max())
        else:
            pick = slice(None)
        links.append(None if not rows else e[last, :][:, pick])
        nodes.append(j[pick])
        rows.append(i)
        last = pick
    flush()
    return out


def block(k):
    f = W / "dp" / f"{k:05}.npz"
    if f.exists():
        return
    q = packed(W / "edges" / f"{k:05}.npz")
    groups = [g["ids"] for g in b.segments[k : k + S]]
    assert np.array_equal(q["idx"], np.concatenate(groups))
    size = np.diff(b.off)
    assert size[q["idx"]].sum() == q["plans"]
    data = {mode: [] for mode in MODES}
    ptr = total = 0
    for ids in groups:
        E = [None]
        for i, j in zip(ids, ids[1:]):
            count = int(size[i] * size[j])
            end = ptr + (count + 7) // 8
            a = np.unpackbits(q["bits"][ptr:end], count=count).astype(bool)
            E.append(a.reshape(size[i], size[j]))
            ptr = end
            total += count
        for mode in MODES:
            data[mode].extend(solve(ids, E, mode, b.off, b.high, M, v1))
    assert ptr == len(q["bits"]) and total == q["total"]
    save(
        f,
        **{k: np.array(v).reshape(-1, 6) for k, v in data.items()},
        total=total,
        samples=q["samples"],
        close=q["close"],
    )


def report():
    prev = packed(W / "gt.npz")
    parts = [packed(W / "dp" / f"{k:05}.npz") for k in range(0, len(b.segments), S)]
    stats = {k: sum(int(v[k]) for v in parts) for k in ("total", "samples", "close")}
    vx = b.v1()
    methods = {}
    entered = np.maximum.reduceat(b.high, b.off[:-1])
    for mode in MODES:
        results = np.concatenate([p[mode] for p in parts])
        rows = results[:, 0].astype(int)
        tab = np.full((N, 5), np.nan)
        tab[rows] = results[:, 1:]
        take = entered if mode in ["matched", "high"] else np.ones(N, bool)
        assert np.array_equal(np.sort(rows), np.flatnonzero(take))
        j = tab[take, 0].astype(int)
        assert ((b.off[:-1][take] <= j) & (j < b.off[1:][take])).all()
        if mode == "high":
            assert b.high[j].all()
        x = M[j]
        ec = tab[take, 2]
        prior = prev["prev"][take]
        assert np.array_equal(ec >= 0, (prior >= 0) & take[prior])
        again = (
            x[:, :4].prod(1)
            * (x[:, 4:] @ np.array([5, 5, 2, 2]) + 2 * np.maximum(ec, 0))
            / (14 + 2 * (ec >= 0))
        )
        assert np.max(abs(again - tab[take, 1])) < 1e-10
        if mode == "pdms_first":
            assert np.array_equal(v1[j], np.maximum.reduceat(v1, b.off[:-1]))
        methods[mode] = tab
    save(W / "paths.npz", **methods)
    out = dict(
        version="NavTrain eight-intent v1, PDMS cut v1, V2.2 Log Replay",
        plans=len(v1),
        high_plans=int(b.high.sum()),
        segments=len(b.segments),
        v1=vx,
        checks={**load(W / "merge.json"), **load(W / "audit.json"), **stats},
        v2={},
    )
    for key, keep in [("navtrain", np.ones(N, bool)), ("train", b.split == 0), ("val", b.split == 1)]:
        bank = out["v2"][key] = {}
        g = prev["score"][keep]
        bank["gt"] = float(100 * g.mean())
        for mode, tab in methods.items():
            take = keep & np.isfinite(tab[:, 0])
            j = tab[take, 0].astype(int)
            _, s, ec, relax, first = tab[take].T
            matched_ec = ec >= 0
            G = prev["m"][take]
            ec_gt = np.where(matched_ec, prev["ec"][take], 0.0)
            same_gt = (
                G[:, :4].prod(1) * (G[:, 4:] @ np.array([5, 5, 2, 2]) + 2 * ec_gt) / (14 + 2 * matched_ec)
            )
            assert np.all(relax >= s - 1e-12)
            bank[mode] = dict(
                n=len(s),
                links=int(matched_ec.sum()),
                gt_same=float(100 * same_gt.mean()),
                pdms=float(100 * v1[j].mean()),
                epdms=float(100 * s.mean()),
                ec=float(100 * ec[matched_ec].mean()),
                v2_perfect=int((s >= 0.9999999).sum()),
                relaxed=float(100 * relax.mean()),
                v1_first_tie_epdms=float(100 * first.mean()),
            )
        for mode in ["full", "high", "matched", "pdms_first"]:
            assert bank[mode]["v1_first_tie_epdms"] <= bank[mode]["epdms"] + 1e-8
        assert bank["matched"]["epdms"] >= bank["high"]["epdms"] - 1e-9
        assert bank["full"]["epdms"] >= bank["balanced"]["epdms"] - 1e-9
        assert abs(bank["pdms_first"]["pdms"] - vx[key]["full"]) < 1e-9
        assert abs(bank["full"]["gt_same"] - bank["gt"]) < 1e-8
    (H / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(json.dumps(out["v2"]["navtrain"], indent=2))


def main():
    global M, v1
    b.common()
    M = packed(W / "inputs.npz")["M"]
    v1 = np.load(R / "pdmscut20/private/v1.npy", mmap_mode="r")[:, 0].astype("f8")
    assert np.isfinite(v1).all() and v1.min() >= 0 and v1.max() <= 1.00000001
    (W / "dp").mkdir(exist_ok=True)
    pending = set(range(0, len(b.segments), S))
    while pending:
        ready = sorted(pending & {int(p.stem) for p in (W / "edges").glob("*.npz")})
        for k in ready:
            block(k)
            pending.remove(k)
            if len(pending) % 48 == 0:
                print("remaining", len(pending), time.ctime(), flush=True)
        if not ready:
            if "--follow" not in sys.argv:
                raise RuntimeError("incomplete edge blocks")
            time.sleep(6)
    report()


if __name__ == "__main__":
    main()
