"""Use private v1 held.npz only, plus PILOT82/samples.json for source-log pairing.

Out-of-fold routers and generators are frozen. y is a fresh independent tape
for each request, curve is cumulative hit on a separate 16-draw stream.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "noisemap19-intent-learning"))
from cache8 import _index, _log


def measure(y, p, k, curve, logs, seed=3917):
    n = len(k)
    i = np.arange(n)
    if (not n or k.shape != (n,) or not np.isin(k, range(8)).all() or
            y.shape != (n, 8) or p.shape != (n, 8) or curve.shape != (n, 16) or
            not np.allclose(p.sum(1), 1) or np.any(p < 0) or
            not np.isin(curve, [0, 1]).all() or not np.isin(y, [0, 1]).all() or
            (np.diff(curve.astype(int), axis=1) < 0).any()):
        raise ValueError("Invalid OOF cache structure")
    names, g = np.unique(logs, return_inverse=True)
    g = g.ravel()
    sizes = np.bincount(g)
    w = np.random.default_rng(seed).multinomial(len(names), np.ones(len(names))/len(names), 4000)
    rank = np.argsort(-p, axis=1, kind="stable")
    top = rank[:, 0]
    alt = np.where(top == k, rank[:, 1], top)
    same = y[i, k].astype(float)
    other = (y.sum(1) - same) / 7.
    report = {}
    for cohort, mask in (("all", np.ones(n, bool)), ("initial_is_router_top", top == k),
                         ("initial_not_router_top", top != k)):
        report[cohort] = table = {}
        for length in (0, 1, 2, 4, 8, 16):
            risk = mask & (~curve[:, length-1].astype(bool) if length else True)
            if not risk.any():
                continue
            def mass(v):
                return np.bincount(g, weights=risk*v) / sizes
            den = mass(np.ones(n))
            d = w @ den
            ok = d > 0
            row = dict(frames=int(risk.sum()), logs=int((den > 0).sum()), resamples=int(ok.sum()))
            options = dict(retry_fresh=same, switch_random=other, switch_best_router=y[i, alt])
            if length < 16:
                # Cumulative event at step length+1 equals first hit at that step on risk.
                options["retry_next"] = curve[:, length]
            for tag, v in options.items():
                num = mass(v)
                delta = num - mass(same)
                row[tag] = dict(frame_mean=float(v[risk].mean()), log_conditional=float(num.sum()/den.sum()),
                                minus_fresh=float(delta.sum()/den.sum()),
                                interval=(np.quantile((w[ok] @ delta) / d[ok], [.025, .975]).tolist()
                                          if row["logs"] >= 2 and ok.any() else None))
            table[str(length)] = row
    return dict(n=n, source_logs=len(names), hit_counts=curve.sum(0).astype(int).tolist(),
                event="F, PDMS >= .90 and actual=request. One fresh slot after n prefix misses.",
                estimand="Condition log-equal scene mass on the event. Resample source logs. "
                         "Conditional on fitted crossfold models, no refit. Random switch averages seven alternatives.",
                cohorts=report)


def load(folder):
    sample = json.loads((Path(os.environ["PILOT82"])/"samples.json").read_text())
    rows = _index(sample)[0]["train"]
    parts = []
    owner = {}
    for fold in range(8):
        with np.load(folder/f"crossfit-{fold}"/"held.npz", allow_pickle=False) as f:
            part = {k: f[k] for k in ("ids", "prob", "selected", "curve", "y")}
            parts.append(part)
        for i in part["ids"]:
            if owner.setdefault(_log(rows[i][0]), fold) != fold:
                raise ValueError("Split source log")
    a = {k: np.concatenate([v[k] for v in parts]) for k in parts[0]}
    ids = a["ids"]
    assert len(rows) == 718 and np.array_equal(np.sort(ids), np.arange(718))
    expected = [np.random.default_rng(116300+i).integers(8) for i in ids]
    np.testing.assert_array_equal(a["selected"], expected)
    result = measure(a["y"], a["prob"], a["selected"], a["curve"], [_log(rows[i][0]) for i in ids])
    assert [result["hit_counts"][j-1] for j in (1,2,4,8,16)] == [50,60,75,82,93]
    return result


def self_test():
    y = np.zeros((5, 8), bool)
    y[:, 1] = True
    y[0, 0] = True
    p = np.broadcast_to([.7, .3, 0., 0., 0., 0., 0., 0.], y.shape)
    curve = np.zeros((5, 16), bool)
    curve[0] = True
    curve[1, 1:] = True
    t = measure(y, p, np.zeros(5, int), curve, np.array([0, 0, 1, 1, 2]))
    a = t["cohorts"]["all"]["1"]
    assert a["frames"] == 4 and a["switch_best_router"]["minus_fresh"] == 1
    np.testing.assert_allclose(a["switch_random"]["minus_fresh"], 1/7)
    assert a["retry_next"]["frame_mean"] == .25 and a["retry_next"]["log_conditional"] == .2
    assert "retry_next" not in t["cohorts"]["all"]["16"]
    json.dumps(t, allow_nan=False)
    print("OOF independent retry, random switch and conditional weights passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif not args.work or not __debug__:
        parser.error("Pass the original directory containing crossfit-{0..7} without python -O")
    else:
        print(json.dumps(load(args.work), indent=2, allow_nan=False))
