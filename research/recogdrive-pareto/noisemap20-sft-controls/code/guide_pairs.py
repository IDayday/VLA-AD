"""Evaluate paired held-out contrasts for the already-computed D10 interventions."""
from pathlib import Path
import argparse
import numpy as np
from primary import intervals, delta, save, root, read, group, witness


def paired(e):
    d = root / f"guide{e}"
    order = ["0", "0.5", "1", "1.5", "2", "3"] + [
        s + str(t) for t in [80, 60, 40, 20, 0] for s in ["only", "omit"]
    ]
    base = read(d / "guidance.json")
    data = []
    for i in range(512):
        with np.load(d / f"score{i}.npz", allow_pickle=False) as z:
            data.append({k: z[k] for k in ["fold", "turn", "i", "s", "f", "y"]})
    x = {k: np.stack([v[k] for v in data]) for k in data[0]}
    result = {}
    for turn, tag in enumerate(["natural", "turn"]):
        mask = (x["turn"] == turn) & (x["fold"] == 2)
        rows = x["i"][mask]
        assert len(rows) == len(set(rows)) == [256, 64][turn]
        g = group[rows]
        w = witness[rows]
        m = w.sum(1)
        keep = m >= 2
        den = np.maximum(1, m * (m - 1))

        def by_log(values, use):
            return {
                int(log): float(values[(g == log) & use].mean())
                for log in np.unique(g[use])
            }

        stats = {}
        for j, a in enumerate(order):
            f = x["f"][mask, j]
            ok = f[:, :16].reshape(-1, 2, 8)
            y = x["y"][mask, j, :16].reshape(-1, 2, 8)
            match = (y == np.arange(8)) & ok & w[:, None]
            c = match.sum(2)
            stable = match.all(1).sum(1)
            both = (c * (c - 1)).mean(1) / den
            pair = stable * (stable - 1) / den
            solo = x["s"][mask, j, 16]
            everything = np.ones(len(g), bool)
            stats[a] = dict(
                both_correct=by_log(both, keep),
                stable_pair=by_log(pair, keep),
                request_F=by_log(ok.mean((1, 2)), everything),
                PDMS=by_log(solo[:, 0], everything),
                F=by_log(f[:, 16], everything),
                progress=by_log(solo[:, 3], everything),
            )
            ref = base["layers"][f"2-{turn}"][a]
            for key, values in stats[a].items():
                target = (
                    ref["control"]["paired"][key]
                    if key in ["both_correct", "stable_pair"]
                    else ref["request_F"]
                    if key == "request_F"
                    else ref["solo"][key]
                )
                np.testing.assert_allclose(
                    np.mean(list(values.values())), target, atol=1.0e-10
                )
        result[tag] = {
            a: intervals(delta(v, stats["1"])) for a, v in stats.items() if a != "1"
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--epoch", type=int, default=20)
    args = p.parse_args()
    v = paired(args.epoch)
    save(args.out, "guide-paired", v)
    print(v["natural"]["omit20"])
