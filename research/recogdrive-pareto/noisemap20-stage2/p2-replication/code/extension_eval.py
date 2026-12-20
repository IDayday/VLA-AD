"""Paired comparisons across objectives and two separate sets of driving logs."""

import argparse
import json
from pathlib import Path
import numpy as np
from held_contrasts import curves, summary, bootstrap, ARMS, READOUTS


def difference(a, b, steps, n):
    ci = bootstrap(n)
    np.testing.assert_array_equal(a[0], b[0])
    out = {}
    for label, change in [
        ("end", a[-1] - b[-1]),
        ("area", np.trapz(a - b, x=steps, axis=0) / steps[-1]),
    ]:
        by = {}
        for j, mode in enumerate(READOUTS):
            arms = {}
            for k, key in enumerate(ARMS):
                d = change[:, j, k] - change[:, j, 0]
                arms[key] = dict(
                    D0=ci(change[0, j, k]),
                    neg=ci(change[1, j, k]),
                    D0_allocation=ci(d[0]),
                    neg_allocation=ci(d[1]),
                    interaction=ci(d[0] - d[1]),
                )
            by[mode] = arms
        out[label] = by
    return out


def run(root, old, arms):
    work = root / "extension-results"
    work.mkdir(exist_ok=True)
    methods = dict(fixed="fixed", relative="relative", bounded="bounded")
    for name, bank, fold, nframes, keys in [
        ("original", old, 2, 256, [91, 137]),
        ("confirm", root / "extra100" / "extra", 3, 620, [383113, 383117]),
    ]:
        values = {}
        for target in arms:
            dat, steps, n = curves(root / methods[target], bank, 1600, fold, keys, True)
            values[target] = dat
            if name == "confirm" or target == "bounded":
                rep = summary(dat, steps, n, nframes, keys)
                (work / f"{target}-{name}.json").write_text(
                    json.dumps(rep, indent=2, allow_nan=False) + "\n"
                )
                sub = rep["contrasts"]["end"]["sample"]["balanced"]
                print(
                    name,
                    target,
                    {
                        k: np.round(sub[k]["R"], 3).tolist()
                        for k in (
                            "D0_vs_iid",
                            "neg_vs_iid",
                            "interaction",
                            "D0_vs_start",
                        )
                    },
                )
        for a, b in [("relative", "fixed"), ("bounded", "relative")]:
            if a in values and b in values and (a != "relative" or name != "original"):
                d = difference(values[a], values[b], steps, n)
                (work / f"{a}-vs-{b}-{name}.json").write_text(
                    json.dumps(d, indent=2, allow_nan=False) + "\n"
                )
                m = d["end"]["sample"]["balanced"]
                print(
                    a,
                    b,
                    name,
                    {
                        k: np.round(d["end"]["sample"]["iid"][k]["R"], 3).tolist()
                        for k in ["D0", "neg"]
                    },
                    {
                        k: np.round(m[k]["R"], 3).tolist()
                        for k in ["D0_allocation", "interaction"]
                    },
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("arms", nargs="+", choices=["fixed", "relative", "bounded"])
    run(**vars(p.parse_args()))
