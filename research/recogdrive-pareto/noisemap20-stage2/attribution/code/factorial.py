"""Conditional and averaged contributions from actual single-action rollouts only."""

import argparse
from pathlib import Path
import numpy as np
from controls_g import ROUTES, ci, diff, panel, scored, direct
from summary_h import write
from audit import paired


def decompose(cells, g):
    a, b, c, d = cells
    j0 = diff(b, a)
    j1 = diff(d, c)
    i0 = diff(c, a)
    i1 = diff(d, b)
    data = dict(
        route_G0=j0,
        route_G2=j1,
        generator_FullFP=i0,
        generator_H3=i1,
        route={k: (j0[k] + j1[k]) / 2 for k in a},
        generator={k: (i0[k] + i1[k]) / 2 for k in a},
        interaction=diff(i1, i0),
        total=diff(d, a),
    )
    for k in a:
        np.testing.assert_allclose(
            data["route"][k] + data["generator"][k], data["total"][k], atol=1e-10
        )
        np.testing.assert_allclose(data["interaction"][k], j1[k] - j0[k], atol=1e-10)
    return {k: ci(v, g) for k, v in data.items()}


def render(root, dest, j, e):
    a = panel(root, j)
    g = a["logs"]
    d = dest / str(len(g)) / str(e)
    d.mkdir(exist_ok=True, parents=True)
    reads = {
        t: direct(a, scored(root, j, a, t, 50 if t == "G50" else e))
        for t in ("G50", "G0", "G1", "G2")
    }
    report = {}
    for t, v in reads.items():

        def cell(name):
            labels = v[name]
            return labels["S"], labels["F"] > 0, labels["H"] > 0

        report[t] = {"mean": {k: ci(obs, g) for k, obs in v.items()}}
        for x, b in (("H3", "FullFP"), ("FullFP", "D0"), ("H3", "D0")):
            report[t][x + "-minus-" + b] = {
                "difference": ci(diff(v[x], v[b]), g),
                "cells": paired(cell(b), cell(x), g),
            }
            r = a["route"]
            same = r[:, ROUTES.index(x)] == r[:, ROUTES.index(b)]
            for k in ("S", "FH", "FHS", "FHP", "F", "P"):
                np.testing.assert_allclose(
                    v[x][k][same], v[b][k][same], atol=1e-6, rtol=0
                )
    write(d / "route-by-generator.json", report)
    cells = [reads[t][k] for t in ("G0", "G2") for k in ("FullFP", "H3")]
    comp = decompose(cells, g)
    switched = a["route"][:, 1] != a["route"][:, 2]
    report = dict(
        frames=len(g),
        logs=len(set(g)),
        epoch=e,
        primary=e == 60,
        keys=a["keys"].tolist(),
        switched_frames=int(switched.sum()),
        switched_logs=len(set(g[switched])),
        all=comp,
        switched=decompose(
            [{k: v[switched] for k, v in row.items()} for row in cells], g[switched]
        ),
    )
    write(d / "factorial.json", report)
    for k, t in comp.items():
        print(j, e, k, *[round(t[m][0], 3) for m in ("S", "F", "FH", "FHS")])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("e", type=int, choices=[55, 60])
    args = p.parse_args()
    for j in (0, 1):
        render(args.root, args.out, j, args.e)
