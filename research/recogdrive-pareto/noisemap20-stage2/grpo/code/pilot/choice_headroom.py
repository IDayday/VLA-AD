"""Cross-fit class ranking on rotation samples. Outcome access is diagnostic only."""

import argparse
import json
from pathlib import Path
import numpy as np
from analyze_pools import GROUP, SUP, P1
from contrasts import intervals, digest


def read(folder, tag):
    path = folder / tag / "private.npz"
    if tag == "D0-0" and folder.name == "pools":
        path = P1 / "curves" / "50" / "D0-19" / "private.npz"
    with np.load(path) as v:
        keep = np.where((v["fold"] == 2) & (v["turn"] == 0))[0]
        keep = keep[np.argsort(v["row"][keep])]
        ids, pi, s, y, f = [v[k][keep] for k in ["row", "pi", "score", "y", "F"]]
    conditional = s.shape[1] == 145
    assert s.shape[1] in (81, 145)
    j = 81 if conditional else 17
    n = len(ids)
    val = s[:, j:, 0].reshape(n, 8, 8)
    good = f[:, j:].reshape(n, 8, 8).astype(bool)
    out = dict(
        PDMS=val,
        F=good,
        R=val * good,
        progress=s[:, j:, 3].reshape(n, 8, 8),
        NC=s[:, j:, 1].reshape(n, 8, 8),
    )
    if conditional:
        same = y[:, j:].reshape(n, 8, 8) == np.arange(8)
        out.update(M=same * good, MR=same * good * val, match=same)
    return ids, pi, out, digest(path)


def evaluate(folder, tag):
    ids, pi, table, sha = read(folder, tag)
    n = len(ids)
    assert "M" in table and n in (256, 992)
    ci, _ = intervals(GROUP[ids])
    i = np.arange(n)[:, None]
    k = np.arange(8)[None]
    orig = pi.argmax(-1)
    supported = SUP[ids].astype(bool)

    def pick(mu):
        best = mu.max(-1, keepdims=True)
        return np.where(mu == best, pi, -1.0).argmax(-1)

    def judge(z):
        return {m: a[i, k, z] for m, a in table.items()}

    draws = {"original": judge(orig[:, None])}
    options = {}
    for key in ("PDMS", "R", "MR"):
        p = table[key]
        for block in [1, 4]:
            z = np.full((n, 8), -1)
            for fold in range(0, 8, block):
                exclude = (np.arange(8) >= fold) & (np.arange(8) < fold + block)
                mu = p[:, ~exclude].mean(1)
                z[:, exclude] = pick(mu)[:, None]
            assert (z >= 0).all()
            name = key + "-" + str(8 - block)
            draws[name] = judge(z)
            options[name] = dict(
                switch=ci(z != orig[:, None]), supported=ci(supported[i, z])
            )
        draws[key + "-reuse"] = judge(pick(p.mean(1))[:, None])
    for other in ["A-128", "B-128"]:
        sibling, _, t, _ = read(folder, other)
        np.testing.assert_array_equal(sibling, ids)
        draws[other] = {key: v.mean(2) for key, v in t.items()}
    summary = {
        name: {key: ci(val) for key, val in metrics.items()}
        for name, metrics in draws.items()
    }
    pairs = {}
    for name, m in draws.items():
        if name in ("A-128", "B-128") or name.endswith("reuse"):
            continue
        for other in ["original", "A-128", "B-128"]:
            if name == other:
                continue
            q = draws[other]
            pairs[name + "_vs_" + other] = {
                key: ci(v.astype(float) - q[key]) for key, v in m.items() if key in q
            }
    return dict(
        source=sha,
        frames=n,
        logs=len(set(GROUP[ids])),
        scores=summary,
        pairs=pairs,
        ranking=options,
    )


def run(root, arms):
    out = {}
    for name in arms:
        out[name] = [evaluate(root / area, name) for area in ("pools", "repeat")]
        for panel in out[name]:
            print(
                name,
                panel["frames"],
                [
                    (
                        k,
                        round(v["PDMS"][0], 2),
                        round(v["R"][0], 2),
                        round(v.get("M", [0])[0], 2),
                    )
                    for k, v in panel["scores"].items()
                    if k
                    in [
                        "original",
                        "PDMS-7",
                        "PDMS-reuse",
                        "R-7",
                        "MR-7",
                        "A-128",
                        "B-128",
                    ]
                ],
            )
    (root / "headroom.json").write_text(
        json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("arms", nargs="+")
    a = p.parse_args()
    run(a.root, a.arms)
