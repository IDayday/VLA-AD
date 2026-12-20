"""Paired rollout-noise ablation. Use identical evaluation scenarios, routes, noise and score."""

from pathlib import Path
import argparse
import json
import numpy as np
from analyze_pools import part, GROUP, SUP
from contrasts import digest, intervals
from evaluate_pilot import summarize

ARMS = ("A", "B", "D0")
STEPS = (32, 64, 128, 160, 192)


def diff(a, b):
    return {k: v.astype(float) - b[k] for k, v in a.items() if k in b}


def one(folder, name, step, fold):
    path = folder / "eval" / f"{name}-{step}-{fold}-metrics.npz"
    with np.load(path) as data:
        ids, keys, z, sc = [data[k] for k in ("ids", "keys", "z", "score")]
    v, nc, d, ep, ttc, comfort, direction, f, y = np.moveaxis(sc.astype(float), -1, 0)
    assert sc.shape == (len(ids), len(keys), 9)
    np.testing.assert_array_equal(f, (sc[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1))
    np.testing.assert_allclose(
        v, nc * d * (ep * 5 + 5 * ttc + 2 * comfort) / 12, atol=1e-6
    )
    tab = dict(
        PDMS=v,
        NC=nc,
        DAC=d,
        progress=ep,
        TTC=ttc,
        comfort=comfort,
        DDC=direction,
        F=f,
        R=v * f,
        F90=f * (v >= 0.9),
    )
    if name == "D0":
        tab["M"] = f * (y == z[:, None])
        tab["MP"] = tab["M"] * ep
    return ids, keys, z, tab, digest(path)


def contrast(tables, estimate):
    out = {}
    for a in ARMS:
        out[a + "_treatment"] = estimate(diff(tables["low" + a], tables["base" + a]))
    for b in ("A", "B"):
        x = diff(tables["lowD0"], tables["low" + b])
        y = diff(tables["baseD0"], tables["base" + b])
        out["low_vs_" + b] = estimate(x)
        out["base_vs_" + b] = estimate(y)
        out["interaction_vs_" + b] = estimate(diff(x, y))
    return out


def singles(root, base, fold):
    summary = summarize(root, [f"{a}-{s}" for a in ARMS for s in (0, *STEPS)], fold)
    seen = {}
    tables = {}
    for step in STEPS:
        tab = {}
        for a in ARMS:
            for k, folder in (("low", root), ("base", base)):
                rows, keys, z, values, sha = one(folder, a, step, fold)
                if a not in seen:
                    seen[a] = z.copy()
                np.testing.assert_array_equal(seen[a], z)
                if not tables and not tab:
                    ids = rows
                    ci = intervals(GROUP[ids])[0]
                np.testing.assert_array_equal(ids, rows)
                np.testing.assert_array_equal(keys, summary["keys"])
                tab[k + a] = values
        tables[step] = contrast(tab, lambda d: {k: ci(v) for k, v in d.items()})
    summary["changes"] = tables
    print(
        summary["frames"],
        "PDMS change",
        {k: np.round(v["PDMS"], 3).tolist() for k, v in tables[128].items()},
    )
    return summary


def controls(root, base, sub, n):
    tab = {}
    inputs = {}
    for a in ARMS:
        for k, folder in (("low", root), ("base", base)):
            path = folder / sub / (a + "-128")
            rows, pi, x = part(path, 0, n)
            if not tab:
                ids = rows
            np.testing.assert_array_equal(ids, rows)
            if k == "low":
                route = pi
            else:
                np.testing.assert_allclose(route, pi, rtol=1.0e-5, atol=1.0e-6)
            inputs[k + a] = digest(path / "private.npz")
            tab[k + a] = x
    g = GROUP[ids]
    valid = SUP[ids].sum(1) >= 2
    allci, pair = intervals(g)[0], intervals(g[valid])[0]

    def report(t):
        return {
            k: (
                np.array((pair if k.startswith(("stable", "pair")) else allci)(v))
                / (100.0 if "_classes" in k else 1.0)
            ).tolist()
            for k, v in t.items()
        }

    out = dict(
        frames=n,
        logs=len(set(g)),
        eligible=int(valid.sum()),
        inputs=inputs,
        policies={k: report(x) for k, x in tab.items()},
        changes=contrast(tab, report),
    )
    print(
        n,
        "control change",
        np.round(out["changes"]["D0_treatment"]["stable"], 3).tolist(),
    )
    return out


def check(root, base, arm):
    def read(d):
        return json.loads((d / "public" / (arm + ".json")).read_bytes())

    x, y = read(root), read(base)
    a, b = [r["config"].copy() for r in (x, y)]
    c, e = [d.pop("settings").copy() for d in (a, b)]
    assert a == b
    key = "grpo_min_sampling_denoising_std"
    assert c.pop(key) == 0.01 and e.pop(key) == 0.04
    assert c.pop("teacher_min_sampling_denoising_std") == 0.04
    assert c.pop("tuning") == digest(Path(__file__).with_name("protocol.md"))
    assert c.pop("intervention") == digest(Path(__file__).with_name("paired_floor.py"))
    assert c == e
    ends = {}
    for step in STEPS:
        t, u = [d["aggregate"][str(step)] for d in (x, y)]
        assert t["rl_calls"] == u["rl_calls"] == step * 1024
        ends[step] = {
            k: v - u["mean"][k] for k, v in t["mean"].items() if k in u["mean"]
        }
    return ends


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    a = p.parse_args()
    doc = dict(
        train={k: check(a.root, a.base, k) for k in ARMS},
        control=[
            controls(a.root, a.base, k, n) for k, n in (("pools", 256), ("repeat", 992))
        ],
    )
    for i in range(2):
        s = singles(a.root, a.base, i)
        (a.root / f"single-{i}.json").write_text(
            json.dumps(s, separators=(",", ":"), allow_nan=False) + "\n"
        )
    (a.root / "report.json").write_text(
        json.dumps(doc, indent=2, allow_nan=False) + "\n"
    )
