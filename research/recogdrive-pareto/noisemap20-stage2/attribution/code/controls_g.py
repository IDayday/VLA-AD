"""Paired frozen-request and independent-draw analyses for the generator test."""

import argparse
import json
from pathlib import Path
import numpy as np
from audit import validate, paired
from summary_h import sha, write, measures
from paired_control import report as original

ROUTES = ["D0", "FullFP", "H3"]
SCALES = (
    "S",
    "F",
    "H",
    "FH",
    "FHS",
    "FHP",
    "matched90",
    "P",
    "NC",
    "DAC",
    "TTC",
    "R",
    "pass_progress_loss",
    "matched_progress_loss",
    "miss_near",
    "miss_far",
)
WEIGHTS = {}


def ci(x, logs, scale=100):
    # Identical resampling to audit.summary. Reuse the same weights per log count.
    _, i = np.unique(logs, return_inverse=True)
    i = i.ravel()
    m = int(i.max()) + 1
    A = np.column_stack([np.reshape(v, (len(i), -1)).mean(1) for v in x.values()])
    assert np.isfinite(A).all()
    L = np.stack([A[i == j].mean(0) for j in range(m)])
    if m not in WEIGHTS:
        ix = np.random.default_rng(1957).integers(m, size=(10000, m))
        WEIGHTS[m] = np.array([np.bincount(t, minlength=m) for t in ix]) / m
    lo, hi = np.quantile(WEIGHTS[m] @ L, [0.025, 0.975], axis=0)
    return dict(zip(x, (np.stack([L.mean(0), lo, hi], 1) * scale).tolist()))


def diff(a, b):
    assert a.keys() == b.keys()
    return {k: np.asarray(a[k], float) - np.asarray(b[k], float) for k in a}


def mask_mean(rows, w):
    take = w.any(1)
    n = w.sum(1)
    out = {k: ((v * w).sum(1)[take] / n[take]) for k, v in rows.items()}
    return out, take


def pairs(x, w):
    n = w.sum(-1)
    v = (x * w).sum(-1)
    return (v * (v - 1) / np.maximum(n * (n - 1), 1))[n >= 2]


def panel(root, j):
    p = root / "frozen" / f"panel-{j}.npz"
    x = json.loads((root / "frozen/index.json").read_bytes())[j]
    assert sha(p) == x["frozen"]
    with np.load(p) as f:
        a = dict(f)
    assert a["routes"].tolist() == ROUTES
    assert (a["high"] <= a["passed"]).all() and (a["passed"] <= a["witnessed"]).all()
    return a


def scored(root, j, a, arm, e):
    d = root / "g19/eval" / str(e) / arm
    p = d / f"score-{j}.npz"
    meta = json.loads((d / "scores.json").read_bytes())[j]
    assert meta["score_file"] == sha(p) and meta["keys"] == a["keys"].tolist()
    with np.load(p) as t:
        assert t["weights"] == meta["weights"] and t["frozen"] == meta["frozen"]
        assert t["code"] == sha(Path(__file__).with_name("score_g.py"))
        np.testing.assert_array_equal(t["ids"], a["ids"])
        y = t["y"]
        near = t["near"]
        geo = t["geo"]
    assert y.shape == (len(a["logs"]), 145 + 3 * len(a["keys"]), 9)
    np.testing.assert_array_equal(geo[..., 4], y[..., 8])
    validate(y[..., :7], y[..., 7].astype(bool), y[..., 8])
    return dict(y=y, near=near, geo=geo, meta=meta)


def fixed(a, data):
    y = data["y"][:, :16].reshape(-1, 2, 8, 9)
    s, nc, dac, p, ttc, c, d, f, actual = np.moveaxis(y, -1, 0)
    h = actual == np.arange(8)
    m = h & f.astype(bool)
    high = m & (s >= 0.90)
    near = data["near"][:, :16].reshape(-1, 2, 8)
    np.testing.assert_allclose(s * m, (7 * m + 5 * m * p) / 12, atol=1e-6)
    v = dict(
        S=s,
        F=f,
        H=h,
        FH=m,
        FHS=m * s,
        FHP=m * p,
        matched90=high,
        P=p,
        NC=nc,
        DAC=dac,
        TTC=ttc,
        R=f * s,
        pass_progress_loss=(1 - s) * f,
        matched_progress_loss=(1 - s) * m,
        miss_near=~h & near,
        miss_far=~h & ~near,
        near=near,
        miss_high=~h & (f > 0) & (s >= 0.9),
    )
    v = {k: x.mean(1) for k, x in v.items()}
    v.update(stable=m.all(1), stable90=high.all(1))
    groups = dict(
        all=np.ones_like(a["passed"], bool),
        witnessed=a["witnessed"],
        passed=a["passed"],
        high=a["high"],
        without_pass=~a["passed"],
        without_witness=~a["witnessed"],
        pass_below90=a["passed"] & ~a["high"],
    )
    groups.update(
        {
            f"class_{k}": np.broadcast_to(np.arange(8) == k, (len(m), 8))
            for k in range(8)
        }
    )
    results = {}
    for label, w in groups.items():
        w = w.astype(bool)
        rows, take = mask_mean(v, w)
        multi = w.sum(1) >= 2
        dual = {}
        for name, ok in (("both", m), ("both90", high)):
            dual[name] = np.column_stack([pairs(ok[:, k], w) for k in range(2)])
            dual["stable_" + name] = pairs(ok.all(1), w)
        results[label] = (rows, take, dual, multi, w.sum(1))
    ref = original(actual, f, a["witnessed"], a["logs"])
    rows, take, dual, multi, w = results["witnessed"]
    q = ci(dual, a["logs"][multi])
    for k, b in [("both", "both_correct"), ("stable_both", "stable_pair")]:
        np.testing.assert_allclose(q[k][0], ref["paired"][b] * 100)
    return results


def count_classes(a, data):
    outputs = {}
    for label, start in [("prior", 17), ("cycle", 81)]:
        y = data["y"][:, start : start + 64]
        h = y[..., 8] == a["control"][:, start : start + 64]
        f = y[..., 7] > 0
        cls = np.eye(8, dtype=bool)[y[..., 8].astype(int)]
        assert h.shape == (len(a["logs"]), 64)
        for r in (8, 16, 32, 64):
            for suffix, ok in [
                ("F", f),
                ("FH", f & h),
                ("F90", f & (y[..., 0] >= 0.9)),
                ("FH90", f & h & (y[..., 0] >= 0.9)),
            ]:
                found = (cls[:, :r] & ok[:, :r, None]).any(1)
                outputs[f"{label}_{r}_{suffix}"] = found.sum(1)
                if suffix == "FH90" and r == 64:
                    outputs[label + "_64_FH90_witnessed"] = (found & a["high"]).sum(1)
                    outputs[label + "_64_FH90_other"] = (found & ~a["high"]).sum(1)
    for k in list(outputs):
        if k.startswith("cycle_"):
            name = k[6:]
            outputs["cycle_minus_prior_" + name] = outputs[k] - outputs["prior_" + name]
    return outputs


def direct(a, data):
    out = {}
    y = data["y"][:, 145:].reshape(len(a["logs"]), 3, -1, 9)
    near = data["near"][:, 145:].reshape(len(a["logs"]), 3, -1)
    for i, k in enumerate(ROUTES):
        v = measures(y[:, i], a["route"][:, i], a["route"][:, 0])
        h = v["H"].astype(bool)
        v.update(miss_near=~h & near[:, i], miss_far=~h & ~near[:, i])
        out[k] = {k: v[k] for k in SCALES}
    return out


def describe(a, table, coverage, routes, baseline=None):
    g = a["logs"]
    groups = {}
    for label, (y, take, v, multi, count) in table.items():
        if baseline is not None:
            z, r, u, m, cnt = baseline[0][label]
            assert (
                np.array_equal(r, take)
                and np.array_equal(m, multi)
                and np.array_equal(cnt, count)
            )
            y = diff(y, z)
            v = diff(v, u)
        groups[label] = dict(
            frames=int(take.sum()),
            logs=len(set(g[take])),
            requests=int(count.sum()),
            paired_frames=int(multi.sum()),
            paired_logs=len(set(g[multi])),
            directed_pairs=int((count * (count - 1)).sum()),
            single=ci(y, g[take]) if take.any() else None,
            pair=ci(v, g[multi]) if multi.any() else None,
        )
    if baseline is not None:
        coverage = diff(coverage, baseline[1])
        routes = {k: diff(v, baseline[2][k]) for k, v in routes.items()}
    return dict(
        groups=groups,
        coverage=ci(coverage, g, 1),
        direct={k: ci(v, g) for k, v in routes.items()},
    )


def cells(a, d0, d1):
    base = d0["y"]
    new = d1["y"]
    g = a["logs"]
    z = a["route"]
    data = {}
    for label, start, stop, req in [("fixed", 0, 16, a["control"][:, :16])] + [
        (k, 145 + i * len(a["keys"]), 145 + (i + 1) * len(a["keys"]), z[:, i, None])
        for i, k in enumerate(ROUTES)
    ]:

        def part(data):
            x = data[:, start:stop]
            return x[..., 0], x[..., 7] > 0, x[..., 8] == req

        old = part(base)
        dst = part(new)
        details = paired(old, dst, g)
        for name, prev, curr in [
            ("near", d0["near"][:, start:stop], d1["near"][:, start:stop]),
            (
                "near_miss",
                d0["near"][:, start:stop] & ~old[2],
                d1["near"][:, start:stop] & ~dst[2],
            ),
        ]:
            stats = {}
            for i in range(2):
                for j in range(2):
                    m = (prev == i) & (curr == j)
                    stats[f"{name}_{i}{j}_mass"] = m
                    stats[f"{name}_{i}{j}_delta_S"] = m * (dst[0] - old[0])
            details.update(ci(stats, g))
        data[label] = details
    return data


def render(root, dest, j, arm, e):
    a = panel(root, j)
    dest = dest / str(len(a["logs"])) / str(e)
    dest.mkdir(exist_ok=True, parents=True)

    def read(arm, e):
        d = scored(root, j, a, arm, e)
        return d, (fixed(a, d), count_classes(a, d), direct(a, d))

    d, v = read(arm, e)
    write(dest / (arm + ".json"), dict(meta=d["meta"], **describe(a, *v)))
    for prev in ["G50"] + ["G0", "G1"][: int(arm[1:])] if arm != "G50" else []:
        u, b = read(prev, 50 if prev == "G50" else e)
        write(
            dest / (arm + "-minus-" + prev + ".json"),
            dict(cells=cells(a, u, d), **describe(a, *v, baseline=b)),
        )
    print(j, arm, e, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("arm", choices=["G50", "G0", "G1", "G2"])
    p.add_argument("e", type=int, choices=[50, 55, 60])
    v = p.parse_args()
    assert (v.e == 50) == (v.arm == "G50")
    for j in (0, 1):
        render(v.root, v.dest, j, v.arm, v.e)
