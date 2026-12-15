"""Rebuild paired effects from the published per-session score sums, no training assets needed."""

import csv
from pathlib import Path
from collections import defaultdict

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "results"
METRICS = "PDMS NC DAC EP TTC C DDC".split()
N = 12146


def rows(file):
    with (HERE / file).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def matrices():
    tables = defaultdict(dict)
    counts = defaultdict(set)
    for r in rows("sessions.csv"):
        k, ix = r["model"], int(r["session"])
        assert ix not in tables[k]
        tables[k][ix] = [float(r[m]) for m in METRICS]
        counts[ix].add(int(r["scenes"]))
    assert set(counts) == set(range(44)) and all(len(x) == 1 for x in counts.values())
    weights = np.array([next(iter(counts[i])) for i in range(44)])
    assert weights.sum() == N
    mat = {k: np.array([z[i] for i in range(44)]) for k, z in tables.items()}
    scores = rows("scores.csv")
    assert len(scores) == len(mat) and len({r["model"] for r in scores}) == len(mat)
    for r in scores:
        np.testing.assert_allclose(
            mat[r["model"]].sum(0) / N,
            [float(r[m]) for m in METRICS],
            atol=1e-8,
            rtol=0,
        )
    return mat, weights


def comparisons():
    mat, w = matrices()
    rng = np.random.default_rng(20261213)
    draws = rng.multinomial(44, [1 / 44] * 44, 10000)
    denominator = draws @ w
    out = []

    def compare(group, key, a, b):
        delta = a - b
        lo, hi = np.percentile(
            (draws @ delta) / denominator[:, None], [2.5, 97.5], axis=0
        )
        rec = dict(
            group=group,
            contrast=key,
            mean_a=a[:, 0].sum() / N,
            mean_b=b[:, 0].sum() / N,
            positive_sessions=int((delta[:, 0] > 1e-6).sum()),
        )
        for i, m in enumerate(METRICS):
            rec.update({m: delta[:, i].sum() / N, "lo_" + m: lo[i], "hi_" + m: hi[i]})
        out.append(rec)

    for row in rows("joint.csv"):
        name = f"{row['route']}/{row['joint']}"
        compare("joint_head", name, mat[name + "/full"], mat[name + "/base"])
    for route, ref in [("C2", 3000), ("E170", 7263)]:
        for step in [9684, 11298]:
            compare(
                "time",
                f"{route}: {step} - {ref}",
                mat[f"{route}/{step}/full"],
                mat[f"{route}/{ref}/full"],
            )
    for k in sorted(mat):
        if not k.endswith("/control") or k.startswith("budget/"):
            continue
        name = k.rsplit("/", 1)[0]
        z = {
            m: mat[name + "/" + m]
            for m in ["control", "reserve", "boundary", "joint", "base"]
        }
        for m in ["control", "reserve", "boundary", "joint"]:
            compare("local_vs_base", name + "/" + m, z[m], z["base"])
            if m != "control":
                compare("local_vs_control", name + "/" + m, z[m], z["control"])
        compare(
            "local_interaction",
            name,
            z["joint"] - z["reserve"],
            z["boundary"] - z["control"],
        )
    for n in [8192, 32768]:
        # Average score differences on the SAME sessions. Never pool or ensemble predictions.
        avg = {
            m: np.mean([mat[f"C2_15000/{n}/{s}/{m}"] for s in (90312, 90313, 90314)], 0)
            for m in ("base", "control", "reserve", "boundary", "joint")
        }
        for m in ("reserve", "boundary", "joint"):
            compare("mean_of_3", f"{n}/{m}", avg[m], avg["control"])
        compare(
            "mean_interaction",
            str(n),
            avg["joint"] - avg["reserve"],
            avg["boundary"] - avg["control"],
        )
    offsets = {}
    for n in (8192, 32768):
        for u in (320, 1280):
            key = f"C2_15000/{n}/90312" if u == n * 10 // 256 else f"budget/{n}/{u}"
            a, b = mat[key + "/reserve"], mat[key + "/control"]
            compare("budget", f"{n}/{u}", a, b)
            offsets[n, u] = a - b
    for u in (320, 1280):
        compare("coverage_interaction", str(u), offsets[32768, u], offsets[8192, u])
    for n in (8192, 32768):
        compare("steps_interaction", str(n), offsets[n, 1280], offsets[n, 320])
    for a, b in [
        ("Relative", "Adaptive"),
        ("Adaptive", "G1"),
        ("Combined", "Adaptive"),
        ("G1", "NoPref"),
        ("Split", "N16"),
    ]:
        compare("pilot", a + " - " + b, mat["pilot/" + a], mat["pilot/" + b])
    compare(
        "unequal_budget",
        "A1B1 - N16, raw",
        mat["A1B1/8192/90312/base"],
        mat["pilot/N16"],
    )
    compare(
        "unequal_budget",
        "A1B1 - N16, control",
        mat["A1B1/8192/90312/control"],
        mat["N16/8192/90312/control"],
    )
    compare(
        "unequal_budget",
        "best frozen - best joint",
        mat["C2_15000/32768/90314/reserve"],
        mat["C2/9684/full"],
    )
    return out


if __name__ == "__main__":
    records = comparisons()
    with (HERE / "effects.csv").open("w", encoding="utf-8", newline="") as f:
        dest = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        dest.writeheader()
        for r in records:
            dest.writerow(
                {k: f"{v:.9f}" if isinstance(v, float) else v for k, v in r.items()}
            )
    print(
        f"Rebuilt {len(records)} paired contrasts, 44 acquisition sessions, {N} scenarios."
    )
