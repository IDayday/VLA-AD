"""Run with Python and NumPy only. No sample keys or model files needed."""

from pathlib import Path
import csv, hashlib, json
from statistics import NormalDist
import numpy as np
from functools import lru_cache

P = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(f):
    return json.loads((P / f).read_text())


def table(f):
    with (P / f).open() as src:
        return list(csv.DictReader(src))


def equal(a, b):
    np.testing.assert_allclose(a, b, atol=1e-11, rtol=1e-9)


@lru_cache(None)
def weights(n):
    return np.random.default_rng(190024).multinomial(n, np.ones(n) / n, 5000)


def paired(p):
    if isinstance(p, dict):
        if "sums" in p and "ci" in p:
            n, y = np.array(p["sums"]).T
            assert p["logs"] == len(n) and p["n"] == n.sum()
            w = weights(len(n))
            equal(y.sum() / n.sum(), p["mean"])
            equal(np.percentile((w @ y) / (w @ n), [2.5, 97.5]), p["ci"])
            return 1
        return sum(paired(z) for z in p.values())
    return 0


def verify():
    if not __debug__:
        raise ValueError("Enable assertions")
    files = (P / "files.sha256").read_text().splitlines()
    for line in files:
        h, file = line.split("  ", 1)
        assert h == sha(P / file), file
    meta = read("manifest.json")
    assert all(sha(P / "src" / k) == v for k, v in meta["code"].items())
    assert meta["plan"] == sha(P / "PLAN.md")
    assert read("cohort_digest.json")["source"] == meta["source"]
    a = read("anchors.json")["natural"]
    assert (a["two_F"], a["union_distinct"], a["cross_only"]) == (907, 389, 32)
    v = read("flow.json") if (P / "flow.json").exists() else read("P1/flow.json")
    assert (
        v["screen"]["natural"]["eligible"] == 410
        and sum(r["all_points"] for r in v["solver"].values()) == 256
    )
    for desc in read("returns.json").values():
        cells = list(desc["cells"].values())
        assert sum(t["count"] for t in cells) == desc["paired_draw_seed_cells"] == 6144
        equal(sum(t["PDMS_points"] for t in cells), desc["PDMS_points"])
        equal(np.mean(desc["per_seed_PDMS_points"]), desc["PDMS_points"])
    c = read("P1/main_a.json")
    total = paired(c)
    controls = table("P1/controls.csv")
    curves = table("P1/feedback.csv")
    for k in c:
        actions = {r["method"]: r for r in controls if r["fold"] == k}
        assert len(actions) == 14
        for r in actions.values():
            equal(
                int(r["interior"]) / int(r["interior_n"]),
                np.mean(json.loads(r["seed"])),
            )
            assert int(r["interior_n"]) == int(r["frames"]) * 3 * 4 * 7
        acc = lambda m: int(actions[m]["interior"]) / int(actions[m]["interior_n"])
        equal(c[k]["joint"]["mean"], acc("relative") - acc("physical"))
        main = {
            r["method"]: float(r["actual"])
            for r in curves
            if r["fold"] == k and r["budget"] == "16"
        }
        for name, arm in [
            ("main", "physical"),
            ("project", "project"),
            ("dense", "dense"),
            ("solver", "solver"),
        ]:
            equal(c[k][name]["mean"], main["relative"] - main[arm])
    for r in curves:
        equal(np.mean(json.loads(r["seed"])), float(r["actual"]))
    b = read("P2/b1.json")
    total += paired(b)
    assert b["methods"]["reflectzero"]["losses"] == 0
    equal(b["methods"]["reflectzero"]["delta"]["mean"], 0.0)
    assert read("P2/margins.json")["new"]["n"] == b["methods"]["TT"]["losses"]
    for label in ["", "_unique", "partial"]:
        sub = "P2/partial/" if label == "partial" else "P2/"
        suffix = "" if label == "partial" else label
        res = read(sub + "identification" + suffix + ".json")
        total += paired(res)
        data = table(sub + "curves" + suffix + ".csv")
        for r in data:
            key = r["domain"] + r["position"]
            z = res if label == "partial" else res[key]
            selected = np.array(json.loads(r["directions"]))
            assert max(selected) <= int(r["dimension"])
            estimates = np.array(z["directions"])[selected]
            equal(json.loads(r["seed_gains"]), estimates)
            equal(float(r["gain"]), estimates.mean())
            if (
                r["method"] in ("direct", "aware", "short", "reference")
                and r["pairs"] == "256"
                and r["dimension"] == "64"
            ):
                equal(z[r["coupling"]][r["method"]]["mean"], estimates.mean())
        assert len(data) == 216 * (1 if label == "partial" else 3)
        for r in table(sub + "moments" + suffix + ".csv"):
            assert float(r["second"]) >= float(r["mean"]) ** 2 - 1e-9
    q = read("P2/bounds.json")
    g = NormalDist()
    for r in q["packing"]:
        equal(g.cdf(g.inv_cdf(1 / r["k"]) + (2 * r["rho"]) ** 0.5), r["upper"])
    for r in q["coverage"]:
        equal(r["hits"] / r["draws"], r["p"])
        assert r["p"] <= r["p_upper"] <= r["q0.01"] <= r["q0.05"] <= r["q0.2"]
        for v in [0.01, 0.05, 0.2]:
            equal(g.cdf(g.inv_cdf(r["p_upper"]) + (2 * v) ** 0.5), r["q" + str(v)])
    ledger = table("resources.csv")
    assert sum(int(r["plans"]) for r in ledger) == meta["driver_plans"] == 623552
    assert sum(int(r["confirmed"]) for r in ledger) == meta["independent_v1"] == 623360
    assert sum(int(r["shards"]) for r in ledger) == 161
    assert all(
        float(r["F_changes"]) == float(r["lane_changes"]) == 0
        and float(r["score_error"]) < 1e-6
        for r in ledger
    )
    assert sum(int(r["exit"]) != 0 for r in table("calls.csv")) == meta["failures"] == 1
    assert all(
        sum(r["episodes"] for r in part) == 52480 for part in meta["robot"].values()
    )
    print(
        "PASS",
        len(files),
        "file hashes,",
        total,
        "paired intervals, 623360 V1 aggregate checks and two robot pools",
    )


if __name__ == "__main__":
    verify()
