"""CPU-only verification from anonymous totals. No model, dataset or map access."""

import csv, hashlib, json
from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parent


def get(path):
    return json.loads((D / "results" / path).read_bytes())


def grouped(file):
    return np.genfromtxt(D / "results" / file, delimiter=",", names=True)


def ci(x, den):
    n = len(x)
    w = np.random.default_rng(20261219).multinomial(n, np.ones(n) / n, 5000)
    k = w @ den
    use = k > 0
    return np.array(
        [x.sum() / den.sum(), *np.percentile((w @ x)[use] / k[use], [2.5, 97.5])]
    )


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    manifest = (D / "files.sha256").read_text().splitlines()
    for line in manifest:
        digest, p = line.split("  ", 1)
        assert hashlib.sha256((D / p).read_bytes()).hexdigest() == digest, p
    cov = get("P1/P1.1/coverage.json")
    sums = {}
    with (D / "results/P1/P1.1/coverage_by_log.csv").open() as f:
        for r in csv.DictReader(f):
            key = "/".join(r[k] for k in ("tag", "bank", "K"))
            col = sums.setdefault((key, r["actor"]), np.zeros(4))
            col += np.array([int(r["n" + t]) for t in ["00", "01", "10", "11"]])
    for key, v in cov.items():
        for actor in "AB":
            x = sums.get((key, actor), np.zeros(4))
            assert x.sum() == v["n"] and x[-1] == v[actor]
            assert list(x) == [v[actor + t] for t in ["00", "01", "10", "11"]]
    assert get("P1/P1.1/archive_check.json")["geometry"] == {
        "planned": [725, 371],
        "tracked": [921, 1034],
    }
    p = "P2/P2.1/full/"
    y = grouped(p + "by_log.csv")
    a = get(p + "result.json")
    assert len(y) == 156 and y["n"].sum() == 4087 and y["known"].sum() == 3772
    assert a["max_anchor"] < 0.001 and a["max_err"]["zero_equal"]
    for name in ("D0", "DS", "N0", "NS"):
        v = a["statistics"]["inverse/" + name]
        assert v["all"]["n"] == sum(w["n"] for k, w in v.items() if k != "all") == 7446
        for metric in ["H", "S", "F"]:
            assert (
                y[name + "_" + metric].sum() * 16 == v["saved"][metric + "_counts"][0]
            )
    for name in ["fixed", "matched", "redraw"]:
        d = ci(100 * (y["NS_S"] - y[name + "_S"]), y["known"])
        np.testing.assert_allclose(
            d, a["effects"][name + "/S/inverse-" + name + "-NS"]["target"], atol=1e-10
        )
    for group, counts in [("full", [65392, 2861, 0, 2]), ("extra", [2832, 102, 0, 0])]:
        stats = get("P2/P2.1/" + group + "/result.json")["statistics"]
        for key, expected in zip(["D0", "DS", "N0", "NS"], counts):
            assert stats["inverse/" + key]["saved"]["H_counts"][:2] == [
                expected,
                counts[0],
            ]
        assert stats["inverse/NS"]["saved"]["H_counts"][3] == 0
    for tag in ["extra", "smoke"]:
        x = get("P2/P2.2/" + tag + "/result.json")
        assert x["positive_max"] < 0.5
        for arm in ["D0", "N0", "fixed", "resampled", "multi"]:
            for label, n in [("chosen", 16), ("two", 32)]:
                assert (
                    x["metrics"]["free/" + arm + "/NS/" + label]["H_counts"][1]
                    == n * x["saved"]
                )
    p = "P3/P3.1/"
    x = get(p + "checks.json")
    assert x["g0"]["flips"] == 0 and x["g0"]["max_position"] < 0.001
    assert x["legacy"]["far_fail_pass_near_fail_pass"] == [4314, 14382, 288, 2148]
    fit = get(p + "study/fit.json")
    assert (
        fit["steps"] == 54
        and fit["masks"]["valid"]["exposed"] == fit["masks"]["random"]["exposed"]
    )
    q = grouped(p + "study/test/by_log.csv")
    assert len(q) == 39 and q["n"].sum() == 794
    exp = get(p + "study/test/result.json")["effects"]["shared_R"]
    for metric in ["F", "PDMS", "R"]:
        d = ci(
            (q["a_" + metric] - q["b_" + metric]) * (100 if metric == "F" else 1),
            q["n"],
        )
        np.testing.assert_allclose(d, exp[metric], atol=1.0e-6)
    assert max(abs(np.array(exp["F"]))) < 1
    for channel in ("a", "b"):
        assert round(q[channel + "_F"].sum() * 24) == 18818
    stages = get("P2/P2.3/learn/test/result.json")["results"]
    for channel, hits in [("init", 51), ("step4", 164)]:
        assert stages["1.0/" + channel]["hits"] == hits
        assert stages["1.0/" + channel]["total"] == 29472
    with (D / "results/resource.csv").open() as file:
        assert sum(int(r["plans"]) for r in csv.DictReader(file)) == 7858976
    with (D / "results/calls.csv").open() as file:
        assert (
            round(sum(float(r["elapsed_s"]) for r in csv.DictReader(file)), 3)
            == 2518.106
        )
    z = get("recheck.json")
    assert sum(t["plans"] for t in z.values()) == 4840591
    assert all(
        (np.array(t["largest"]) < [1.0e-6, 1.0e-5, 1, 1]).all() for t in z.values()
    )
    print(
        "PASS",
        len(manifest),
        "file hashes,",
        len(cov),
        "coverage tables, paired log intervals, budgets, 4840591 replay checks (aggregate evidence only)",
    )


if __name__ == "__main__":
    main()
