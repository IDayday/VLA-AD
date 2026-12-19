"""Verify the public package. Does not simulate or access private data."""

from pathlib import Path
import csv, hashlib, json
import numpy as np

D = Path(__file__).resolve().parent


def get(f):
    return json.loads((D / f).read_text())


def table(f):
    with (D / f).open() as src:
        return list(csv.DictReader(src))


def paired(y, n):
    n = np.array(n)
    k = len(n)
    w = np.random.default_rng(20261219).multinomial(k, np.ones(k) / k, size=5000)
    mask = w @ n > 0
    return np.r_[
        sum(y) / sum(n), np.percentile((w @ y)[mask] / (w @ n)[mask], [2.5, 97.5])
    ]


def check():
    if not __debug__:
        raise ValueError("Assertions required")
    lines = (D / "files.sha256").read_text().splitlines()
    for line in lines:
        sha, name = line.split("  ", 1)
        assert hashlib.sha256((D / name).read_bytes()).hexdigest() == sha, name
    meta = get("manifest.json")
    assert (
        get("split.json") == meta["split"]
        and meta["split"]["unused_source_groups"] == 0
    )
    for name, h in meta["hashes"].items():
        assert hashlib.sha256((D / name).read_bytes()).hexdigest() == h
    for a in table("P1/value.csv"):
        if a["domain"] == "binary":
            correct = 0.5 if int(a["gap"]) < 0 or int(a["K"]) == 1 else float(a["q"])
            assert float(a["visible"]) == correct
        elif a["domain"].startswith("navsim"):
            assert (
                0
                <= int(a["yes"])
                <= int(a["two_known"])
                <= int(a["two_F"])
                <= int(a["n"])
            )
        elif int(a["gap"]) or a["observation"] != "reveal":
            assert abs(float(a["delta"]) + float(a["cost"])) < 1e-10
    for a in table("P2/strata.csv"):
        if a["name"] == "all":
            est = get("P2/redraw.json")["redraw"]["full"][a["arm"]]
            np.testing.assert_allclose(
                np.array(
                    [int(a[k]) for k in ["single", "once", "stable", "discordant"]]
                )
                / int(a["n"])
                / [16, 1, 1, 120],
                est,
            )
    q = get("P2/comparison.json")
    logs = q["by_log"]
    assert len(logs) == 41 and sum(t["n"] for t in logs) == 512
    for k, x in q["contrasts"].items():
        for label, fn in [
            ("adv", lambda t: t[k]),
            ("primary_minus", lambda t: np.subtract(t["cross"], t[k])),
            ("regret", lambda t: np.subtract(t["reference"], t[k])),
        ]:
            np.testing.assert_allclose(
                paired([np.mean(fn(t)) for t in logs], [t["n"] for t in logs]),
                x[label],
                atol=1e-12,
            )
    for part in ["cal", "test", "extra"]:
        a = get("P3/grid_" + part + ".json")
        for v in [a["legacy"], *a["streams"].values()]:
            assert sum(v["known_grid"].values()) + v["any_unknown"] == v["n"]
            trans = np.array(v["transitions_075_rows_to_1_cols"])
            assert (
                trans.sum() == v["n"]
                and trans[3].sum() == v["joint"][12]
                and trans[:, 3].sum() == v["joint"][16]
            )
        n, y = np.asarray(a["log_sums"]).T
        np.testing.assert_allclose(paired(y, n), a["selector"]["delta"], atol=1e-12)
        b = get("P3/schedule_" + part + ".json")
        assert b["max_delta"] < 0.001 and b["n"] == a["pairs"] * 24
        for k in ("visible", "constant", "hindsight"):
            stat = b[k]
            assert stat["left"] - stat["right"] == stat["won"] - stat["lost"]
            assert (
                abs(stat["lift"][0] - (stat["left"] - stat["right"]) / b["n"]) < 1.0e-12
            )
        if part != "cal":
            z = get("P3/refine_" + part + ".json")
            assert z["conflict"]["n"] == b["raw_only"][0]
            assert (
                z["conflict"]["schedule_only"]
                == z["conflict"]["schedule"] - z["conflict"]["both"]
            )
    r = get("recheck.json")
    assert (
        len(r) == 13
        and sum(t["plans"] for t in r.values()) == meta["primary_rescores"] == 4841984
    )
    assert (np.max([t["error"] for t in r.values()], 0) < [1e-6, 1e-5, 1, 1]).all()
    assert (
        sum(int(t["plans"]) for t in table("resources.csv"))
        == meta["score_driver_plans"]
        == 5005048
    )
    assert sum(int(t["exit"]) != 0 for t in table("calls.csv")) == meta["nonzero_exits"]
    print(
        "PASS",
        len(lines),
        "hashes, 41-log contrasts, grids, costs and aggregate checks for 4841984 V1 rescored plans",
    )


if __name__ == "__main__":
    check()
