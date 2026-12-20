"""Offline verification of paired summaries, per-seed means, and immutable update records."""

import json
import math
import hashlib
from pathlib import Path
import ast
import statistics
import sys
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT / (name + ".json")).read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def eq(x, y):
    assert math.isclose(x, y, abs_tol=1e-8, rel_tol=1e-10), (x, y)


def report(t):
    assert t["models"] == ["D0", "neg"] and t["readouts"] == ["sample", "top1"]
    assert t["arms"] == ["iid", "stratified", "mixture", "balanced"]
    assert t["seeds"] == [19, 37, 71]
    assert (t["n"], t["logs"]) in [(256, 13), (128, 12), (620, 31)]
    steps = t["steps"]
    assert steps == (
        [0, 1600] if t["keys"] == [382919] else [0, 50, 200, 400, 800, 1600]
    )
    y = t["mean"]
    u = t["seed_means"]
    for r, mode in enumerate(t["readouts"]):
        for a, name in enumerate(t["arms"]):
            for k, metric in enumerate(t["metrics"]):

                def trace(m, b):
                    return [q[m][r][b][k] for q in y]

                x = trace(0, a)
                z = trace(1, a)
                ix = trace(0, 0)
                iz = trace(1, 0)
                eq(x[0], ix[0])
                eq(z[0], iz[0])
                for m, v in enumerate([x, z]):
                    for i, b in enumerate(v):
                        assert -1e-7 <= b <= 100.0001
                        eq(b, statistics.mean(s[k] for s in u[i][m][r][a]))
                for key in t["contrasts"]:

                    def value(a):
                        if key == "end":
                            return a[-1]
                        assert key == "area"
                        return (
                            sum(
                                (a[i] + a[i + 1]) * (v - prev) / 2
                                for i, (prev, v) in enumerate(zip(steps, steps[1:]))
                            )
                            / steps[-1]
                        )

                    d = t["contrasts"][key][mode][name]
                    a1, a2 = value(x) - value(ix), value(z) - value(iz)
                    for cond, pred in dict(
                        interaction=a1 - a2,
                        between=value(x) - value(z),
                        D0_vs_iid=a1,
                        neg_vs_iid=a2,
                        D0_vs_start=value(x) - x[0],
                        neg_vs_start=value(z) - z[0],
                    ).items():
                        point, lo, hi = d[cond][metric]
                        eq(point, pred)
                        assert math.isfinite(lo) and lo <= hi and math.isfinite(hi)


def verify():
    files = {
        p.relative_to(ROOT).as_posix(): sha(p)
        for p in ROOT.rglob("*")
        if p.is_file() and p != ROOT / "files.sha256"
    }
    expect = {s[66:]: s[:64] for s in (ROOT / "files.sha256").read_text().splitlines()}
    assert files == expect
    for k in files:
        if k.endswith(".py"):
            ast.parse((ROOT / k).read_text())
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [sys.executable, "-IB", str(ROOT / "code/relative_driver.py"), tmp],
            capture_output=True,
            check=True,
        )
        codes = {
            "fixed": sha(ROOT / "code/train_pairs.py"),
            "relative": sha(Path(tmp) / "train_pairs.py"),
        }
        methods = ["fixed", "relative"]
        if (ROOT / "bounded").exists():
            bounded = Path(tmp) / "bounded"
            subprocess.run(
                [
                    sys.executable,
                    "-IB",
                    str(ROOT / "code/bounded_driver.py"),
                    str(bounded),
                ],
                capture_output=True,
                check=True,
            )
            codes["bounded"] = sha(bounded / "train_pairs.py")
            methods.append("bounded")
    totals = 0
    by = {}
    for mode in methods:
        r = load(mode + "/updates")
        assert r["draws"] == 9830400
        totals += r["draws"]
        assert {
            (row["audit"]["arm"], row["audit"]["seed"]) for row in r["records"]
        } == {(m, i) for m in ["D0", "neg"] for i in [19, 37, 71]}
        assert len(r["records"]) == 6
        for record in r["records"]:
            a = record["audit"]
            c = record["config"]
            assert c["code"] == a["code"] == codes[mode]
            assert c["protocol"] == sha(
                ROOT
                / (
                    "code/extension.md"
                    if mode == "bounded"
                    else ("code/protocol.md" if mode == "fixed" else "code/relative.md")
                )
            )
            assert (
                c["generator"] == a["generator"]
                and c["observations"] == a["observations"]
            )
            assert a["draws"] == a["steps"] * 1024 == 1638400
            assert (
                a["max_gradient"] < 1e-10
                and a["max_direct"] < 1e-3
                and a["max_score"] < 1e-6
                and a["max_plan"] < 2e-5
            )
            assert (
                a["max_weight_replay"] < 1e-10
                and a["differed"] <= a["score_speed_checks"]
            )
            key = (a["arm"], a["seed"])
            if mode == "fixed":
                by[key] = a
            else:
                assert all(
                    by[key][k] == a[k] for k in ("order", "generator", "observations")
                )
        for m in ["D0", "neg"]:
            for k, cols in r["mean"][m].items():
                for j, value in enumerate(cols):
                    eq(
                        value,
                        statistics.mean(
                            v["audit"]["statistics"][k][j]
                            for v in r["records"]
                            if v["audit"]["arm"] == m
                        ),
                    )
        h = load(mode + "/held")
        direct = load(mode + "/direct")
        for p in [h, direct, load(mode + "/dev"), load(mode + "/new_pool")]:
            report(p)
        for m in ["D0", "neg"]:
            assert direct["trace"][m]["generator"] == by[(m, 19)]["generator"]
            for arm, tab in load(mode + "/temperature")[m].items():
                for metric in h["metrics"]:
                    eq(
                        tab["temperature_minus_prior"][metric][0]
                        + tab["trained_minus_temperature"][metric][0],
                        h["contrasts"]["end"]["sample"][arm][m + "_vs_start"][metric][
                            0
                        ],
                    )
    assert load("relative/direct")["tape"] == load("fixed/direct")["tape"]
    assert load("relative/direct")["uniform"] == load("fixed/direct")["uniform"]
    for key, file in [("91", "held"), ("239", "new_pool")]:
        obj = load("objectives")[key]
        a = load("fixed/" + file)
        b = load("relative/" + file)
        for label in ("last", "area"):
            for mode, arms in obj[label].items():
                for arm, v in arms.items():
                    c = [
                        t["contrasts"]["end" if label == "last" else "area"][mode][arm]
                        for t in [a, b]
                    ]
                    for m in a["metrics"]:
                        eq(
                            v["triple"][m][0],
                            c[1]["interaction"][m][0] - c[0]["interaction"][m][0],
                        )
    assert max(load("fixed/decomposition")["test"].values()) < 0.04
    if "bounded" in methods:
        checks_extension()
    print(
        "Verified objectives",
        len(methods),
        totals,
        "fresh training queries and all paired policy readouts.",
    )


def checks_extension():
    a, b = (load("extension/inputs-" + m) for m in ("D0", "neg"))
    for q in [a, b]:
        assert q["input"]["full_original"] == 620 * 8 * 32
        assert q["input"]["code"] == sha(ROOT / "code/extension_bank.py")
        assert q["raw"]["calls"] == q["compact"]["calls"] == 158720
        assert q["raw"]["max_abs"] == 0.0 and q["compact"]["max_abs"] < 1e-6
        for field in q["compact"]:
            if field.endswith("_changes"):
                assert q["compact"][field] == 0
    for key in ("hash", "keys", "tape"):
        assert a["input"][key] == b["input"][key]
    t = load("bounded/training_pairs")
    assert len(t["rows"]) == 6
    for d in t["rows"]:
        assert d["steps"] == 1600 and d["common"][3] == d["slots_per_arm"] == 409600
        assert d["max_plan"] < 0.002 and d["max_score"] < 0.001
        assert all(sum(v[1:]) == 0 for v in d["changed_values"])
    for step in [0, 1600]:
        for key in [91, 239]:
            r = load(f"extension/direction-{step}-2048-{key}")
            assert r["slots"] == 16 and r["frames"] == 256 and r["replicates"] == 2048
            for m, rows in r["models"].items():
                assert len(rows) == (3 if step else 1)
                for val in rows.values():
                    for arm, d in val["metrics"].items():
                        if arm != "stratified":
                            eq(
                                d["centered"]["projected"],
                                1.0 if arm == "balanced" else 0.9375,
                            )
                        for h in (
                            "centered",
                            "normalized",
                            "by_frame",
                            "floor05",
                            "floor20",
                        ):
                            x = d[h]
                            eq(x["cos"] ** 2 + x["residual"] ** 2, 1.0)
                            eq(x["projected"], x["cos"] * x["size"])
    for mode in ["fixed", "relative", "bounded"]:
        q = load("extension/" + mode)
        assert q["keys"] == [383113, 383117] and q["n"] == 620
        report(q)
    for prefix, methods, record in [
        ("extension/", ("bounded", "relative"), "extension/bounded-vs-relative"),
        ("extension/", ("relative", "fixed"), "extension/relative-vs-fixed"),
        ("", ("bounded/held", "relative/held"), "bounded/vs-relative"),
    ]:
        views = [load(prefix + k) for k in methods]
        data = load(record)
        for goal, opts in data.items():
            for readout, arms in opts.items():
                for arm, row in arms.items():
                    vals = [q["contrasts"][goal][readout][arm] for q in views]
                    for k in ("interaction", "D0_allocation", "neg_allocation"):
                        source = k.replace("_allocation", "_vs_iid")
                        for metric in row[k]:
                            eq(
                                row[k][metric][0],
                                vals[0][source][metric][0] - vals[1][source][metric][0],
                            )
    for k in ("tape", "uniform"):
        assert load("relative/direct")[k] == load("bounded/direct")[k]


if __name__ == "__main__":
    verify()
