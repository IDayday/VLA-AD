"""Portable checks of budgets, frozen controls, exact endpoints and aggregate identities."""

import ast
import hashlib
import statistics
import csv
import json
import math
from pathlib import Path

D = Path(__file__).resolve().parent


def read(name):
    f = D / (name + ".json")
    if f.is_file():
        return json.loads(f.read_bytes())
    return [
        json.loads((D / (name + "-" + str(i) + ".json")).read_bytes()) for i in (0, 1)
    ]


def sha(name):
    return hashlib.sha256((D / name).read_bytes()).hexdigest()


def eq(a, b):
    assert math.isclose(a, b, rel_tol=2.0e-8, abs_tol=1.0e-7), (a, b)


def paired(stats, pairs):
    for key, d in pairs.items():
        if "_vs_" not in key:
            continue
        a, b = key.split("_vs_")
        for metric, (value, low, high) in d.items():
            assert all(map(math.isfinite, (value, low, high))) and low <= high
            if metric in stats[a] and metric in stats[b]:
                eq(value, stats[a][metric][0] - stats[b][metric][0])
        if "won_F" in d:
            eq(d["won_F"][0] - d["lost_F"][0], d["F"][0])


def training(arm, steps):
    d = read("training/" + arm)
    config = d["config"]
    assert config["arm"] == arm and config["epoch"] == 50 and config["steps"] == steps
    assert config["group"] == 16 and config["global_batch"] == 64
    assert config["protocol"] == sha("code/pilot/protocol.md")
    assert (
        config["lr"] == 0.0001 and config["beta"] == [0.9, 0.95] and config["clip"] == 1
    )
    assert config["optimizer"] == "AdamW" and config["decay"] == 0.0001
    assert d["finish"]["step"] == steps and d["finish"]["frozen"] == config["frozen"]
    assert d["finish"]["final"] == d["aggregate"][str(steps)]["weights"]
    path = "training/" + arm + ".csv"
    assert d["curve"] == sha(path)
    with (D / path).open() as fp:
        rows = list(csv.DictReader(fp))
    assert [int(x["step"]) for x in rows] == list(range(1, steps + 1))
    for x in rows:
        assert (
            abs(
                float(x["loss"])
                - float(x["policy_loss"])
                - 0.1 * float(x["bc"])
                - 0.02 * float(x["kl"])
            )
            < 1e-6
        )
        assert 0 <= float(x["positive_not_F"]) <= float(x["positive"]) <= 1
        assert 0 <= float(x["gate_not_F"]) <= float(x["gate"]) <= 1
        assert int(x["fallback"]) == 0
        if arm in ("replay", "extra"):
            assert bool(x.get("sft_loss")) == (int(x["step"]) % 4 == 0)
    for key, v in d["aggregate"].items():
        k = int(key)
        assert v["rl_calls"] == k * 64 * 16 and v["selector_calls"] == (
            32768 if arm == "VR" else 0
        )
        assert v["extra_labels"] == (4 * k if arm in ("replay", "extra") else 0)
        assert v["frozen_kl_steps"] == v["actor_draw_steps"] == v["rl_calls"] * 5
        assert (
            v["teacher_draw_steps"] == k * 64 * 5
            and v["actor_grad_steps"] == k * 64 * 17 * 5
        )
        eq(v["wall_seconds"], sum(float(x["seconds"]) for x in rows[:k]))
        mu = v["mean"]
        for name, h in mu.items():
            if name in rows[0]:
                eq(h, statistics.mean(float(x[name]) for x in rows[:k] if x[name]))
        eq(mu["positive_bad_share"], mu["positive_not_F"] / mu["positive"])
        eq(mu["gate_bad_share"], mu["gate_not_F"] / mu["gate"])
    return d


def check_runs(complete):
    budgets = dict(A=192, B=192, D0=192)
    if complete:
        budgets.update(VR=128, replay=128, extra=128)
    runs = {arm: training(arm, limit) for arm, limit in budgets.items()}
    assert (
        len({a["config"]["order"] for k, a in runs.items() if k in ("A", "B", "D0")})
        == 1
    )
    results = read("results")
    assert len(results) == 2
    for fold, row in enumerate(results):
        assert (
            row["fold"] == fold
            and row["frames"] == [256, 992][fold]
            and row["source_logs"] == [13, 31][fold]
        )
        assert len(row["keys"]) == [4, 2][fold]

        def weight(label):
            return row["policies"][label]["weight"]

        for arm, rec in runs.items():
            base = arm if arm not in ("replay", "extra") else "D0"
            assert weight(base + "-0") == rec["config"]["start"]
            for key, v in rec["aggregate"].items():
                assert weight(arm + "-" + key) == v["weights"]
        for step in (0, 128, 192):
            k = str(step)
            t = read("swap/audit-" + k)
            assert t["step"] == step and len(t["tensors"]) == 6
            assert (
                weight("HR-" + k) == t["weights"] and weight("D0-" + k) == t["source"]
            )
        if complete:
            obj = read("refresh/audit")
            assert (
                obj["rows"] == 2048
                and obj["keys"] == [409, 410]
                and len(obj["changed"]) == 2
            )
            assert (
                weight("refresh-128") == obj["weights"]
                and weight("VR-128") == obj["source"]
            )
            assert (
                obj["audit_replay"] == obj["draws"] == 32768
                and obj["max_error"] < 1.0e-5
            )
        vals = {}
        for label, v in row["policies"].items():
            assert v["max_direct_error"] < 0.002
            m = v["stats"]
            vals[label] = m
            eq(statistics.mean(v["key_PDMS"]), m["PDMS"][0])
            assert all(0 <= a[0] <= 100.00001 for a in m.values())
            assert (
                m["R"][0] <= m["F"][0] + 1.0e-6 and m["R"][0] <= m["PDMS"][0] + 1.0e-6
            )
            if "M" in m:
                eq(m["correct_R"][0] + m["wrong_R"][0], m["R"][0])
                assert m["M"][0] <= m["F"][0] + 1.0e-6
        paired(vals, row["pairs"])
    return runs


def audits(complete):
    for arm in ["A", "B", "D0", "D0-behavior", "VR"]:
        pre = read("preflight/" + arm)
        assert pre["G"] == 16 and pre["K"] == 5
        d = pre["comparison"]
        assert (
            d["normal_replay_linf"]
            == d["sample_rebuild_linf"]
            == d["sft_deploy_linf"]
            == 0
        )
        assert max(d["copy_chain_linf"] + d["copy_logp_linf"]) == 0
        assert max(d["step_transition_linf"]) < 0.001
    for file in ["par1", "parB"]:
        d = read(file)
        assert len(d["modes"]) == 2 and d["modes"][-1]["graph"]
        assert max(q["grad_relative_l2"] for q in d["modes"]) < 0.001
    r = read("rehearsal")
    for a in ("extra", "replay"):
        x = r[a]
        assert sum(x["meta"]["classes"]) == 512
        eq(x["native_loss"], x["loss"])
        assert x["relative_grad"] < 1.0e-4
    assert r["replay"]["meta"]["classes"] == [64] * 8
    assert r["replay"]["meta"]["paired_rows"] == r["extra"]["meta"]["paired_rows"]
    for a in read("baseline").values():
        for v in a:
            assert v["max_abs"] < 0.001 and v["requests_changed"] == 0
    for fname, mapping in [("report-64", "replay"), ("conditioned-64", "checks")]:
        d = read("weak/" + fname)
        assert d["frames"] == 64 and d["group"] == 16
        for k, v in d[mapping].items():
            assert v < 0.001
    controls = read("controls")
    for j, q in enumerate(controls):
        data = {k: v["stats"] for k, v in q["estimate"].items()}
        paired(data, q["pairs"])
        for k, d in q["changes"].items():
            ref = k.split("-")[0]
            if ref in ("VR", "extra", "replay"):
                ref = "D0"
            for m, v in d.items():
                eq(v[0], data[k][m][0] - data[ref + "-0"][m][0])
        for k, v in read("drift")["records"][j].items():
            eq(v["net"][0], v["recovered"][0] - v["lost_fails"][0] - v["lost_drift"][0])
            eq(v["net"][0], q["changes"][k]["stable"][0])
    r = read("repeat")
    assert r["frames"] == 992 and r["eligible"] == 806 and r["logs"] == 31
    table = {k: v["stats"] for k, v in r["estimands"].items()}
    paired(table, r["pairs"])
    for k, v in r["pairs"]["gain_D0_minus_B"].items():
        eq(v[0], r["pairs"]["D0-128_vs_B-128"][k][0] - r["pairs"]["D0-0_vs_B-0"][k][0])
    for f in ("headroom", "separate"):
        for name, rows in read(f).items():
            for i, d in enumerate(rows):
                assert d["frames"] == [256, 992][i]
                if i:
                    assert d["source"] == r["estimands"][name]["source"]
                paired(d["scores"], d["pairs"])
    if complete:
        z = read("confirm/report")
        assert z["calls"] == 620 * 6 * 4 and z["logs"] == 31
        assert z["protocol"] == sha("code/pilot/confirm.md") and z["code"] == sha(
            "code/pilot/confirm.py"
        )
        paired(z["stats"], z["pairs"])


def main():
    index = {s[66:]: s[:64] for s in (D / "files.sha256").read_text().splitlines()}
    real = {
        p.relative_to(D).as_posix(): sha(p)
        for p in D.rglob("*")
        if p.is_file() and p.name != "files.sha256"
    }
    assert index == real
    for f in real:
        if f.endswith(".py"):
            ast.parse((D / f).read_text())
    runs = check_runs(True)
    audits(True)
    calls = sum(v["config"]["draws"] for v in runs.values())
    assert calls == 983040
    print(
        "Verified six planning updates, training calls",
        calls,
        "and 65,536 selector labels including refresh.",
    )


if __name__ == "__main__":
    main()
