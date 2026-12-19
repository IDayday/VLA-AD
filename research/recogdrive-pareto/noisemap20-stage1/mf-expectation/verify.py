"""Reconstruct six-time trajectories, mean effects, areas, key blocks and entropy controls."""
from pathlib import Path
from statistics import mean, stdev
import json, hashlib, math

root = Path(__file__).resolve().parent
arms = ["iid", "stratified", "mixture", "balanced"]
seeds = [19, 37, 71]
steps = [0, 50, 200, 400, 800, 1600]


def load(name):
    return json.loads((root / (name + ".json")).read_text())


def manifest():
    files = set()
    for line in (root / "files.sha256").read_text().splitlines():
        h, s = line.split("  ", 1)
        assert (
            not Path(s).is_absolute() and ".." not in Path(s).parts and s not in files
        )
        assert hashlib.sha256((root / s).read_bytes()).hexdigest() == h
        files.add(s)
    assert files == {
        str(p.relative_to(root))
        for p in root.rglob("*")
        if p.is_file() and p.name != "files.sha256" and "__pycache__" not in p.parts
    }
    return len(files)


def close(x, y, tol=2e-8):
    assert math.isfinite(x) and math.isfinite(y) and abs(x - y) <= tol, (x, y)


def area(v):
    assert len(v) == 6
    return sum(
        (b - a) * (r + l) / 3200 for a, b, l, r in zip(steps, steps[1:], v, v[1:])
    )


def study(panel, n, logs):
    assert (
        panel["steps"] == steps
        and panel["seeds"] == seeds
        and panel["bootstrap"] == 10000
    )
    assert (
        panel["frames"] == n and panel["logs"] == logs and list(panel["arms"]) == arms
    )
    for arm, x in panel["arms"].items():
        for k, v in x["log_equal"].items():
            other = panel["arms"]["iid"]["log_equal"][k]
            for i in range(6):
                close(v[i], mean(x["per_seed"][str(s)][k][i] for s in seeds))
            for field, observed, baseline in [
                ("last", v[-1], other[-1]),
                ("area", area(v), area(other)),
            ]:
                for tag, b in [
                    ("", 0),
                    ("_minus_iid", baseline),
                    ("_minus_initial", v[0]),
                ]:
                    info = x[field + tag][k]
                    close(info["mean"], observed - b)
                    assert info["low"] <= info["high"]
        curve = x["log_equal"]
        for i in range(6):
            close(12 * curve["R"][i], 7 * curve["F"][i] + 5 * curve["FP"][i], 2e-6)
        if "end_difference_by_key" in panel:
            report = panel["end_difference_by_key"][arm]
            keys = report["values"]
            assert len(keys) == 32 and sum(v > 0 for v in keys) == report["positive"]
            for k, a in [
                ("first", mean(keys[:16])),
                ("second", mean(keys[16:])),
                ("mean", mean(keys)),
                ("sd", stdev(keys)),
            ]:
                close(report[k], a)
            close(mean(keys), x["last_minus_initial"]["R"]["mean"])


def verify_source(row, n):
    assert row["frames"] == n and row["keys"] == list(range(805001, 805033))
    assert row["calls"] == 256 * n == row["original"]["calls"]
    assert row["file"] == row["original"]["file"]
    assert row["replay"]["sha"] == row["original"]["hashes"]["scenes"]
    assert not any(row["original"]["counts"][1:]) and not row["original"]["bad"]
    assert max(row["original"]["max_abs"]) <= 1e-6 and row["single_max"] < 0.001
    assert row["score_single_max"] < 2e-6
    return row["calls"]


def main():
    count = manifest()
    total = 0
    modes = (
        ["fixed", "relative"]
        if (root / "eval-relative-top1.json").exists()
        else ["fixed"]
    )
    for f, n, logs in [("cal", 167, 23), ("eval", 263, 41)]:
        total += verify_source(load(f + "-source"), n)
        for kind in modes:
            temp = load(f + "-" + kind + "-temperature")
            assert temp["frames"] == n and temp["logs"] == logs
            assert temp["training"] == load("eval-" + kind + "-temperature")["training"]
            assert all(0 < beta < 16 for v in temp["training"]["beta"] for beta in v)
            for arm, x in temp["arms"].items():
                assert sum(map(sum, x["request_transitions"])) == 3 * n
                data = x["values"]
                for k, y in data.items():
                    close(mean(y["seeds"]), y["mean"])
                for k in ["R", "FP", "F", "PDMS"]:
                    for a, b in [
                        ("trained", "initial"),
                        ("temperature", "initial"),
                        ("trained", "temperature"),
                    ]:
                        close(
                            data[a + "_minus_" + b + "_" + k]["mean"],
                            data[a + "_" + k]["mean"] - data[b + "_" + k]["mean"],
                        )
            for name in ["top1", "soft"]:
                panel = load(f + "-" + kind + "-" + name)
                study(panel, n, logs)
                for arm, d in panel["arms"].items():
                    v = temp["arms"][arm]["values"]
                    for j, k in [
                        ("soft", "trained_minus_initial_R"),
                        ("top1", "switch"),
                        ("top1", "different_execution"),
                    ]:
                        if j == name:
                            field = "R" if j == "soft" else k
                            close(d["last_minus_initial"][field]["mean"], v[k]["mean"])
        if len(modes) > 1:
            for name in ["top1", "soft"]:
                a, b, c = [
                    load(f + "-" + m + "-" + name)
                    for m in ("fixed", "relative", "contrast")
                ]
                study(c, n, logs)
                for arm in arms:
                    for field in ("last", "area", "last_minus_iid", "area_minus_iid"):
                        for k, q in c["arms"][arm][field].items():
                            close(
                                q["mean"],
                                b["arms"][arm][field][k]["mean"]
                                - a["arms"][arm][field][k]["mean"],
                            )
    assert total == 110080
    print("PASS", count, "files", total, "independent evaluations", modes)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
