"""Verify every archived score, paired contrast and best-weight index offline."""
import csv, json, math, re
from pathlib import Path

base = Path(__file__).resolve().parent


def load(name):
    return json.loads((base / name).read_bytes())


def same(a, b, eps=2e-7):
    assert abs(float(a) - float(b)) < eps, (a, b)


def run():
    schedule = [1, 5, 20, 50, *range(100, 201, 10)]
    data = load("retained.json")
    assert len(data) == 8
    with (base / "train.csv").open() as f:
        train = list(csv.DictReader(f))
    with (base / "scores.csv").open() as f:
        scores = list(csv.DictReader(f))
    rows = {(r["model"], int(r["epoch"]), r["panel"]): r for r in scores}
    assert len(rows) == len(scores)
    for label, m in data.items():
        c = m["config"]
        assert (c["train"], c["val"], c["epochs"], c["steps"]) == (
            85109,
            18179,
            200,
            665,
        )
        idx = m["status"]
        assert idx["selection"] == "val_loss" and idx["requested"] == schedule
        assert idx["scored"] == [e for e in schedule if e <= idx["latest_epoch"]]
        assert idx["snapshots"] == sorted(map(int, m["milestones"]))
        assert idx["scored"] == sorted(map(int, m["reports"]))
        for e, record in m["milestones"].items():
            assert record["epoch"] == int(e) and record["step"] == 665 * int(e)
            assert record["bytes"] > 0 and re.fullmatch(
                r"[0-9a-f]{64}", record["sha256"]
            )
        records = [v for v in train if v["model"] == label]
        assert [int(v["epoch"]) for v in records] == list(
            range(1, idx["latest_epoch"] + 1)
        )
        assert all(
            int(r["step"]) == int(r["epoch"]) * 665
            and math.isfinite(float(r["train_loss"]))
            for r in records
        )
        winner = min(records, key=lambda v: float(v["val_loss"]))
        for key, b in idx["best"].items():
            assert all(b[k] == v for k, v in m["milestones"][str(b["epoch"])].items())
            if key == "val_loss":
                assert int(winner["epoch"]) == b["epoch"] and b["direction"] == "min"
                same(winner[key], b["value"])
            else:
                field = dict(
                    dev_solo_F="F",
                    dev_coverage_K64="K64_classes",
                    dev_solo_PDMS="PDMS",
                    dev_pair_both="both_correct",
                )[key]
                e = max(
                    idx["scored"],
                    key=lambda epoch: float(rows[label, epoch, "dev"][field]),
                )
                assert b["epoch"] == e and b["direction"] == "max"
                same(rows[label, e, "dev"][field], b["value"])
        for e in idx["scored"]:
            for name, n in [("dev", 128), ("natural", 256), ("turn", 64)]:
                r = rows[label, e, name]
                assert int(r["frames"]) == n and int(r["step"]) == 665 * e
                assert all(
                    0 <= float(r[k]) <= 1 for k in ["PDMS", "F", "progress", "K64_F"]
                )
                assert 0 <= float(r["K64_classes"]) <= 8
                if r["stable_pair"]:
                    assert (
                        0 <= float(r["stable_pair"]) <= float(r["both_correct"]) + 1e-8
                    )
    for e in schedule[4:]:
        for name, t in load(f"paired-{e}.json").items():
            for label, delta in t.items():
                l, r = label.split(" minus ")
                for k, v in delta.items():
                    key = {"0-64-classes": "K64_classes", "0-64-F": "K64_F"}.get(k, k)
                    same(
                        v["estimate"],
                        float(rows[l, e, name][key]) - float(rows[r, e, name][key]),
                    )
                    assert v["low"] <= v["high"] and v["logs"] > 0
    for name, v in load("../runtime/restart.json").items():
        assert name == v["run"] and v["step"] == v["epoch"] * 665
        row = v["first_update_log"]
        assert row["epoch"] == v["epoch"] + 1 and math.isfinite(row["loss"])
        if name == "D10-71":
            assert row["step"] == 1 and v["step"] == 0
        else:
            assert row["step"] == (v["step"] // 100 + 1) * 100 and row["lr"] == v["lr"]
            assert re.fullmatch("[0-9a-f]{64}", v["sha256"])
    transitions = load("request-transitions.json")
    assert sorted(map(int, transitions)) == schedule[4:]
    for e, b in transitions.items():
        for p, z in b.items():
            for name, v in z.items():
                assert sum(map(sum, v["matrix"])) == 2 * v["requests"]
                for field, delta in v["high_minus_full"].items():
                    same(
                        delta["estimate"],
                        v["high"][field]["estimate"] - v["full"][field]["estimate"],
                    )
            assert z["all"]["requests"] == z["kept"]["requests"] + z["lost"]["requests"]
            for i in range(4):
                for j in range(4):
                    assert (
                        z["all"]["matrix"][i][j]
                        == z["kept"]["matrix"][i][j] + z["lost"]["matrix"][i][j]
                    )
    for t in load("../runtime/timeline.json"):
        e = t["epoch"]
        for k, label in [("full", "D0-19"), ("high", "High")]:
            assert (
                t["proof"][k]["archive"] == data[label]["milestones"][str(e)]["sha256"]
            )
        for name, a in t["panels"].items():
            d = load(f"paired-{e}.json")[name]["High minus D0-19"]
            for k, v in d.items():
                for field in ["estimate", "low", "high"]:
                    same(v[field], a["high_minus_full"][k][field])
    print(
        "PASS SFT",
        len(train),
        "epochs",
        len(scores),
        "panel rows",
        sum(len(m["milestones"]) for m in data.values()),
        "weight digests",
    )


if __name__ == "__main__":
    run()
