"""Check paired contrasts, rollout invariants, the counterfactual shuffle and the guidance study."""
import hashlib, json, math
from pathlib import Path

base = Path(__file__).resolve().parent


def read(k):
    return json.loads(
        (base / (k + ".json")).read_text(),
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)),
    )


def check():
    seen = set()
    for line in (base / "files.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert (
            name not in seen
            and not Path(name).is_absolute()
            and ".." not in Path(name).parts
        )
        seen.add(name)
        assert hashlib.sha256((base / name).read_bytes()).hexdigest() == digest, name
    assert seen == {
        str(p.relative_to(base))
        for p in base.rglob("*")
        if p.is_file() and p.name != "files.sha256" and "__pycache__" not in p.parts
    }

    def close(x, y):
        assert math.isclose(x, y, abs_tol=1.0e-8), (x, y)

    epoch = read("natural-time")["stop"]
    assert epoch in (20, 50, 100, 150, 200)
    retained = read("retained")
    grid = [1, 5, 20, 50] + list(range(100, 201, 10))
    assert retained["epochs"] == grid and len(retained["runs"]) >= 8
    for run, m in retained["runs"].items():
        assert m["requested"] == grid and not m["pending"]
        assert m["scored"] == grid[: len(m["scored"])]
        if run in ["A-19", "B-19", "C-19", "D0-19", "D10-19", "neg-19", "B-37"]:
            assert epoch in m["scored"]
        for key, record in m["best"].items():
            assert (
                record["step"] == 665 * record["epoch"] and len(record["sha256"]) == 64
            )
            assert record["epoch"] in m["snapshots"] and record["bytes"] > 0
            if key != "val_loss":
                assert record["epoch"] in m["scored"]
            else:
                assert record["full"]
    t = read("training")
    d = t["assignment"]
    s = read("summary")
    assert d["full_scene_counts_verified"] == 200
    assert d["single"]["different"] == 0
    for k in ["all", "single", "multi"]:
        x = d[k]
        c = x["confusion"]
        assert sum(map(sum, c)) == x["slots"] == x["frames"] * epoch
        assert x["different"] == x["slots"] - sum(c[i][i] for i in range(8))
    for k in ["frames", "slots", "different", "dropped"]:
        assert d["all"][k] == d["single"][k] + d["multi"][k]
    for key, arms in [("s19", ["A", "B", "C", "D0", "D10", "neg"]), ("s37", ["B"])]:
        state = t[key]
        assert set(state["runs"]) == set(arms)
        assert len({v["config"]["indices"] for v in state["runs"].values()}) == 1
        for k in arms:
            rec = state["runs"][k]
            assert rec["config"]["arm"] == k
            assert [i["step"] for i in rec["epochs"]] == list(
                range(665, epoch * 665 + 1, 665)
            )
    assert len(s) == 7
    for name in ["A", "B", "C", "D0", "D10", "neg", "B37"]:
        for fold, v in read(name).items():
            assert s[name][fold] == dict(
                solo=v["solo"],
                coverage=v["coverage"]["0-64"],
                control=v["control"]["paired"],
            )
    g = read("guidance")
    assert g["parity"]["execution_changes"] == g["parity"]["F_changes"] == 0
    assert g["parity"]["PDMS_max"] < 1.0e-5
    assert g["parity"]["plan_coordinate_max"] < 0.002
    v = read("sensitivity")
    for j, tag in enumerate(["natural", "turn"]):
        layers = g["layers"][f"2-{j}"]
        assert (
            len(layers) == 16 and layers["0"]["control"]["paired"]["both_correct"] == 0
        )
        a = read(tag + "-levels")
        b = read(tag + "-paired")
        for name in s:
            item = s[name][f"2-{j}"]
            for k, val in item["solo"].items():
                close(val, a[name][k]["estimate"])
            for k, val in item["coverage"].items():
                close(val, a[name]["0-64-" + k]["estimate"])
            assert item["control"]["pair_trials"] == sum(
                item["control"]["counts"].values()
            )
            sens = v[name][f"2-{j}"]["threshold"]["1.0"]
            assert sens["change"] == 0
            for k in [
                "stable_pair",
                "both_correct",
                "permutation",
                "stable_permutation",
            ]:
                close(seg := item["control"][k], a[name][k]["estimate"])
                close(seg, sens["pair"][k])
        for name, data in b.items():
            if name == "interaction":
                for k, z in data.items():
                    close(
                        z["estimate"],
                        b["D0-B"][k]["estimate"] - b["C-A"][k]["estimate"],
                    )
            else:
                l, r = name.split("-")
                for k, z in data.items():
                    close(z["estimate"], a[l][k]["estimate"] - a[r][k]["estimate"])
        longitudinal = read(tag + "-time")
        assert longitudinal["start"] < longitudinal["stop"] == epoch
        for key, entry in longitudinal["changes"].items():
            for metric, delta in entry.items():
                current = (a if key in a else b)[key][metric]
                close(
                    delta["estimate"],
                    current["estimate"]
                    - longitudinal["previous"][key][metric]["estimate"],
                )
        for metric in ["PDMS", "F", "NC", "progress"]:
            close(a["IL"][metric]["estimate"], read("IL")[f"2-{j}"]["solo"][metric])
        for model, vv in a.items():
            for k in [1, 2, 4, 8, 16, 32, 64]:
                classes = [
                    vv[f"0-{k}-{x}"]["estimate"]
                    for x in ["classes", "classes80", "classes90"]
                ]
                assert 8 >= classes[0] >= classes[1] >= classes[2] >= 0
                if k > 1:
                    assert vv[f"0-{k//2}-classes90"]["estimate"] <= classes[2] + 1e-10
        changes = read("guide-paired")[tag]
        assert set(changes) == set(layers) - {"1"}
        for name, metrics in changes.items():
            for k, e in metrics.items():

                def value(r):
                    if k == "request_F":
                        return r[k]
                    return r["solo"][k] if k in r["solo"] else r["control"]["paired"][k]

                close(e["estimate"], value(layers[name]) - value(layers["1"]))
    for spec, data in read("environment").items():
        y = data["2"]["all"]
        assert y["pairs"] == 184 == sum(y["counts"])
        assert (
            0
            <= y["correct_margin_and_matched"]
            <= y["correct_signed_and_matched"]
            <= y["both_F_match"]
            <= 1
        )
    for name in ["B", "D0", "D10", "neg", "High"]:
        raw = read("rotation-" + name)
        assert raw["arm"] == name and raw["epochs"] == [
            read("natural-time")["start"],
            epoch,
        ]
        for fold, n in [("natural", 256), ("turn", 64)]:
            data = raw[fold]
            assert data["frames"] == n
            for mode in ["native"] if name == "B" else ["native", "rotation"]:
                series = data[mode]

                def value(key, metric):
                    return series[key][metric]["estimate"]

                for k in series["old"]:
                    close(value("new", k) - value("old", k), value("change", k))
                for now in ["new", "old"]:
                    assert (
                        value(now, "classes90")
                        <= value(now, "classes80")
                        <= value(now, "classes")
                    )
                    close(
                        value(now, "R"),
                        (7 * value(now, "F") + 5 * value(now, "FP")) / 12,
                    )
                    close(
                        value(now, "classes90"),
                        sum(x[now]["estimate"] for x in series["by_execution"]),
                    )
                    if mode == "rotation":
                        close(value(now, "unique_requests"), 8)
                close(
                    value("turnover", "lost"),
                    value("turnover", "still_feasible")
                    + value("turnover", "no_longer_feasible"),
                )
                close(
                    value("change", "classes90"),
                    value("turnover", "added") - value("turnover", "lost"),
                )
                if name != "High" and mode == "native":
                    close(
                        value("new", "classes90"),
                        read(fold + "-levels")[name]["0-64-classes90"]["estimate"],
                    )
    print(
        "OK: six matched seed-19 arms, B-37, IL, 16 guidance interventions and 184 paired environments"
    )


if __name__ == "__main__":
    assert __debug__
    check()
