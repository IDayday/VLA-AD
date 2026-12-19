"""Offline checks for the public early snapshot. No private dataset required."""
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
        assert math.isclose(x, y, abs_tol=2e-8), (x, y)

    def shortfall(x):
        close(
            sum(
                x[k]
                for k in [
                    "PDMS",
                    "gate_loss",
                    "progress_loss",
                    "ttc_loss",
                    "comfort_loss",
                ]
            ),
            1.0,
        )

    def paired(d):
        for key, v in d["high_minus_full"].items():
            a, b = d["full"][key], d["high"][key]
            close(v["estimate"], b["estimate"] - a["estimate"])
            assert v["logs"] == a["logs"] == b["logs"] > 0
            for w in (a, b, v):
                assert (
                    all(math.isfinite(w[k]) for k in ["estimate", "low", "high"])
                    and w["low"] <= w["high"]
                )

    train = read("train")
    table = read("table")
    goals = read("targets")
    results = read("summary")
    assert (
        table["slots"] == 85109
        and table["eligible"] == 83327
        and table["absent"] == 1782
    )
    assert (
        table["plans"] == 2404826
        and table["multi"] == 60733
        and table["fill_bounds"] == [204, 205]
    )
    assert train["full"]["weights"] != train["high"]["weights"]
    for name, tag, matched in [
        ("full", "original", "common_raw"),
        ("high", "high", "common_high"),
    ]:
        tr = train[name]
        c = tr["config"]
        for key in train["full"]["config"]:
            if key != "indices":
                assert c[key] == train["full"]["config"][key]
        assert (
            c["indices"] == table[tag]["indices"]
            and len(tr["weights"]) == len(c["trunk"]) == 64
        )
        assert (
            c["seed"] == 19
            and c["arm"] == "D0"
            and c["initialization"] == "stage2"
            and c["scale"] == 0.2
        )
        assert (
            c["train"] == 85109
            and c["steps"] == 665
            and c["val"] == 18179
            and c["epochs"] == 200
            and not c["probe"]
        )
        assert (
            tr["history"][0]["world"] == 8 and tr["history"][0]["trainable"] == 34637051
        )
        assert (
            tr["history"][-1]["phase"] == "epoch" and tr["history"][-1]["step"] == 665
        )
        for label, desc, n in [
            ("table", tag, 85109 * 200),
            ("common", matched, 83327 * 200),
            ("epoch1", None, 85109),
        ]:
            a = goals[name][label]
            assert a["all"]["rows"] == sum(v["rows"] for v in a["classes"]) == n
            for v in [a["all"]] + a["classes"]:
                shortfall(v)
            if desc:
                assert [v["rows"] for v in a["classes"]] == table[desc]["classes"]
                close(a["all"]["PDMS"], table[desc]["scores"][0])
                close(a["all"]["progress"], table[desc]["scores"][3])
        report = read(name + "-report")
        assert set(report) == {"1-0", "1-1", "2-0", "2-1"}
        for key, r in report.items():
            ctrl = r["control"]
            assert ctrl["scenes"] == {"1-0": 128, "1-1": 64, "2-0": 256, "2-1": 64}[key]
            assert (
                ctrl["keys"] == int(key[0])
                and sum(ctrl["paired"]["counts"].values())
                == ctrl["paired"]["pair_trials"]
            )
            assert sum(map(sum, r["confusion"])) == ctrl["scenes"] * 8 * ctrl["keys"]
            for m in ["classes", "witness", "best"]:
                vals = [r["coverage"][f"0-{k}"][m] for k in (1, 2, 4, 8, 16, 32, 64)]
                assert sorted(vals) == vals
        for j, category in enumerate(["natural", "turn"]):
            raw = report[f"2-{j}"]
            d = results[category]
            x = {k: v["estimate"] for k, v in d[name].items()}
            for k, v in raw["solo"].items():
                close(x[k], v)
            for k in ["both_correct", "stable_pair", "permutation", "excess"]:
                close(x[k], raw["control"]["paired"][k])
            for k in ["classes", "F", "outside", "witness"]:
                close(x["0-64-" + k], raw["coverage"]["0-64"][k])
            shortfall(x)
            shortfall({k[5:]: v for k, v in x.items() if k.startswith("pool_")})
            close(x["F"], x["F_and_PDMS_atleast80"] + x["F_and_PDMS_below80"])
            paired(d)
            for layer, y in d["conditional"].items():
                for kind in ["passing", "both_pass"]:
                    z = y[kind]
                    counts = z["counts"][name]
                    assert 0 <= counts["below80"] <= counts["passed"] <= y["trials"]
                    if z["logs"]:
                        paired(z)
                        close(
                            z[name]["PDMS"]["estimate"],
                            1 - 5 / 12 * (1 - z[name]["progress"]["estimate"]),
                        )
            t = d["transitions"]
            assert sum(map(sum, t)) == d["sample"]["frames"] == raw["control"]["scenes"]
            if name == "high":
                t = list(zip(*t))
            assert (
                sum(t[1])
                == d["conditional"]["solo"]["passing"]["counts"][name]["below80"]
            )
            assert (
                sum(t[1][1:]) + sum(t[2][1:])
                == d["conditional"]["solo"]["both_pass"]["counts"][name]["passed"]
            )
    checkpoints = read("checkpoints")
    index = checkpoints["runs"]["D0-19"]
    assert index["requested"] == [1, 5, 20, 50, *range(100, 201, 10)] and index[
        "scored"
    ] == [1]
    assert not index["pending"] and set(index["best"]) == set(
        checkpoints["policy"]["promote"]
    )
    for b in index["best"].values():
        assert len(b["sha256"]) == 64 and b["step"] == 665 * b["epoch"]
    for node in ("a", "b"):
        frames = read("cards-" + node)
        assert len(frames) == 5 and frames[-1]["utc"] - frames[0]["utc"] >= 120
        for frame in frames:
            assert len(frame["cards"]) == 16 and len(frame["runs"]) == 4
            for c in frame["cards"]:
                assert (
                    len(c["tasks_mib"]) == 2
                    and sum(c["index"] in r["cards"] for r in frame["runs"].values())
                    == 2
                )
        for job, run in frames[0]["runs"].items():
            assert frames[-1]["runs"][job]["step"] > run["step"]
    print(
        "PASS",
        len(seen),
        "digests, D0 seed 19, 665 steps, 4 strata, score decomposition, conditional progress, 32 cards",
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    check()
