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

    def close(a, b):
        assert math.isclose(a, b, abs_tol=2.0e-8), (a, b)

    def paired(data):
        for name, delta in data["high_minus_full"].items():
            a, b = data["full"][name], data["high"][name]
            assert a["logs"] == b["logs"] == delta["logs"] > 0
            close(b["estimate"] - a["estimate"], delta["estimate"])
            for v in [a, b, delta]:
                assert v["low"] <= v["high"] and all(
                    math.isfinite(v[f]) for f in ["low", "high", "estimate"]
                )

    if "resources.json" in seen:
        from statistics import mean, median
        from collections import Counter

        r = read("resources")
        assert set(r) == {"A", "B"}
        for result in r.values():
            assert result["seconds"] == sorted(set(result["seconds"]))
            assert len(result["seconds"]) == len(result["utilization"]) == 25
            assert all(len(v) == 16 for v in result["utilization"])
            u = sum(result["utilization"], [])
            assert len(u) == result["card_samples"] == 400
            assert 0 <= min(u) <= max(u) <= 100
            assert result["process_hist"] == {"2": 400}
            assert 0 < result["min_memory_MiB"] <= result["max_memory_MiB"]
            close(mean(u), result["mean"])
            close(median(u), result["median"])
            progress = result["progress"]
            assert len(progress) == 4
            assert Counter(i for row in progress.values() for i in row["cards"]) == {
                i: 2 for i in range(16)
            }
            for job in progress.values():
                assert len(set(job["cards"])) == len(job["cards"]) == 8
                assert len(job["steps"]) == 25
                assert job["steps"] == sorted(job["steps"])
                assert job["steps"][0] < job["steps"][-1]
    retention = read("retention")
    train = read("train")
    for key in train["full"]["config"]:
        if key != "indices":
            assert train["full"]["config"][key] == train["high"]["config"][key]
    assert train["high"]["config"]["bank"] == "navtrain8_pdms_v1"
    current = str(read("exposure")["epoch"])
    epochs = {current: read("verified")}
    for e, summary in [(current, read("summary"))]:
        assert epochs[e]["full"]["state"] != epochs[e]["high"]["state"]
        for tag, t in epochs[e].items():
            assert t["step"] == int(e) * 665 and t["tensors"] == 562
            assert len(t["frozen"]) == len(t["archive"]) == len(t["state"]) == 64
            if e == current:
                assert train[tag]["weights"] == t["frozen"] and train[tag]["history"][
                    -1
                ]["step"] == 665 * int(current)
                assert (
                    train[tag]["config"]["seed"] == 19
                    and train[tag]["config"]["arm"] == "D0"
                )
        for j, layer in enumerate(["natural", "turn"]):
            x = summary[layer]
            paired(x)
            assert (
                x["sample"]["frames"] == [256, 64][j]
                and x["sample"]["logs"] == [13, 12][j]
            )
            assert sum(map(sum, x["transitions"])) == x["sample"]["frames"]
            for c in x["conditional"].values():
                for k in ["passing", "both_pass"]:
                    if c[k]["logs"]:
                        paired(c[k])
            y = retention[layer]
            assert y["all"]["requests"] == sum(x["sample"]["class_frames"])
            assert y["all"]["requests"] == y["kept"]["requests"] + y["lost"]["requests"]
            assert y["all"]["requests"] == sum(
                y["all_" + str(i)]["requests"] for i in range(8)
            )
            for key, s in y.items():
                assert sum(map(sum, s["matrix"])) == 2 * s["requests"]
                paired(s)
                for tag in ["full", "high"]:
                    close(
                        s[tag]["correct_F_80"]["estimate"]
                        + s[tag]["correct_F_low"]["estimate"],
                        s[tag]["correct_F"]["estimate"],
                    )
            for a in range(4):
                for b in range(4):
                    assert (
                        y["all"]["matrix"][a][b]
                        == y["kept"]["matrix"][a][b] + y["lost"]["matrix"][a][b]
                    )
            for tag in ["full", "high"]:
                z = {k: v["estimate"] for k, v in x[tag].items()}
                close(z["tracked_F_hit"], y["all"][tag]["correct_F"]["estimate"])
                close(
                    z["PDMS"]
                    + sum(
                        z[k + "_loss"] for k in ["gate", "progress", "ttc", "comfort"]
                    ),
                    1,
                )
                close(z["F"], z["F_and_PDMS_atleast80"] + z["F_and_PDMS_below80"])
                test = read("sensitivity")[tag]["2-" + str(j)]
                close(
                    test["threshold"]["1.0"]["pair"]["both_correct"], z["both_correct"]
                )
                for v in test["distinct"].values():
                    assert len(v) == 7 and sorted(v) == v
                if e == current:
                    report = read(tag + "-report")["2-" + str(j)]
                    for k, v in report["solo"].items():
                        close(v, z[k])
                    close(
                        report["control"]["paired"]["both_correct"], z["both_correct"]
                    )
                    for k in ["classes", "witness", "F"]:
                        close(report["coverage"]["0-64"][k], z["0-64-" + k])
    exposure = read("exposure")
    cfg = read("table")
    assert exposure["slots"] == 85109 * int(current) and exposure["steps"] == 665 * int(
        current
    )
    assert (
        exposure["retained"] == cfg["eligible"]
        and exposure["substituted"] == int(current) * 1782
    )
    assert sum(exposure["high_counts"]) == exposure["high_pairs"] == 194082
    assert sum(exposure["full_counts"]) == exposure["full_pairs"] == 240169
    assert sum(map(sum, exposure["common_transition"])) == 83327 * int(current)
    assert (
        sum(exposure["common_transition"][i][i] for i in range(8))
        == exposure["same_class_shared"]
    )
    assert exposure["same_plan_shared"] <= exposure["same_class_shared"]
    for tag in ["original", "high"]:
        assert (
            cfg[tag]["indices"]
            == train["full" if tag == "original" else tag]["config"]["indices"]
        )
        ref = exposure[tag]
        for k in ("slots", "unique"):
            assert ref["all"][k] == sum(z[k] for z in ref["by_class"].values())
        for k in ("PDMS", "progress", "F", "good80", "good90"):
            close(
                ref["all"][k],
                sum(z[k] * z["slots"] for z in ref["by_class"].values())
                / exposure["slots"],
            )
    assert exposure["high"]["all"]["F"] == 1
    h = read("history")
    for e, layer_data in h.items():
        for layer, both in layer_data.items():
            paired(both)
            decomp = read("cross-e" + e)[layer]
            D = decomp["shared_noise"]
            pairs = decomp["counts"]
            assert decomp["frames"] == sum(map(sum, pairs))
            assert decomp["same"] == sum(pairs[j][j] for j in range(8))
            assert list(map(sum, pairs)) == decomp["choices"]["full"]["counts"]
            assert list(map(sum, zip(*pairs))) == decomp["choices"]["high"]["counts"]
            for name, v in D["total"].items():

                def value(k):
                    return D[k][name]["estimate"]

                close(v["estimate"], value("generator") + value("route"))
                close(v["estimate"], value("same_choice") + value("changed_choice"))
                close(
                    v["estimate"],
                    value("model_high_route_high") - value("model_full_route_full"),
                )
                close(value("route"), (value("on_full") + value("on_high")) / 2)
                close(
                    value("generator"), (value("given_full") + value("given_high")) / 2
                )
            paired(decomp["quality"])
            for tag in ["full", "high"]:
                a = decomp["quality"][tag]
                for key, raw in [
                    ("both0", "both_correct"),
                    ("stable0", "stable_pair"),
                    ("solo0", "F"),
                    ("pool_classes0", "0-64-classes"),
                    ("solo80", "F_and_PDMS_atleast80"),
                ]:
                    close(a[key]["estimate"], both[tag][raw]["estimate"])
                for col in ["both", "stable", "single", "pool_classes", "solo"]:
                    assert (
                        a[col + "0"]["estimate"]
                        >= a[col + "80"]["estimate"]
                        >= a[col + "90"]["estimate"]
                    )
                if e == current:
                    for col, entry in both[tag].items():
                        expected = (
                            retention[layer]["all"][tag][col]
                            if col == "correct_F_80"
                            else read("summary")[layer][tag][col]
                        )
                        close(entry["estimate"], expected["estimate"])
    idx = read("checkpoints")["runs"]["D0-19"]
    assert int(current) in idx["scored"] and not idx["pending"]
    assert idx["requested"] == [1, 5, 20, 50, *range(100, 201, 10)]
    assert all(
        t["step"] == t["epoch"] * 665 and len(t["sha256"]) == 64
        for t in idx["best"].values()
    )
    print(
        "PASS",
        len(seen),
        "digests | two D0 models | paired intervals | fixed requests | shared noise decomposition",
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    check()
