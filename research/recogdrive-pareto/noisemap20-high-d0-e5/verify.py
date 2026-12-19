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

    r = read("rates")
    for mode, total in [("single", 2), ("double", 4)]:
        x = r[mode]
        assert len(x["records"]) == total
        for key, w in x["records"].items():
            assert all(
                v["rows"] == 89592
                and v["end"] - v["start"] == 700
                and v["start"] < v["epoch"] * 665 <= v["end"]
                for v in w
            )
            close(
                sum(v["rows"] for v in w)
                / sum(v["elapsed_b"] - v["elapsed_a"] for v in w),
                x["job_rows_s"][key],
            )
        close(sum(x["job_rows_s"].values()) / 16, x["node_rows_per_card_s"])
    close(
        r["double"]["node_rows_per_card_s"] / r["single"]["node_rows_per_card_s"],
        r["ratio"],
    )
    retention = read("retention")
    train = read("train")
    for key in train["full"]["config"]:
        if key != "indices":
            assert train["full"]["config"][key] == train["high"]["config"][key]
    assert train["high"]["config"]["bank"] == "navtrain8_pdms_v1"
    epochs = read("verified")
    for e, summary in [("1", read("epoch1")), ("5", read("summary"))]:
        assert epochs[e]["full"]["state"] != epochs[e]["high"]["state"]
        for tag, t in epochs[e].items():
            assert t["step"] == int(e) * 665 and t["tensors"] == 562
            assert len(t["frozen"]) == len(t["archive"]) == len(t["state"]) == 64
            if e == "5":
                assert (
                    train[tag]["weights"] == t["frozen"]
                    and train[tag]["history"][-1]["step"] == 3325
                )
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
            y = retention[e][layer]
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
                test = read("sensitivity")[e][tag]["2-" + str(j)]
                close(
                    test["threshold"]["1.0"]["pair"]["both_correct"], z["both_correct"]
                )
                for v in test["distinct"].values():
                    assert len(v) == 7 and sorted(v) == v
                if e == "5":
                    report = read(tag + "-report")["2-" + str(j)]
                    for k, v in report["solo"].items():
                        close(v, z[k])
                    close(
                        report["control"]["paired"]["both_correct"], z["both_correct"]
                    )
                    for k in ["classes", "witness", "F"]:
                        close(report["coverage"]["0-64"][k], z["0-64-" + k])
    idx = read("checkpoints")["runs"]["D0-19"]
    assert idx["scored"] == [1, 5] and not idx["pending"]
    assert idx["requested"] == [1, 5, 20, 50, *range(100, 201, 10)]
    assert all(
        t["step"] == t["epoch"] * 665 and len(t["sha256"]) == 64
        for t in idx["best"].values()
    )
    print(
        "PASS",
        len(seen),
        "digests | epochs 1 and 5 | seed 19 | fixed requests | paired intervals | two 16-card schedules",
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    check()
