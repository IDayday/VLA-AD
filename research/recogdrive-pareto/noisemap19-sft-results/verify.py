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
    x = read("summary")
    assert (
        x["status"] == "in progress"
        and x["epoch"] == 1
        and x["IL_navtest"]["frames"] == 12146
    )
    design = read("exposure")
    tr, val = design["folds"]
    assert [tr["frames"], val["frames"]] == [85109, 18179]
    assert tr["plans"] + val["plans"] == 6361295
    for a in (tr, val):
        assert (
            sum(a["historical"]) == a["frames"]
            and sum(a["sources"]) == sum(a["class_counts"]) == a["plans"]
        )
    for seed, v in design["seeds"].items():
        prev = 0
        for j in (1, 5, 20, 50, 100, 150, 200):
            w = v["exposure"][str(j)]
            assert prev <= w["unique"] <= tr["plans"]
            prev = w["unique"]
            for key in ("log", "class"):
                assert sum(w["unique_" + key]) == prev
                assert sum(w["repeat_" + key]) + prev == j * tr["frames"]
    train = read("train")
    assert len(train) == 8
    for seed in (19, 37):
        rows = [a for a in train.values() if a["config"]["seed"] == seed]
        assert len(rows) == (6 if seed == 19 else 2)
        assert len({a["config"]["trunk"] for a in rows}) == 1
        for row in rows:
            a = row["config"]
            assert (
                a["initialization"] == "stage2"
                and a["indices"] == design["seeds"][str(seed)]["indices"]
            )
            assert (
                not a["probe"]
                and a["epochs"] == 200
                and a["steps"] == 665
                and a["train"] == 85109
            )
            assert row["history"][0]["world"] == 8
            if seed == 19:
                assert row["history"][-1]["step"] == 665 and len(row["weights"]) == 64
    probes = read("probes")
    assert (
        probes["ddp-test"]["end"] == 16
        and probes["il-D0"]["end"] == probes["il-B"]["end"] == 128
    )
    assert probes["quick"]["grad_diff"] == 0
    assert probes["memory5"]["tracked"][-1] == probes["memory5"]["request"] and all(
        probes["memory5"]["all_five"][-1]
    )
    for key, v in read("bank").items():
        assert v["peak_t"] == max(range(100), key=v["G_log_equal"].__getitem__)
    for j, layer in enumerate(["natural", "turn"]):
        ci = read("bootstrap-" + layer)
        for name, i in x["eval_natural"].items():
            data = read("replay-" + name)
            r = data["2-" + str(j)]
            if j == 0:
                assert (
                    r["solo"] == i["solo"]
                    and r["control"]["paired"] == i["pair"]
                    and r["coverage"]["0-64"] == i["K64"]
                )
            for row in data.values():
                ctrl = row["control"]
                c = ctrl["paired"]
                assert sum(c["counts"].values()) == c["pair_trials"]
                assert abs(sum(c[k] for k in c["counts"]) - 1) < 1e-9
                assert (
                    len(ctrl["directed"]) == 56
                    and sum(sum(t) for t in row["confusion"])
                    == ctrl["scenes"] * ctrl["keys"] * 8
                )
                for mode in ("0", "1"):
                    if mode + "-1" in row["coverage"]:
                        for metric in ["classes", "best", "witness", "outside"]:
                            a = [
                                row["coverage"][mode + "-" + str(n)][metric]
                                for n in (1, 2, 4, 8, 16, 32, 64)
                            ]
                            assert sorted(a) == a
            for k in [
                "both_correct",
                "stable_pair",
                "permutation",
                "excess",
                "stable_permutation",
            ]:
                assert abs(ci[name][k]["estimate"] - r["control"]["paired"][k]) < 1.0e-9
            for k in ["PDMS", "F", "NC", "progress"]:
                assert abs(ci[name][k]["estimate"] - r["solo"][k]) < 1.0e-9
        for key in ("PDMS", "F", "0-64-classes", "0-64-F"):
            vals = {k: v[key]["estimate"] for k, v in ci.items()}
            assert math.isclose(vals["D0-B"], vals["D0"] - vals["B"], abs_tol=1.0e-10)
            assert math.isclose(
                vals["interaction"], vals["D0-B"] - vals["C-A"], abs_tol=1.0e-10
            )
    print(
        "PASS |",
        len(seen),
        "digests | Stage 2 epoch 1 | 8 launches | 9 replay groups | 4 strata | paired intervals",
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    check()
