"""Offline checks for the synchronized B/D0 checkpoint."""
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
        assert math.isclose(a, b, abs_tol=1.0e-8), (a, b)

    training = read("training")
    assert training["seed"] == 19 and training["steps"] == 13300
    design = training["design"]
    assert sum(design["unique_class"]) == design["unique"] == 1023008
    assert sum(design["repeat_class"]) + design["unique"] == 85109 * 20
    a, b = training["runs"]["B"], training["runs"]["D0"]
    assert a["checkpoint"] != b["checkpoint"]
    assert dict(a["config"], arm="D0") == b["config"]
    for r in a, b:
        assert [k["step"] for k in r["epochs"]] == list(range(665, 13301, 665))
    summary = read("summary")
    for turn, tag in enumerate(["natural", "turn"]):
        d = read(tag)
        for i, e in enumerate(["1", "5", "20"]):
            m = d[e]["contrasts"]
            t = d[e]["pass_table"]
            assert sum(map(sum, t["rows_B_columns_D0"])) == [256, 64][turn]
            assert t["rows_B_columns_D0"][1][1] == t["both_pass_frames"]
            for name in ["B", "D0", "D0-B"]:
                for label, val in summary[tag][e][name].items():
                    close(m[name][label]["estimate"], val)
                x = m[name]
                close(
                    x["PDMS"]["estimate"]
                    + sum(
                        x[k + "_loss"]["estimate"]
                        for k in ["ttc", "comfort", "gate", "progress"]
                    ),
                    float(name != "D0-B"),
                )
                if i > 0:
                    old = d[["1", "5"][i - 1]]["contrasts"]
                    for label, value in m[name + "_change"].items():
                        close(
                            value["estimate"],
                            x[label]["estimate"] - old[name][label]["estimate"],
                        )
                if name == "D0-B":
                    for k, v in x.items():
                        close(
                            v["estimate"],
                            m["D0"][k]["estimate"] - m["B"][k]["estimate"],
                        )
                    continue
                for k in [1, 2, 4, 8, 16, 32, 64]:
                    cls = [
                        x[f"0-{k}-{s}"]["estimate"]
                        for s in ["classes", "classes80", "classes90", "outside90"]
                    ]
                    assert (
                        sorted(cls, reverse=True) == cls and 0 <= cls[-1] <= cls[0] <= 8
                    )
                if i < 2:
                    continue
                report = read(name)[f"2-{turn}"]
                for k, v in report["solo"].items():
                    close(v, x[k]["estimate"])
                ctrl = report["control"]["paired"]
                for k in [
                    "both_correct",
                    "permutation",
                    "stable_pair",
                    "stable_permutation",
                ]:
                    close(ctrl[k], x[k]["estimate"])
                close(
                    sum(
                        ctrl[k]
                        for k in [
                            "both_correct",
                            "unchanged_feasible",
                            "changed_wrong",
                            "any_failure",
                        ]
                    ),
                    1.0,
                )
                assert sum(ctrl["counts"].values()) == ctrl["pair_trials"]
                var = read("sensitivity")[name][f"2-{turn}"]
                assert var["threshold"]["1.0"]["change"] == 0
                close(
                    var["threshold"]["1.0"]["pair"]["both_correct"],
                    ctrl["both_correct"],
                )
                for col in var["distinct"].values():
                    assert col == sorted(col)
                for k in [1, 2, 4, 8, 16, 32, 64]:
                    for label, val in report["coverage"][f"0-{k}"].items():
                        close(val, x[f"0-{k}-{label}"]["estimate"])
    print("OK: B/D0, 13300 updates, three matched checkpoints, independent strata")


if __name__ == "__main__":
    check()
