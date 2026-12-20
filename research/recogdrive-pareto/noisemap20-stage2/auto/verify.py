"""Reproduce audit checks of public aggregate evidence without model weights."""

import ast
import hashlib
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parent


def eq(a, b):
    assert math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-7), (a, b)


def delta(stats, pairs):
    for key, metrics in pairs.items():
        p, q = key.split("_vs_")
        for k, (v, lo, hi) in metrics.items():
            assert all(map(math.isfinite, (v, lo, hi))) and lo <= hi
            if k in stats[p] and k in stats[q]:
                eq(stats[p][k][0] - stats[q][k][0], v)
        if "fail_to_pass" in metrics:
            eq(metrics["fail_to_pass"][0] - metrics["pass_to_fail"][0], metrics["F"][0])


def main():
    files = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file() and p.name != "files.sha256"
    }
    assert files == {
        s[66:]: s[:64] for s in (root / "files.sha256").read_text().splitlines()
    }
    for name in files:
        if name.endswith(".py"):
            ast.parse((root / name).read_text())
    report = json.loads((root / "report.json").read_bytes())
    tr = report["training"]
    t, cfg = tr["teacher"], tr["settings"]
    assert sum(t["counts"]) == t["records"] == 8192
    assert sum(t["counts"][1:]) == sum(t["classes"]) == t["kept"] == 6642
    assert sum(t["sft_classes"]) == 8 * t["kept"]
    assert t["calls"] == 8192 * 8 * 3
    assert t["protocol"] == cfg["protocol"] == files["code/protocol.md"]
    assert t["file"] == cfg["teacher"] and cfg["code"] == files["code/train_auto.py"]
    assert (
        cfg["epochs"] == 4
        and cfg["steps_per_epoch"] == 208
        and cfg["micro"] == 16
        and cfg["batch"] == 128
    )
    assert set(tr["arms"]) == {"explicit", "joint"}
    for arm, data in tr["arms"].items():
        d = data["outcome"]
        assert d["frames"] == t["kept"] * 4 * 4 == 106272 and d["steps"] == 4 * 208
        assert d["frozen"] == cfg["frozen"] and (d["auto_norm"] > 0) == (arm == "joint")
        assert d["final"] == data["epochs"][-1]["weights"]
        assert all(
            (r["grad8"] > 0) == (arm == "joint") and r["ordinary_grad"] > 0
            for r in data["epochs"]
        )
    for ix, one in enumerate(report["single"]):
        assert (one["frames"], one["logs"]) == [(256, 13), (992, 31)][ix]
        assert one["keys"] == [[701, 709, 719, 727], [829, 839]][ix]
        assert len(one["policies"]) == 10
        stats = {}
        for name, raw in one["policies"].items():
            s = stats[name] = raw["stats"]
            if name not in ("D0", "B", "A"):
                arm = "joint" if name.startswith("joint") else "explicit"
                assert raw["weights"] == tr["arms"][arm]["outcome"]["final"]
            if name == "D0":
                assert raw["weights"] == cfg["start"]
            assert raw["native_max_error"] < 0.002 and (
                ("M" in s) == (name not in ("A", "B", "jointAuto"))
            )
            assert len(raw["by_key"]) == len(one["keys"])
            eq(sum(raw["by_key"]) / len(one["keys"]), s["PDMS"][0])
            eq(s["weighted_progress"][0] + s["weighted_other"][0], s["PDMS"][0])
            assert 0 <= s["R"][0] <= min(s["F"][0], s["PDMS"][0]) + 1.0e-7
            if "M" in s:
                assert 0 <= s["MP"][0] <= s["M"][0] <= s["F"][0] <= 100.00001
        delta(stats, one["contrasts"])
        print(
            one["frames"],
            "AUTO minus explicit MatchFloor",
            one["contrasts"]["jointAuto_vs_explicitMatch"]["PDMS"],
        )
    assert [g["frames"] for g in report["control"]] == [256, 64, 992]
    for r in report["control"]:
        assert 0 < r["eligible"] <= r["frames"] and set(r["policies"]) == {
            "D0",
            "joint",
            "explicit",
        }
        for stats in r["policies"].values():
            assert (
                0
                <= stats["stable90"][0]
                <= stats["stable"][0] + 1e-7
                <= stats["pair"][0] + 2e-7
            )
            assert (
                0 <= stats["fixed_classes90"][0] <= stats["fixed_classes"][0] <= 8.00001
            )
        delta(r["policies"], r["contrasts"])
    lib = json.loads((root / "library.json").read_bytes())
    spec = lib["training"]
    for label, name in [("protocol", "library.md"), ("code", "library.py")]:
        assert spec["study"][label] == files["code/" + name]
    stud = spec["study"]
    assert (stud["eligible"], stud["common"], stud["different"]) == (5861, 781, 3287)
    assert stud["exposures"] == 8 * (stud["eligible"] + stud["common"]) == 53136
    eq(stud["fraction"], stud["different"] / stud["eligible"])
    common = spec["common"]
    assert common["code"] == files["code/train_auto.py"]
    assert common["start"] == cfg["start"] and common["epochs"] == 4
    assert common["steps_per_epoch"] == 208 and not common["probe"]
    assert set(spec["runs"]) == {"bank", "same", "explicit"}
    for label, run in spec["runs"].items():
        assert run["targets"] == (
            stud["teacher"] if label == "explicit" else stud["arms"][label]["file"]
        )
        end = run["final"]
        assert (end["steps"], end["frames"], end["overflows"], end["auto_norm"]) == (
            832,
            106272,
            0,
            0,
        )
        assert len(end["final"]) == 64 and end["frozen"] == common["frozen"]
        if label == "explicit":
            assert end == tr["arms"]["explicit"]["outcome"]

    def check_pairing(stats, pairs, ref):
        assert set(pairs) == {"explicit_vs_bank", "same_vs_bank", "explicit_vs_same"}
        assert set(stats) == set(spec["runs"])
        delta(stats, pairs)
        for k, v in pairs["explicit_vs_bank"].items():
            eq(v[0], pairs["same_vs_bank"][k][0] + pairs["explicit_vs_same"][k][0])
            eq(stats["explicit"][k][0], ref[k][0])

    assert len(lib["deployment"]) == 2 and len(lib["control"]) == 3
    for item, orig in zip(lib["deployment"], report["single"]):
        assert set(item) == {"Raw", "Only", "Match"}
        for kind, one in item.items():
            assert all(one[k] == orig[k] for k in ("frames", "logs", "keys"))
            check_pairing(
                one["policies"],
                one["contrasts"],
                orig["policies"]["explicit" + kind]["stats"],
            )
        print(
            one["frames"],
            "explicit minus bank, Match",
            item["Match"]["contrasts"]["explicit_vs_bank"]["PDMS"],
        )
    for one, orig in zip(lib["control"], report["control"]):
        assert all(one[k] == orig[k] for k in ("frames", "logs", "eligible"))
        check_pairing(one["policies"], one["contrasts"], orig["policies"]["explicit"])
    print("AUTO audit passed", len(files), "files")


if __name__ == "__main__":
    main()
