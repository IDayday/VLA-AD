"""Run with python -IB verify.py. Requires only the Python standard library."""
import ast
import csv
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parent
groups = (
    "full-50",
    "high-50",
    "value",
    "p1-value",
    "p1-transfer",
    "mf-fixed",
    "mf-relative",
    "mf-expectation",
    "mf-joint",
    "p2-allocation",
)


def load(name):
    def reject(value):
        raise ValueError(value)

    return json.loads((root / (name + ".json")).read_text(), parse_constant=reject)


def pt(d, scale=100):
    if isinstance(d, dict):
        v = [d["mean"] if "mean" in d else d["estimate"]] + (
            d["ci95"] if "ci95" in d else [d["low"], d["high"]]
        )
    else:
        v = d
    assert len(v) == 3 and all(math.isfinite(x) for x in v)
    return [x * scale for x in v]


def summary():
    a = load("full-50/natural-paired")
    z = load("high-50/summary")["natural"]["high_minus_full"]
    c = load("high-50/cross-e50")["natural"]["quality"]["high_minus_full"]
    sc = load("p2-allocation/50/checks")
    both = load("high-50/verified")
    assert both["full"]["archive"] == sc["D0"]["checkpoint"]
    assert both["high"]["archive"] == sc["High"]["checkpoint"]
    grid = [1, 5, 20, 50] + list(range(100, 201, 10))
    for p in ["high-50/checkpoints", "full-50/retained"]:
        assert load(p)["epochs"] == grid
    answer = dict(
        task="bde326eb379ef2c352b2bd0a2066ebb4e8f50308",
        unit="points (percent scale) or classes, [estimate, low95, high95]. Paired descriptive intervals.",
        epoch=50,
        steps=33250,
        planner_seed=19,
        assessment=grid,
        control={
            k: pt(a["D0-neg"][k]) for k in ("both_correct", "stable_pair", "PDMS", "F")
        },
        high_minus_full={
            k: pt(z[k])
            for k in (
                "both_correct",
                "stable_pair",
                "PDMS",
                "F",
                "progress",
                "DAC",
                "NC",
                "TTC",
            )
        },
        high_quality={
            k: pt(c[k], 1 if k.startswith("pool_classes") else 100)
            for k in ("both90", "stable90", "pool_classes90", "solo_R")
        },
        choice={},
    )
    metrics = (
        "PDMS",
        "R",
        "F",
        "progress",
        "pass90",
        "feasible_hit",
        "NC",
        "DAC",
        "TTC",
    )
    for e in [20, 50]:
        path = f"p1-value/{e}/"
        extra = f"p1-transfer/{e}/"
        source = load(path + "one")
        d = source["natural"]["models"]
        big = load(path + "natural-additional")["vs_D0"]
        other = load(extra + "larger")["comparisons"]
        panel = load(extra + "panel")
        assert source["keys"] == [701, 709, 719, 727]
        assert load(path + "extended-replay")["total_single"] == 24576
        assert load(path + "fit-replay")["2048"]["calls"] == 32768
        assert source["natural"]["logs"] == 13 and panel["logs"] == 31
        if e == 50:
            assert source["checkpoint"]["D0"] == both["full"]["archive"]
            assert panel["checkpoint"]["High"] == both["high"]["archive"]
        pairs = {
            "D0hr_minus_D0": d["D0hr"]["vs_first"],
            "D10hr_minus_D10": d["D10hr"]["vs_D10"],
            "VR_minus_D0": d["VR"]["vs_first"],
            "FullR_minus_D0": big["FullR"]["vs_first"],
            "FullFP_minus_D0": big["FullFP"]["vs_first"],
            "transfer_FullFP_minus_D0": other["D0"]["models"]["FullFP"]["vs_first"],
            "transfer_FullFP_minus_B": other["B"]["models"]["FullFP"]["vs_first"],
        }
        answer["choice"][str(e)] = {
            k: {m: pt(v[m]) for m in metrics if m in v} for k, v in pairs.items()
        }
    t = load("p2-allocation/50/eval-pairs")["D0-neg"]
    sel = (
        "executed_classes",
        "attained_classes",
        "matched_classes",
        "feasible_best_zero_empty",
        "F",
        "NC",
        "R",
    )
    answer["allocation"] = {
        k: pt(t["interaction"][k], 1 if "classes" in k else 100) for k in sel
    }
    answer["allocation"]["uniform_best_absolute_difference"] = pt(
        t["by_arm"]["uniform"]["feasible_best_zero_empty"]
    )
    answer["allocation"]["after_first_failed_attempt"] = pt(
        t["common"]["1"]["hit"]["interaction"]
    )
    total = sum(
        load("mf-" + model + "/training")["totals"]["slots"]
        for model in ("fixed", "relative", "joint")
    )
    assert total == 14745600
    keys = load("mf-expectation/eval-relative-top1")["arms"]
    fixed = load("mf-expectation/eval-fixed-top1")["arms"]
    gas = load("mf-joint/eval-top1-means")["noise"]["arms"]
    for fold in ("cal", "eval"):
        assert (
            load("mf-expectation/" + fold + "-source")["file"]
            == load("mf-joint/" + fold + "-reference")["standard"]["file"]
        )
    answer["mf"] = dict(
        online_training_calls=total,
        seeds=[19, 37, 71],
        additional_keys=32,
        fixed_iid=pt(fixed["iid"]["last_minus_initial"]["R"]),
        relative_iid=pt(keys["iid"]["last_minus_initial"]["R"]),
        relative_mixture=pt(keys["mixture"]["last_minus_initial"]["R"]),
        relative_mixture_minus_iid=pt(keys["mixture"]["last_minus_iid"]["R"]),
        noise_iid=pt(gas["iid"]["mean"]["R"]),
    )
    return answer


def verify():
    seen = set()
    for line in (root / "files.sha256").read_text().splitlines():
        h, n = line.split("  ", 1)
        assert n not in seen and ".." not in Path(n).parts and not Path(n).is_absolute()
        seen.add(n)
        assert hashlib.sha256((root / n).read_bytes()).hexdigest() == h, n
    assert seen == {
        str(p.relative_to(root))
        for p in root.rglob("*")
        if p.is_file() and p != root / "files.sha256" and "__pycache__" not in p.parts
    }
    for name in sorted(seen):
        if name.endswith(".py"):
            ast.parse((root / name).read_text(), filename=name)
        if name.endswith(".json"):
            load(name[:-5])
    for d in groups:
        subprocess.run([sys.executable, "-IB", "verify.py"], cwd=root / d, check=True)
    with tempfile.TemporaryDirectory() as f:
        path = Path(f) / "primary.csv"
        subprocess.run(
            [
                sys.executable,
                "-IB",
                str(root / "p1-value/code/public_table.py"),
                str(path),
            ],
            check=True,
        )
        assert path.read_bytes() == (root / "p1-value/primary.csv").read_bytes()
        with path.open() as rows:
            assert len(list(csv.DictReader(rows))) == 192
    assert summary() == load("summary")
    print(
        "PASS",
        len(seen),
        "files plus manifest, all public result groups and primary tables",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    if sys.argv[1:] == ["--summary"]:
        print(json.dumps(summary(), ensure_ascii=False, allow_nan=False, indent=2))
    else:
        verify()
