"""Reproduce the Edge tables from the released frame scores. Standard library only."""
import csv
import gzip
import hashlib
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
METRICS = ("nc", "dac", "ttc", "c", "pdms", "rc", "hdscore")
SEEDS = ("20261121", "20261122", "20261123")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(value, target, label):
    check(math.isclose(value, target, abs_tol=1e-12, rel_tol=0),
          f"{label}: {value} != {target}")


def scores(group):
    return {key: mean(row[key] for row in group) for key in METRICS}


def compare(actual, expected):
    for key in METRICS:
        close(actual[key], expected[key], key)


def main():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        check(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
    summary = json.loads((ROOT / "results.json").read_text())
    groups = defaultdict(dict)
    scenarios = {}
    frames = 0
    with (ROOT / "episodes.csv").open(newline="") as ep, gzip.open(
            ROOT / "frame_scores.csv.gz", "rt", newline="") as raw:
        pairs = itertools.zip_longest(csv.DictReader(ep), csv.reader(raw))
        for n, (row, codes) in enumerate(pairs, 1):
            check(row and codes and row["id"] == codes[0] == str(n), f"row {n}")
            length = int(row["frames"])
            check(len(codes) == length + 1 and length > 0, f"frame count {n}")
            frames += length
            sums = [0.] * 5
            for code in codes[1:]:
                nc, area, ttc, comfort = map(int, code)
                check(max(nc, ttc, comfort) <= 1 and area <= 2, code)
                dac = area / 2
                pdms = nc * dac * (5 * ttc + 2 * comfort) / 7
                for i, item in enumerate((nc, dac, ttc, comfort, pdms)):
                    sums[i] += item
            values = dict(zip(METRICS, (v / length for v in sums)))
            values["rc"] = float(row["rc"])
            values["hdscore"] = values["pdms"] * values["rc"]
            compare(values, {k: float(row[k]) for k in METRICS})
            group = groups[row["model"], row["controller"]]
            scene = row["scenario_id"]
            key = scene, row["seed"]
            check(key not in group, f"duplicate {key}")
            group[key] = values
            info = tuple(row[k] for k in ("dataset", "reconstruction", "yaml_sha256", "simulator_seed"))
            check(scenarios.setdefault(scene, info) == info, scene)
    check(len(scenarios) == 436 and len({v[1] for v in scenarios.values()}) == 81, "population")
    check(len(groups) == 4 and frames == 388327, "coverage")
    expected = set(itertools.product(scenarios, SEEDS))
    for (model, controller), group in groups.items():
        check(group.keys() == expected, "seed coverage")
        ref = summary["results"][model][controller]
        by_scene = {s: scores([group[s, seed] for seed in SEEDS]) for s in scenarios}
        result = scores(list(by_scene.values()))
        compare(result, ref["scenario_mean"])
        for seed in SEEDS:
            compare(scores([group[s, seed] for s in scenarios]), ref["by_seed"][seed])
        domains = []
        for name, size in summary["domains"].items():
            members = [by_scene[s] for s, info in scenarios.items() if info[0] == name]
            check(len(members) == size, name)
            domains.append(scores(members))
            compare(domains[-1], ref["by_domain"][name])
        compare(scores(domains), ref["domain_macro"])
        print(model, controller, "HD-Score", round(result["hdscore"] * 100, 4),
              "PDMS", round(result["pdms"] * 100, 4))
    print("Verified", len(groups) * len(expected), "episodes and", frames, "frames")


if __name__ == "__main__":
    main()
