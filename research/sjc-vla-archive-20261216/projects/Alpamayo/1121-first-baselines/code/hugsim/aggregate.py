"""Validate the official HUGSIM episode matrix and summarize paired results."""

from collections import Counter, defaultdict
import sys

import numpy as np

from batch import check_case
from common import CONTROLLERS, MODELS, PROJECT, SEEDS, WORK, digest, read, write
from plans import key, matrix, population


METRICS = ("hdscore", "nc", "dac", "ttc", "c", "rc", "pdms")


def mean(rows):
    return {name: float(np.mean([row[name] for row in rows])) for name in METRICS}


def bootstrap(deltas, scenarios):
    per_cluster = defaultdict(list)
    for row in scenarios:
        per_cluster[row["reconstruction"]].append(deltas[row["scenario_id"]])
    groups = sorted(per_cluster)
    sums = np.array([sum(per_cluster[g]) for g in groups])
    sizes = np.array([len(per_cluster[g]) for g in groups])
    bootstrap_idx = np.random.default_rng(20261123).integers(len(groups), size=(10_000, len(groups)))
    bootstrap_means = sums[bootstrap_idx].sum(axis=1) / sizes[bootstrap_idx].sum(axis=1)
    return {"mean_delta": float(sums.sum() / sizes.sum()), "ci95": np.quantile(bootstrap_means, [0.025, 0.975]).tolist(),
            "reconstructions": len(groups), "replicates": 10_000, "seed": 20261123}


def main():
    scenarios = population()
    expected = {key(row): row for row in matrix(scenarios)}
    pool = PROJECT.parent / "compute-pool"
    sys.path.insert(0, str(pool))
    from poollib.common import read as read_pool

    queue = pool / "pools/main"
    index = {}
    jobs = []
    for folder in sorted((WORK / "batches").glob("alpa1121-hugsim-*")):
        plan_path = WORK / "plans" / (folder.name + ".json")
        plan = read(plan_path)
        result = queue / "results" / plan_path.name
        if not result.is_file():
            continue
        terminal = read_pool(result)
        if terminal["status"] not in {"COMPLETE", "FAILED"}:
            continue
        if plan["phase"] == "gate" and terminal["status"] != "COMPLETE":
            continue
        execution = read(folder / "execution.json")
        if (execution["task"] != folder.name or terminal["node"] != execution["node"]
                or execution["plan_sha256"] != digest(plan_path) or len(set(execution["devices"])) != 16):
            raise ValueError(f"Invalid DLC source for {folder}")
        if terminal["status"] == "COMPLETE":
            accepted = read(folder / "acceptance.json")
            if accepted["status"] != "accepted" or accepted["rollouts"] != len(plan["cases"]):
                raise ValueError(f"Missing accepted shard output: {folder}")
        count = 0
        for row in plan["cases"]:
            identity = key(row)
            if expected.get(identity) != row:
                raise ValueError(f"Noncanonical HUGSIM case {identity}")
            path = folder / "episodes" / row["controller"] / row["scenario_id"] / f"seed-{row['seed']}" / "COMPLETE.json"
            if not path.is_file():
                continue
            if identity in index:
                raise ValueError(f"Duplicate completed episode {identity}")
            record = check_case(row, path)
            forced = [step for step in record["decisions"] if step["forced_candidates"]]
            index[identity] = {**row, "receipt": str(path.relative_to(WORK)), "frames": record["frames"],
                               "seed": record["session_seed"], "simulator_seed": record["simulator_seed"],
                               "scores": record["raw_official_scores"], "episode_seconds": record["episode_seconds"],
                               "forced_steps": len(forced), "forced_candidates": sum(len(s["forced_candidates"]) for s in forced),
                               "selected_forced_steps": sum(s["choice"] in s["forced_candidates"] for s in forced),
                               "task": folder.name, "endpoint_command_restored": plan["phase"] == "repair" or row["model"] == "edge-single"}
            count += 1
        jobs.append({"task": folder.name, "node": terminal["node"], "status": terminal["status"],
                     "phase": plan["phase"], "episodes": count})
    if index.keys() != expected.keys():
        missing = expected.keys() - index.keys()
        raise ValueError(f"HUGSIM coverage {len(index)}/{len(expected)}; example missing {sorted(missing)[:5]}")

    domains = sorted({row["dataset"] for row in scenarios})
    cells, results = {}, {}
    for model in MODELS:
        results[model] = {}
        for controller in CONTROLLERS:
            grouped = {}
            for row in scenarios:
                name = row["scenario_id"]
                scores = [index[(model, controller, name, repetition)]["scores"] for repetition in SEEDS]
                grouped[name] = mean(scores)
            cells[model, controller] = grouped
            by_domain = {domain: mean([grouped[row["scenario_id"]] for row in scenarios if row["dataset"] == domain])
                         for domain in domains}
            by_seed = {str(repetition): mean([index[(model, controller, row["scenario_id"], repetition)]["scores"]
                                              for row in scenarios]) for repetition in SEEDS}
            episodes = [r for r in index.values() if r["model"] == model and r["controller"] == controller]
            reasoning = {name: sum(r[name] for r in episodes)
                         for name in ("frames", "forced_steps", "forced_candidates", "selected_forced_steps")}
            reasoning["forced_episodes"] = sum(r["forced_steps"] > 0 for r in episodes)
            results[model][controller] = {"scenario_mean": mean(list(grouped.values())), "domain_macro": mean(list(by_domain.values())),
                                          "by_domain": by_domain, "by_seed": by_seed, "reasoning": reasoning}
    comparisons = {}
    for model in MODELS:
        strict, corrected = (cells[model, protocol] for protocol in CONTROLLERS)
        differences = {name: corrected[name]["hdscore"] - strict[name]["hdscore"] for name in strict}
        comparisons[f"corrected_minus_strict/{model}"] = bootstrap(differences, scenarios)
    for controller in CONTROLLERS:
        for label, first, second in (("edge_single_minus_1.5", "edge-single", "1.5"),
                                     ("edge_six_minus_single", "edge", "edge-single")):
            left, right = cells[first, controller], cells[second, controller]
            differences = {name: left[name]["hdscore"] - right[name]["hdscore"] for name in left}
            comparisons[f"{label}/{controller}"] = bootstrap(differences, scenarios)
    summary = {"status": "accepted", "cases": len(index), "scenario_count": len(scenarios), "reconstruction_count": 81,
               "domains": dict(Counter(row["dataset"] for row in scenarios)), "results": results,
               "paired_hdscore_deltas": comparisons, "jobs": jobs}
    write(WORK / "episode-index.json", [index[row] for row in sorted(index)])
    write(WORK / "summary.json", summary)
    print(WORK / "summary.json", flush=True)


if __name__ == "__main__":
    main()
