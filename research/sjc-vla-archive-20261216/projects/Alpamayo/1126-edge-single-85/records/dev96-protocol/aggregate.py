"""Validate the full NAVSIM cohort and aggregate with the frozen official scorers."""

import argparse
import hashlib
import pickle
import sys
from uuid import uuid4

import numpy as np
import pandas as pd

from contract import COUNTS, MODELS, NAVHARD, SEEDS, V2_RUN, WORK, navhard_population, population, read, retry, write
from score import runtime


V1_FIELDS = ("no_at_fault_collisions", "drivable_area_compliance", "ego_progress",
             "time_to_collision_within_bound", "comfort", "driving_direction_compliance")
V2_FIELDS = ("no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance",
             "traffic_light_compliance", "ego_progress", "time_to_collision_within_bound",
             "lane_keeping", "history_comfort", "two_frame_extended_comfort")


def read_shard(job, model, split, version):
    from pathlib import Path

    root, plan_path = Path(job["output"]), Path(job["plan"])
    plan = read(plan_path)
    receipt = read(root / "ACCEPTED.json")
    score = read(root / f"SCORED-v{version}.json")
    if (plan["model"], plan["split"], plan["seeds"]) != (model, split, list(SEEDS)):
        raise ValueError(f"Unexpected model, split or seed list: {plan_path}")
    if (receipt["status"], receipt["plan_sha256"], receipt["scenes"], score["scenes"],
            score["status"], score["model"], score["version"]) != (
            "accepted", hashlib.sha256(retry(plan_path.read_bytes)).hexdigest(), len(plan["cases"]),
            len(plan["cases"]), "scored", model, version):
        raise ValueError(f"Missing or inconsistent shard acceptance: {root}")
    for rank in range(plan["ranks"]):
        cases = plan["cases"][rank::plan["ranks"]]
        score_path = root / f"rank-{rank:02}" / f"score-v{version}"
        for offset in range(0, len(cases), 64):
            batch = retry(lambda: pickle.loads((score_path / f"{offset:06}.pkl").read_bytes()))
            expected = [(r["token"], seed, model) for r in cases[offset:offset + 64] for seed in SEEDS]
            if [(r["token"], r["seed"], r["model"]) for r in batch] != expected:
                raise ValueError(f"Score rows do not match plan at {score_path}, offset {offset}")
            yield from batch


def official_v2(raw, mapping=None):
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    if mapping is not None:
        from navsim.planning.script.run_pdm_score import (
            calculate_individual_mapping_scores, compute_final_scores, create_scene_aggregators,
        )

        final = compute_final_scores(create_scene_aggregators(mapping, raw, sampling))
        total, stage1, stage2 = calculate_individual_mapping_scores(final[["token", "weight", "score"]], mapping)
        values = [float(row["score"] * 100) for row in (total, stage1, stage2)]
        if not all(np.isfinite(values)):
            raise ValueError("NAVHARD aggregation produced nonfinite official measurements")
        return final, dict(zip(("value", "stage1", "stage2"), values, strict=True))

    from navsim.planning.script.run_pdm_score_one_stage import compute_final_scores, infer_start_adjacent_mapping

    sys.path.insert(0, str(V2_RUN / "frozen_code/r035"))
    from nv2_fast_ec import aggregate

    adjacent = infer_start_adjacent_mapping(raw)
    final = compute_final_scores(aggregate(adjacent, raw, sampling))
    return final, {"value": float(final["score"].mean() * 100)}


def reduce_seed(raw, version, mapping):
    if version == 1:
        final, main = raw, {"value": float(raw["score"].mean() * 100)}
        fields = V1_FIELDS
    else:
        final, main = official_v2(raw, mapping)
        fields = V2_FIELDS
    if not np.isfinite(final["score"]).all() or not final["score"].between(0, 1).all():
        raise ValueError("Final scores contain an invalid scene")
    if mapping is not None:
        if final["weight"].isna().any() or (final["weight"] < 0).any():
            raise ValueError("NAVHARD weights are incomplete")
        from navsim.planning.script.run_pdm_score import calculate_individual_mapping_scores

        total, _, _ = calculate_individual_mapping_scores(final[["token", "weight", *fields]], mapping)
        means = total
    else:
        means = final[list(fields)].mean()
    values = {key: float(means[key] * 100) if pd.notna(means[key]) else None for key in fields}
    counts = {key: int(final[key].notna().sum()) for key in fields}
    return final, {**main, "metric_values": values, "metric_counts": counts}


def navtrain(summaries):
    train, tune = (summaries[split] for split in ("TRAIN", "TUNE"))
    count = train["scenes"] + tune["scenes"]
    rows = []
    for a, b in zip(train["seed_rows"], tune["seed_rows"], strict=True):
        if a["seed"] != b["seed"]:
            raise ValueError("Training partitions have different seeds")
        field_counts = {field: a["metric_counts"][field] + b["metric_counts"][field] for field in a["metric_counts"]}
        values = {}
        for field, n in field_counts.items():
            contributions = [row["metric_values"][field] * row["metric_counts"][field] for row in (a, b)
                             if row["metric_counts"][field]]
            values[field] = sum(contributions) / n if n else None
        rows.append({"seed": a["seed"], "value": (a["value"] * train["scenes"] + b["value"] * tune["scenes"]) / count,
                     "metric_values": values, "metric_counts": field_counts})
    return summarize("NAVTRAIN", count, rows)


def summarize(split, count, rows):
    values = [row["value"] for row in rows]
    return {"split": split, "scenes": count, "mean": float(np.mean(values)), "seed_std": float(np.std(values)),
            "seed_rows": rows}


def run(version, model):
    submission = read(WORK / "submission-r2.json")
    if submission["status"] != "submitted":
        raise ValueError("Formal queue submission has no receipt")
    runtime(version)
    data = dict(population())
    if {x["log_name"] for x in data["TRAIN"]} & {x["log_name"] for x in data["TUNE"]}:
        raise ValueError("NAVTRAIN aggregation requires log-disjoint TRAIN and TUNE")
    if version == 2:
        data["NAVHARD"] = navhard_population()
    root = WORK / "summary" / f"v{version}" / model
    root.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for split, cases in data.items():
        tokens = {row["token"] for row in cases}
        matching = [item for item in submission["jobs"] if item["mode"] == "score"
                    and f"-{model}-{split.lower()}-" in item["id"]]
        raw = pd.DataFrame([row for job in matching for row in read_shard(job, model, split, version)])
        if (len(raw) != len(tokens) * len(SEEDS) or set(raw["token"]) != tokens
                or set(raw["seed"]) != set(SEEDS) or raw.duplicated(["token", "seed"]).any()):
            raise ValueError(f"Formal coverage mismatch: v{version} {model} {split}")
        mapping = ({(a, b): [tuple(pair) for pair in pairs] for a, b, pairs in read(NAVHARD)["mapping"]}
                   if split == "NAVHARD" else None)
        rows = []
        for seed in SEEDS:
            final, values = reduce_seed(raw.loc[raw["seed"] == seed].copy(), version, mapping)
            target = root / f"{split}-{seed}.csv"
            temp = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
            try:
                final.sort_values("token").drop(columns=["frame_type"], errors="ignore").to_csv(temp, index=False)
                temp.replace(target)
            finally:
                temp.unlink(missing_ok=True)
            rows.append({"seed": seed, "csv": str(target), **values})
        summaries[split] = summarize(split, len(tokens), rows)
    summaries["NAVTRAIN"] = navtrain(summaries)
    if sum(summaries[split]["scenes"] for split in COUNTS) != sum(COUNTS.values()):
        raise ValueError("Unexpected summary count")
    write(root / "summary.json", {"status": "accepted", "version": version, "model": model,
                                  "seeds": SEEDS, "populations": summaries})


def combine():
    rows = [read(WORK / "summary" / f"v{version}" / model / "summary.json")
            for version in (1, 2) for model in MODELS]
    if any(row["status"] != "accepted" or row["seeds"] != list(SEEDS) for row in rows):
        raise ValueError("Missing or inconsistent coverage acceptance")
    write(WORK / "summary" / "summary.json", {"status": "accepted", "seeds": SEEDS, "models": rows,
                                             "submission": str(WORK / "submission-r2.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, choices=(1, 2))
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    if (args.version is None) != (args.model is None):
        parser.error("Specify both version and model for an individual summary")
    run(args.version, args.model) if args.version else combine()
