"""Aggregate only tracked AlpaSim Evaluator output for complete seed panels."""

import argparse
import asyncio
from contextlib import aclosing
import json
import subprocess
import sys
from pathlib import Path

import polars as pl

from campaign import MODELS, PROJECT, SEEDS, TASK, digest, inventories, use_common_torch, write_json


def read_receipts(batch_paths):
    results = {}
    for batch in batch_paths:
        for path in sorted(batch.glob("rank-*/receipts/*.json")):
            row = json.loads(path.read_text())
            if not row["success"]:
                continue
            key = row["model"], row["seed"], row["clip_id"]
            if key in results:
                raise ValueError(f"Duplicate successful rollout {key}: {path}")
            rollout = Path(row["rollout_directory"]).resolve(strict=True)
            if not rollout.is_relative_to(batch.resolve(strict=True)) or rollout.name != row["rollout_uuid"]:
                raise ValueError(f"Rollout receipt does not match the artifact path: {path}")
            results[key] = row
    return results


async def audit_panel(batch_paths, results):
    from alpasim_utils.logs import async_read_pb_log

    batches = {}
    for batch in batch_paths:
        task_id = batch.parent.name
        plan = batch.parent / "plan.json"
        execution = json.loads((batch / "execution.json").read_text())
        if (execution["pool_task"] != task_id or execution["hostname"] != execution["pool_node"]
                or len({digest(plan), digest(batch / "batch.json"), execution["plan_sha256"]}) != 1):
            raise ValueError(f"Formal batch does not match its staged pool plan: {task_id}")
        staged = json.loads(plan.read_text())
        keys = {(staged["model"], case["seed"], case["clip_id"]) for case in staged["cases"]}
        batches[batch.resolve()] = (keys, staged["navigation"])

    models = {model: set() for model in MODELS}
    for key, row in results.items():
        rollout = Path(row["rollout_directory"]).resolve()
        expected, navigation = batches[rollout.parents[3]]
        if key not in expected or row["navigation"] != navigation:
            raise ValueError(f"Receipt does not match its staged case: {key}")
        models[key[0]].add(tuple(row[part] for part in ("runtime", "renderer", "physics", "driver")))
        async with aclosing(async_read_pb_log(str(rollout / "rollout.asl"), raise_on_malformed=True)) as entries:
            async for entry in entries:
                if entry.WhichOneof("log_entry") == "driver_session_request":
                    if entry.driver_session_request.random_seed != key[1]:
                        raise ValueError(f"Driver session seed differs from its staged seed: {key}")
                    break
            else:
                raise ValueError(f"Missing driver session request in ASL: {key}")

    common = {versions[:3] for values in models.values() for versions in values}
    if len(common) != 1 or any(len(versions) != 1 for versions in models.values()):
        raise ValueError(f"Inconsistent versions in formal driver and simulator receipts: {models}")
    return {model: dict(zip(("runtime", "renderer", "physics", "driver"), next(iter(versions))))
            for model, versions in models.items()}


def aggregate(rows, output, evaluator_config):
    from alpasim_utils.yaml_utils import typed_parse_config
    from eval.aggregation.modifiers import RemoveTimestepsAfterEvent
    from eval.aggregation.processing import aggregate_and_write_metrics_results_txt
    from eval.schema import EvalConfig

    cfg = typed_parse_config(str(evaluator_config), EvalConfig)
    data = []
    for row in rows:
        file = Path(row["rollout_directory"]) / "metrics.parquet"
        df = pl.read_parquet(file)
        ids = df.select("rollout_id", "scene_key").unique().rows()
        if len(ids) != 1 or ids[0][0] != row["rollout_uuid"] or ids[0][1].split("@t0=")[0] != row["clip_id"]:
            raise ValueError(f"Unexpected Evaluator identifiers in {file}: {ids}")
        # Evaluator ranks rollout IDs within each scene to form repeated suites.
        # Prefixing with the recorded seed aligns the repetitions across scenes.
        data.append(df.with_columns(
            pl.lit(row["model"]).alias("run_name"),
            pl.lit(f"{row['seed']}__{row['rollout_uuid']}").alias("rollout_id"),
        ))
    output.mkdir(parents=True)
    result = aggregate_and_write_metrics_results_txt(
        pl.concat(data), force_same_run=True, output_path=str(output),
        additional_modifiers=[RemoveTimestepsAfterEvent(
            pl.col("dist_to_gt_trajectory") >= cfg.aggregation_modifiers.max_dist_to_gt_trajectory)],
        scene_score_config=cfg.scene_score,
    )
    result.save_to(output)
    summary = subprocess.check_output([sys.executable, PROJECT / "bin/report-metrics", output / "results-summary.json"], text=True)
    metrics = json.loads(summary)
    if metrics["rollouts"] != len(rows) or metrics["rollouts_without_distance_metrics"]:
        raise RuntimeError(f"Official summary is missing rollout scores or distances in {output}")
    write_json(output / "dual-metrics.json", metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("batches", type=Path, nargs="+")
    parser.add_argument("--provisional", action="store_true", help="Use the complete paired intersection across all models and seeds")
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(TASK / "work") or args.output.exists():
        parser.error("Use a new output directory under the task work directory")
    use_common_torch()
    full, filtered = inventories()
    results = read_receipts(args.batches)
    expected = {(model, seed, clip) for model in MODELS for seed in SEEDS for clip in full}
    extra = set(results) - expected
    if extra:
        raise ValueError(f"Unexpected evaluation keys: {sorted(extra)[:5]}")
    for (_, _, clip), row in results.items():
        expected_navigation = "recorded" if clip in filtered else "geometry"
        if row["navigation"] != expected_navigation:
            raise ValueError(f"Unexpected navigation for {clip}: {row['navigation']}")
    if len(results) != len(expected) and not args.provisional:
        raise ValueError(f"Formal panel requires {len(expected)} scored rollouts, found {len(results)}")
    paired = {clip for clip in full if all((model, seed, clip) in results for model in MODELS for seed in SEEDS)}
    if not paired:
        raise ValueError("No scenes have complete results for the four models and three seeds")
    versions = asyncio.run(audit_panel(args.batches, results))
    cohorts = {"public913": paired, "eval875": paired & filtered.keys(), "excluded38": paired - filtered.keys()}
    report = {"provisional": args.provisional, "complete_rollouts": len(results), "expected_rollouts": len(expected),
              "confirmed_driver_session_seeds": len(results), "rpc_version_tags": versions,
              "paired_clips": {name: sorted(ids) for name, ids in cohorts.items()}, "results": {}}
    for name, clip_ids in cohorts.items():
        if not clip_ids:
            continue
        if name == "eval875" and clip_ids == cohorts["public913"]:
            report["results"][name] = report["results"]["public913"]
            continue
        report["results"][name] = {}
        for model in MODELS:
            cfg_dir = "edge" if model == "edge" else "1.5"
            cfg = TASK / "config" / cfg_dir / "eval-config.yaml"
            summaries = {}
            for label, seeds in [("all-seeds", SEEDS), *((str(seed), (seed,)) for seed in SEEDS)]:
                rows = [results[model, seed, clip] for seed in seeds for clip in sorted(clip_ids)]
                summaries[label] = aggregate(rows, args.output / name / model / label, cfg)
            report["results"][name][model] = summaries
    write_json(args.output / "campaign-metrics.json", report)


if __name__ == "__main__":
    main()
