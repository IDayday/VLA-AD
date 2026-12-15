"""Evaluate atomic NAVTEST prediction shards with two concurrent scorer pools."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from assets import BATCH4, EVAL_SEED, ROOT, SCORING, read, sha, write


def scorer_setup(version, cores):
    global SCORE_CASE, SETTINGS
    os.sched_setaffinity(0, cores)
    sys.path.insert(0, str(SCORING))
    from score import runtime, scoring, score_case
    runtime(version)
    os.environ["NAVSIM_EXP_ROOT"] = str(ROOT / "work/metric-runtime")
    SCORE_CASE, SETTINGS = score_case, scoring(version)


def score_shard(version, shard, groups, cases, dest):
    import pandas as pd

    with np.load(shard, allow_pickle=False) as data:
        if data["token"].tolist() != [case["token"] for case in cases]:
            raise ValueError(f"Scoring inputs changed for {shard}")
        for group in groups:
            path = dest / f"{group}-{shard.stem}.pkl"
            if path.exists():
                existing = pd.read_pickle(path)
                if existing.token.tolist() != data["token"].tolist():
                    raise ValueError(f"Cached scores do not match {shard}")
                continue
            rows = []
            for case, plan in zip(cases, data[group], strict=True):
                rows.extend(SCORE_CASE(version, case, dict(
                    token=case["token"], model=group, seeds=[EVAL_SEED], candidate_count=1, plans=[plan]), SETTINGS))
            tmp = path.with_suffix(".tmp")
            pd.DataFrame(rows).to_pickle(tmp)
            tmp.replace(path)


def finalize(version, cores, dest, shards, expected, identity):
    import pandas as pd

    if version == 2:
        scorer_setup(2, cores)
        from aggregate import official_v2
    summary = {}
    for group in identity["groups"]:
        rows = pd.concat([pd.read_pickle(dest / f"{group}-{shard.stem}.pkl")
                          for shard in sorted(shards)], ignore_index=True)
        if len(rows) != len(expected) or set(rows.token) != set(expected):
            raise ValueError(f"Incomplete scores for {group} v{version}")
        if version == 2:
            rows, _ = official_v2(rows)
        if not rows.score.between(0, 1).all():
            raise ValueError(f"Invalid scores for {group} v{version}")
        tmp = dest / f"{group}.tmp"
        rows.drop(columns=["ego_simulated_states"], errors="ignore").to_csv(tmp, index=False)
        tmp.replace(dest / f"{group}.csv")
        summary[group] = dict(coverage=len(rows), value=float(rows.score.mean() * 100))
    write(dest / "accepted.json", dict(status="PASS", version=version, groups=summary,
                                        prediction_identity=identity))


def validate_identity(identity, checkpoint, limit):
    accepted = read(checkpoint / "accepted.json")
    groups = ["g3", "g4"] if accepted["group"] == "g34" else [accepted["group"]]
    if (identity["state"], identity["seed"], identity["groups"], identity["total"]) != (
            accepted["state_sha256"], EVAL_SEED, groups, limit):
        raise ValueError("Prediction identity does not match the checkpoint, seed and evaluation manifest")


def launch_predictors(args, cores, devices, limit):
    count = len(devices) * args.workers_per_gpu
    accepted = read(args.checkpoint / "accepted.json")
    groups = ["g3", "g4"] if accepted["group"] == "g34" else [accepted["group"]]
    identity = dict(state=accepted["state_sha256"], seed=EVAL_SEED, groups=groups, total=limit, world=count)
    for rank in range(count):
        target = args.output / f"identity-{rank:02d}.json"
        if target.exists() and read(target) != identity:
            raise ValueError(f"Existing prediction path has a different identity: {target}")
        write(target, identity)
    for rank in range(count):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[rank % len(devices)])
        argv = ["taskset", "-c", str(cores[rank]), sys.executable, "-B", str(Path(__file__).with_name("predict.py")),
                str(args.checkpoint), str(args.output), str(rank), str(count), str(limit), str(args.shard_size)]
        with (args.output / f"predict-{rank:02d}.log").open("ab") as stream:
            yield subprocess.Popen(argv, env=env, stdout=stream, stderr=subprocess.STDOUT)


def check_legacy_task(args):
    if not args.source_task:
        return
    pool = Path(os.environ["COMPUTE_POOL_DIRECTORY"])
    result = pool / "results" / f"{args.source_task}.json"
    if result.exists() and read(result)["status"] != "COMPLETE":
        raise RuntimeError(f"Legacy prediction failed: {args.source_task}")


def check_sibling_tasks(args):
    if not args.sibling_tasks:
        return
    pool = Path(os.environ["COMPUTE_POOL_DIRECTORY"])
    for task in args.sibling_tasks:
        result = pool / "results" / f"{task}.json"
        if result.exists() and read(result)["status"] != "COMPLETE":
            raise RuntimeError(f"Legacy scorer failed: {task}")


def run(args):
    if not args.versions or len(set(args.versions)) != len(args.versions):
        raise ValueError("Select each scoring version at most once")
    args.output.mkdir(parents=True, exist_ok=True)
    full = read(BATCH4 / "selection/index/TEST.json")
    if args.limit is not None and not 1 <= args.limit <= len(full):
        raise ValueError("NAVTEST sample limit is out of range")
    if args.cpu_workers < len(args.versions) or args.cpu_workers % len(args.versions):
        raise ValueError("Split CPU workers evenly across the selected versions")
    if args.workers_per_gpu < 1 or args.shard_size < 1:
        raise ValueError("Positive inference concurrency and shard size required")
    expected = {i: row[0] for i, row in enumerate(full[:args.limit])}
    cases = {case["token"]: case for case in read(BATCH4 / "selection/index/TEST-scoring.json")}
    devices = [] if args.score_only else os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
    available = sorted(os.sched_getaffinity(0))
    count = args.workers_per_gpu * len(devices)
    if len(available) < count + args.cpu_workers + 1:
        raise ValueError("Insufficient assigned CPU cores for prediction and scoring")
    if not args.limit and not args.score_only and len(devices) != 16:
        raise ValueError("A full evaluation uses one 16-card node")
    score_cores = available[:args.cpu_workers]
    cpus_per_version = args.cpu_workers // len(args.versions)
    version_cores = {version: score_cores[i * cpus_per_version:(i + 1) * cpus_per_version]
                     for i, version in enumerate(args.versions)}
    started = time.monotonic()
    children = []
    pools = {}
    warmup = []
    try:
        for version, cores in version_cores.items():
            dest = args.output / f"navsim-v{version}"
            dest.mkdir(exist_ok=True)
            pools[version] = ProcessPoolExecutor(len(cores), mp_context=mp.get_context("spawn"),
                                                 initializer=scorer_setup, initargs=(version, cores))
            # Initializing NAVSIM workers while the VLM loads leaves the first shard ready to score.
            warmup.extend(pools[version].submit(time.monotonic) for _ in cores)
        children.extend(launch_predictors(args, available[args.cpu_workers:], devices, len(expected))
                        if devices else [])
        marker = args.output / "identity-00.json"
        while not marker.is_file():
            check_legacy_task(args)
            time.sleep(0.5)
        identity = read(marker)
        validate_identity(identity, args.checkpoint, len(expected))
        seen, consumed, pending = set(), set(), {}
        completed = {version: 0 for version in args.versions}
        overlap = {version: False for version in args.versions}
        first_score_dispatch = None
        predicted_at_first_dispatch = None
        first_score_complete = {}
        last_progress = None
        while True:
            check_legacy_task(args)
            for rank, child in enumerate(children):
                if child.poll() not in (0, None):
                    raise RuntimeError(f"Predictor {rank} exited {child.returncode}")
            for future, (version, _) in list(pending.items()):
                if future.done():
                    future.result()
                    completed[version] += 1
                    first_score_complete.setdefault(version, time.monotonic() - started)
                    overlap[version] |= len(consumed) < len(expected)
                    del pending[future]
            for shard in sorted(set(args.output.glob("pred-*.npz")) - seen):
                with np.load(shard, allow_pickle=False) as data:
                    indices, tokens = data["index"].tolist(), data["token"].tolist()
                    for index, token in zip(indices, tokens, strict=True):
                        if expected.get(index) != token or index in consumed:
                            raise ValueError(f"Duplicate or foreign scene in {shard}: {token}")
                        consumed.add(index)
                    for group in identity["groups"]:
                        if data[group].shape != (len(indices), 8, 3) or not np.isfinite(data[group]).all():
                            raise ValueError(f"Invalid trajectory shape or values in {shard}")
                for version, pool in pools.items():
                    if first_score_dispatch is None:
                        first_score_dispatch = time.monotonic() - started
                        predicted_at_first_dispatch = len(consumed)
                    pending[pool.submit(score_shard, version, shard, identity["groups"],
                                        [cases[token] for token in tokens], args.output / f"navsim-v{version}")] = (
                        version, shard)
                seen.add(shard)
            predicting = any(child.poll() is None for child in children)
            progress = dict(predicted=len(consumed), total=len(expected), scored_shards=completed.copy(),
                            prediction_workers=sum(child.poll() is None for child in children),
                            observed_overlap=overlap.copy())
            if last_progress != progress:
                write(args.output / "progress.json", progress)
                last_progress = progress
            if len(consumed) == len(expected) and not pending and not predicting:
                break
            if children and not predicting and len(consumed) != len(expected):
                raise RuntimeError("Predictors exited without full NAVTEST coverage")
            time.sleep(0.5)
        for future in warmup:
            future.result()
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        for pool in pools.values():
            pool.shutdown(cancel_futures=True)
    for rank in range(identity["world"]):
        if read(args.output / f"identity-{rank:02d}.json") != identity:
            raise ValueError("Inconsistent prediction shard identity")
    for version, cores in version_cores.items():
        finalize(version, cores, args.output / f"navsim-v{version}", seen, expected.values(), identity)
    outputs = {}
    for version in (1, 2):
        accepted_path = args.output / f"navsim-v{version}" / "accepted.json"
        while not accepted_path.exists():
            check_sibling_tasks(args)
            if version in args.versions:
                raise RuntimeError(f"Missing acceptance for v{version}")
            time.sleep(1)
        receipt = read(accepted_path)
        if receipt["status"] != "PASS" or receipt["prediction_identity"] != identity or any(
                row["coverage"] != len(expected) for row in receipt["groups"].values()):
            raise ValueError(f"Invalid v{version} acceptance receipt")
        outputs[version] = receipt["groups"]
    write(args.output / "accepted.json", dict(status="PASS", identity=identity,
          groups={group: dict(coverage=len(expected), pdms=outputs[1][group]["value"],
                              epdms=outputs[2][group]["value"]) for group in identity["groups"]},
          gpu_workers_per_card=args.workers_per_gpu if devices else None, cpu_score_workers=args.cpu_workers,
          observed_overlap=overlap, score_dispatch_seconds=first_score_dispatch,
          predicted_at_first_dispatch=predicted_at_first_dispatch,
          first_score_complete=first_score_complete, total_seconds=time.monotonic() - started,
          predictions_sha256={shard.name: sha(shard) for shard in sorted(seen)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers-per-gpu", type=int, default=4)
    parser.add_argument("--cpu-workers", type=int, default=32)
    parser.add_argument("--shard-size", type=int, default=32)
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--versions", type=int, choices=(1, 2), nargs="+", default=[1, 2])
    parser.add_argument("--source-task")
    parser.add_argument("--sibling-tasks", nargs="*")
    run(parser.parse_args())
