"""Seal and score multiple policies with one decoded metric cache per scene."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
import fcntl
import gzip
from itertools import islice
import multiprocessing
from pathlib import Path
import pickle
import re
from time import monotonic, sleep

import score
import numpy as np


VERSION_FILES = (
    "evaluate/pdm_score.py", "planning/simulation/planner/pdm_planner/scoring/pdm_scorer.py",
    "planning/simulation/planner/pdm_planner/simulation/pdm_simulator.py",
    "planning/simulation/planner/pdm_planner/scoring/scene_aggregator.py",
    "planning/script/run_pdm_score_one_stage.py", "planning/script/run_pdm_score.py",
    "planning/script/config/pdm_scoring/scorer/pdm_scorer.yaml",
    "planning/script/config/common/traffic_agents_policy/navsim_IDM_traffic_agents.yaml",
)


def initialize(version, split, runtime):
    global grids
    score.initialize(version, split, 0.1, runtime)
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    grids = {step: TrajectorySampling(num_poses=round(4 / step), interval_length=step) for step in (0.1, 0.5)}


def evaluate_block(jobs, version, split):
    elapsed = monotonic()
    stats = {name: 0 for name in ("cache_loads", "native_calls", "policy_rows")}
    records = []
    for token, (log, path), plans in jobs:
        cache = score.load_cache(path)
        score.verify_cache_identity(cache, version, log, token)
        stats["cache_loads"] += 1
        unique = {}
        rows = []
        bijection = []
        for interval, poses, action_id in plans:
            plan = np.ascontiguousarray(poses, dtype=np.float64)
            # Index namespaces may differ across models. Byte equality on the same clock is definitive.
            key = (interval, plan.tobytes())
            if key not in unique:
                unique[key] = len(rows)
                rows.append(score.score_plan(cache, plan, version, split, log, token, grids[interval]))
            bijection.append((unique[key], action_id))
        records.append((token, rows, bijection))
        stats["native_calls"] += len(rows)
        stats["policy_rows"] += len(plans)
    return records, dict(stats, worker_seconds=monotonic() - elapsed)


def select(args):
    cases, mapping, source = score.population(args.split, args.version, args.cache_root)
    source_sha = score.digest(source)
    tokens = list(cases)
    if args.panel:
        if args.split not in ("TRAIN", "TUNE"):
            raise ValueError("Formal test and NAVHARD require complete official coverage")
        panel = score.read(args.panel)
        if panel["source_sha256"] != source_sha or panel["split"] != args.split:
            raise ValueError("Panel is not bound to the requested population manifest")
        tokens = panel["tokens"]
        if not tokens or len(tokens) != len(set(tokens)) or set(tokens) - cases.keys():
            raise ValueError("Unknown or duplicated tokens in the panel")
    return cases, tokens, mapping, source_sha


def predictions(spec_file, cases, tokens):
    spec = score.read(spec_file)
    policies = spec["policies"]
    if not policies:
        raise ValueError("Declare at least one policy")
    names = set()
    unique_sources = {}
    identities, arrays = [], []
    for entry in policies:
        name = entry["name"]
        path = Path(entry["path"])
        path = path.resolve() if path.is_absolute() else (spec_file.parent / path).resolve()
        interval = float(entry.get("interval", 0.1))
        if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", name) or name in names or
                interval not in (0.1, 0.5)):
            raise ValueError(f"Invalid, duplicate policy or sampling: {name}")
        names.add(name)
        key = (path, interval)
        if key not in unique_sources:
            digest = score.digest(path)
            token, poses = score.load_predictions(path, interval, False)
            with np.load(path, allow_pickle=False) as file:
                action_ids = file["action_id"] if "action_id" in file else None
            if action_ids is not None and (action_ids.shape != (len(token),) or action_ids.dtype.kind not in "iu"):
                raise ValueError(f"action_id must be a 1D integer array at {path}")
            lookup = {t: i for i, t in enumerate(token)}
            if set(tokens) - lookup.keys() or lookup.keys() - cases.keys():
                raise ValueError(f"Missing required or outside-split predictions for {name}")
            order = [lookup[t] for t in tokens]
            unique_sources[key] = (digest, poses[order, 0], action_ids[order] if action_ids is not None else None)
        digest, poses, action_ids = unique_sources[key]
        identities.append({"name": name, "path": str(path), "interval": interval, "predictions_sha256": digest})
        arrays.append((interval, poses, action_ids))
    return identities, arrays


def identity(args, source_sha, tokens, inputs):
    native = score.NAVSIM_V2 if args.version == "v2.2" else score.V1 / "runtime"
    support = {name: score.digest(native / "navsim" / name) for name in VERSION_FILES
               if (native / "navsim" / name).is_file()}
    if args.version == "v1.1":
        support["metric_binding"] = score.digest(score.V1 / "inputs/binding.json")
    elif args.split != "NAVHARD":
        for name in ("nv2_fast_ec.py", "nv2_common.py"):
            support[name] = score.digest(score.FAST_EC / name)
    return {"version": args.version, "split": args.split, "source_manifest_sha256": source_sha, "tokens": tokens,
            "policies": inputs, "native_files": support, "entry_sha256": score.digest(Path(__file__)),
            "score_source_sha256": score.digest(Path(score.__file__)), "shards": args.shards, "block": args.block,
            "policy_manifest_sha256": score.digest(args.predictions),
            "panel_sha256": score.digest(args.panel) if args.panel else None,
            "cache_root": str(args.cache_root.resolve()) if args.cache_root else None}


def block_paths(root, shard, number):
    folder = root / f"shard-{shard:04d}"
    return folder / f"{number:05d}.pkl.gz", folder / f"{number:05d}.json"


def blocks(tokens, nshards, shard, block):
    indices = range(shard, len(tokens), nshards)
    for offset in range(0, len(indices), block):
        yield offset // block, indices[offset:offset + block]


def accepted(root, shard, number, seal_sha, membership, raw=False):
    path, receipt = block_paths(root, shard, number)
    if not receipt.is_file():
        return None
    meta = score.read(receipt)
    if meta["seal_sha256"] != seal_sha or meta["tokens"] != membership:
        raise ValueError(f"Block belongs to another run at {receipt}")
    data = score.retry(path.read_bytes)
    if score.sha256(data).hexdigest() != meta["payload_sha256"]:
        raise ValueError(f"Block digest mismatch at {path}")
    if not raw:
        return meta
    records = pickle.loads(gzip.decompress(data))
    if [r[0] for r in records] != membership:
        raise ValueError(f"Decoded observation records disagree with {receipt}")
    return records, meta


def publish(root, shard, number, seal_sha, membership, result):
    observed, stats = result
    if [row[0] for row in observed] != membership or stats["cache_loads"] != len(membership):
        raise ValueError("Incomplete block result")
    path, receipt = block_paths(root, shard, number)
    data = gzip.compress(pickle.dumps(observed, protocol=5), compresslevel=1, mtime=0)
    score.atomic(path, data)
    score.dump(receipt, {"tokens": membership, "seal_sha256": seal_sha, "payload_sha256": score.sha256(data).hexdigest(), **stats})


def score_shard(args, cases, tokens, arrays, seal_sha, runtime):
    directory = args.output / f"shard-{args.shard:04d}"
    directory.mkdir(exist_ok=True)
    with (directory / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        params = (args.version, args.split, runtime)
        initialize(*params)  # The parent also deserializes the official frame-type enum.
        queue = []
        counts = {"cache_loads": 0, "native_calls": 0, "policy_rows": 0, "worker_seconds": 0.0}
        started = monotonic()
        for number, idx in blocks(tokens, args.shards, args.shard, args.block):
            membership = [tokens[i] for i in idx]
            receipt = accepted(args.output, args.shard, number, seal_sha, membership)
            if receipt is None:
                queue.append((number, idx, membership))
            else:
                for key in counts:
                    counts[key] += receipt[key]

        def jobs(indices):
            return [(tokens[i], cases[tokens[i]], [(step, plans[i], int(ids[i]) if ids is not None else None)
                                                   for step, plans, ids in arrays]) for i in indices]

        def save(work, result):
            number, _, membership = work
            publish(args.output, args.shard, number, seal_sha, membership, result)
            for key in counts:
                counts[key] += result[1][key]
            score.dump(directory / "progress.json", dict(counts, elapsed_seconds=monotonic() - started))

        if args.workers == 1:
            for work in queue:
                save(work, evaluate_block(jobs(work[1]), args.version, args.split))
        else:
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                                     initializer=initialize, initargs=params) as pool:
                remaining = iter(queue)
                pending = {pool.submit(evaluate_block, jobs(w[1]), args.version, args.split): w
                           for w in islice(remaining, 2 * args.workers)}
                while pending:
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        save(pending.pop(future), future.result())
                        work = next(remaining, None)
                        if work is not None:
                            pending[pool.submit(evaluate_block, jobs(work[1]), args.version, args.split)] = work
        if counts["cache_loads"] != len(tokens[args.shard::args.shards]) or counts["policy_rows"] != counts["cache_loads"] * len(arrays):
            raise ValueError("Shard missing policy or scene coverage")
        score.dump(directory / "complete.json", dict(counts, seal_sha256=seal_sha, elapsed_seconds=monotonic() - started))
        print(f"Shard {args.shard}: {counts['cache_loads']} cache reads, {counts['native_calls']} native evaluations, {counts['policy_rows']} policy rows", flush=True)


def merge(args, tokens, mapping, seal, seal_sha, runtime):
    initialize(args.version, args.split, runtime)
    all_blocks = [(shard, number, [tokens[i] for i in indices]) for shard in range(args.shards)
                  for number, indices in blocks(tokens, args.shards, shard, args.block)]
    for shard in range(args.shards):
        complete = score.read(args.output / f"shard-{shard:04d}" / "complete.json")
        if complete["seal_sha256"] != seal_sha:
            raise ValueError(f"Invalid completion receipt for shard {shard}")
    summary = {}
    for i, entry in enumerate(seal["policies"]):
        name = entry["name"]
        raw = []
        actions = {}
        for shard, number, membership in all_blocks:
            decoded, _ = accepted(args.output, shard, number, seal_sha, membership, raw=True)
            for token, scores, assignments in decoded:
                if len(assignments) != len(seal["policies"]) or token in actions:
                    raise ValueError(f"Invalid policy assignments at {token}")
                index, action_id = assignments[i]
                actions[token] = action_id
                raw.append(dict(scores[index], candidate_id=0))
        if actions.keys() != set(tokens):
            raise ValueError(f"Incomplete {name} coverage")
        frame, metrics = score.summary_frame(raw, args.version, args.split, mapping, False, False, fast_ec=True)
        frame = frame.sort_values("token")
        frame["action_id"] = frame["token"].map(actions)
        csv = args.output / f"{name}.csv"
        score.atomic(csv, frame.to_csv(index=False).encode())
        summary[name] = dict(metrics, csv_sha256=score.digest(csv), observation_count=len(frame))
        del raw
    score.dump(args.output / "summary.json", {"tokens": len(tokens), "split": args.split, "version": args.version,
                                               "seal_sha256": seal_sha, "units": "fraction", "policies": summary})


def main(args):
    if (not 1 <= args.shards <= 512 or not 0 <= args.shard < args.shards or args.block < 1 or args.workers < 1 or
            (args.split == "NAVHARD" and args.version != "v2.2")):
        raise ValueError("Invalid scoring configuration")
    if not args.output.resolve().is_relative_to(score.TASK / "evidence/native"):
        raise ValueError("Write scoring outputs under task-local evidence/native")
    cases, tokens, mapping, source_sha = select(args)
    if args.shards > len(tokens):
        raise ValueError("Every shard needs at least one token")
    args.output.mkdir(parents=True, exist_ok=True)
    seal_path = args.output / "seal.json"
    runtime = score.TASK / "cache/native/runtime"
    if args.phase == "seal":
        inputs, _ = predictions(args.predictions, cases, tokens)
        path = args.output / "seal.lock"
        with path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            current = identity(args, source_sha, tokens, inputs)
            if seal_path.is_file() and score.read(seal_path) != current:
                raise ValueError("Run already has a different sealed input")
            score.dump(seal_path, current)
        return
    expected = score.read(seal_path)
    seal_sha = score.digest(seal_path)
    inputs, arrays = (predictions(args.predictions, cases, tokens) if args.phase == "score"
                      else (expected["policies"], None))
    if identity(args, source_sha, tokens, inputs) != expected:
        raise ValueError("Run configuration, native code or prediction input differs from seal")
    if args.phase == "score":
        for attempt in range(3):
            try:
                score_shard(args, cases, tokens, arrays, seal_sha, runtime)
                break
            except Exception as error:
                transient = isinstance(error, BrokenProcessPool) or (isinstance(error, OSError) and error.errno in score.IO_ERRORS)
                transient |= any(term in str(error).lower() for term in ("stale file handle", "input/output error", "disk i/o error"))
                if not transient or attempt == 2:
                    raise
                print(f"Retrying shard {args.shard} from accepted blocks after {type(error).__name__}", flush=True)
                sleep(1 + attempt)
    else:
        with (args.output / "merge.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            merge(args, tokens, mapping, expected, seal_sha, runtime)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("seal", "score", "merge"))
    parser.add_argument("--version", choices=("v1.1", "v2.2"), required=True)
    parser.add_argument("--split", choices=tuple(score.COUNTS), required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--block", type=int, default=32)
    parser.add_argument("--workers", type=int, default=1)
    main(parser.parse_args())
