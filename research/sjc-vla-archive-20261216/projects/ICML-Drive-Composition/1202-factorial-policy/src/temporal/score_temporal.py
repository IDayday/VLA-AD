"""Score causal Qwen RL temporal ensembling inspired by Zhao et al. (2023), arXiv:2304.13705."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import fcntl
import gzip
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import sys
from time import monotonic

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/projection")]
import score_main as projection
from inputs_v1 import BINDING, SEEDS, digest, file_bytes, finite_plan, read_json, retry
from operators import compose

ARMS = ("bb", "temporal", "temporal_clock")
SOURCE_TIMES_US = np.arange(51) * 100000
TARGET_TIMES_US = np.arange(9) * 500000
MAX_GAP_US = 550000
MAX_PRIORS = 2


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def rotation(heading):
    cosine, sine = np.cos(heading), np.sin(heading)
    return np.array([[cosine, -sine], [sine, cosine]])


def observation(query):
    q = query_rows[query]
    frame = projection.log_frames(q["raw_path"])[q["frame_index"]]
    if frame["token"] != q["token"]:
        raise ValueError(f"Unexpected observed frame at {q['token']}")
    return (int(frame["timestamp"]), np.asarray(frame["ego2global_translation"][:2], dtype=float),
            projection.yaw(frame["ego2global_rotation"]))


def align(native, previous, current):
    """Evaluate a prior ego-relative plan at the requested absolute times in the current ego frame."""
    previous_time, previous_xy, previous_yaw = previous
    time, xy, yaw = current
    elapsed = time - previous_time
    if not 0 <= elapsed <= SOURCE_TIMES_US[-1] - TARGET_TIMES_US[-1]:
        raise ValueError("Prior plan does not cover the entire requested 4 seconds")
    path = np.vstack((np.zeros((1, 3)), native))
    path[:, 2] = np.unwrap(path[:, 2])
    sampled = np.column_stack([np.interp(TARGET_TIMES_US + elapsed, SOURCE_TIMES_US, col) for col in path.T])
    world_xy = sampled[:, :2] @ rotation(previous_yaw).T + previous_xy
    return np.column_stack(((world_xy - xy) @ rotation(yaw), wrap(sampled[:, 2] + previous_yaw - yaw)))


def temporal_arms(current_plan, priors):
    if not priors:
        return {arm: current_plan for arm in ARMS}, [1.0], [1.0]
    current = np.vstack((np.zeros((1, 3)), current_plan))
    grid = np.stack([current, *priors])
    weights = [1.0 / len(grid)] * len(grid)
    pose = grid[:, 1:, :].mean(axis=0)
    pose[:, 2] = wrap(current_plan[:, 2] + wrap(grid[:, 1:, 2] - current_plan[:, 2]).mean(axis=0))
    ds = np.linalg.norm(np.diff(grid[:, :, :2], axis=1), axis=2)
    length = ds.sum(axis=1)
    active = (length > 1e-10) & (length[0] > 1e-10)
    clock_weights = np.zeros(len(grid), dtype=float)
    if active.sum() <= 1:
        clock_weights[0] = 1.0
        clock_plan = current_plan
    else:
        clock_weights[active] = 1.0 / active.sum()
        normalized_segments = ds[active] / length[active, None]
        clock = np.zeros_like(current_plan)
        clock[:, 0] = np.cumsum(normalized_segments.mean(axis=0) * length[0])
        clock_plan = compose(current_plan, clock)
    return {"bb": current_plan, "temporal": pose, "temporal_clock": clock_plan}, weights, clock_weights.tolist()


@lru_cache(maxsize=4)
def predictions(group_id, seed):
    item = archive_groups[group_id]
    path = item["qwen_path"]
    raw = file_bytes(path)
    if digest(raw) != item["qwen_sha256"]:
        raise ValueError(f"Qwen prediction shard changed at {path}")
    wanted = {row["query"] for row in item["rows"]}
    result = {}
    for line in gzip.decompress(raw).splitlines():
        row = json.loads(line)
        query = row["query"]
        if query not in wanted or row["model"] != "rl" or row["seed"] != seed:
            continue
        if query in result or row["action_seed"] != seed or row["token"] != query_rows[query]["token"]:
            raise ValueError(f"Inconsistent archived RL identity at {query}")
        native = finite_plan(row["native_trajectory"], 50)
        submitted = finite_plan(row["submitted_trajectory"])
        if ((row["source_hz"], row["submitted_hz"]) != (10, 2) or
                not np.array_equal(submitted, native[4:40:5])):
            raise ValueError(f"Projection into official 2 Hz format changed at {query}")
        result[query] = (native, submitted, int(row["timestamp_us"]), row["sample_id"])
    if result.keys() != wanted:
        raise ValueError(f"Missing archived native RL plans in {path}")
    return result


def load_plan(query, seed):
    group_id = archive_index[query]
    native, submitted, timestamp, sample = predictions(group_id, seed)[query]
    return native, submitted, timestamp, {"sample_id": sample, "path": str(archive_groups[group_id]["qwen_path"]),
                                           "sha256": archive_groups[group_id]["qwen_sha256"]}


def score_one(case, seed, version, split):
    query = case["query"]
    _, submitted, time, archive = load_plan(query, seed)
    current = observation(query)
    if current[0] != time:
        raise ValueError(f"Recorded current anchor timestamp disagrees at {query}")
    sources = [dict(archive, token=case["token"], timestamp_us=time, clock_offset_us=0)]
    priors = []
    previous_time = time
    for previous_query in predecessor_queries[query]:
        previous = observation(previous_query)
        interval = previous_time - previous[0]
        elapsed = time - previous[0]
        if not 0 < interval <= MAX_GAP_US or elapsed > SOURCE_TIMES_US[-1] - TARGET_TIMES_US[-1]:
            break
        native, _, archived_time, archive = load_plan(previous_query, seed)
        if previous[0] != archived_time:
            raise ValueError(f"Recorded preceding anchor timestamp disagrees at {previous_query}")
        priors.append(align(native, previous, current))
        sources.append(dict(archive, token=query_rows[previous_query]["token"], timestamp_us=previous[0],
                            clock_offset_us=elapsed))
        previous_time = previous[0]
    arms, weights, clock_weights = temporal_arms(submitted, priors)
    if not np.array_equal(arms["bb"], submitted):
        raise ValueError(f"Temporal baseline changed current trajectory at {query}")
    unique = {}
    indices = [unique.setdefault(np.ascontiguousarray(finite_plan(arms[arm])).tobytes(), len(unique)) for arm in ARMS]
    request = {"token": case["token"], "candidate_count": 1, "model": "temporal_qwen_rl",
               "seeds": range(len(unique)), "plans": [np.frombuffer(k).reshape(8, 3) for k in unique]}
    if version == 1:
        results = retry(lambda: projection.v1.score_case(1, dict(case, metric_cache=case["cache_v1"]), request,
                                                        projection.v1.settings))
    else:
        results = retry(lambda: projection.v2.score_case(2, case, request, projection.v2.settings))
    scores = [dict(results[i], cell=arm, log_id=case["log_name"], seed=seed) for arm, i in zip(ARMS, indices, strict=True)]
    return scores, {"token": case["token"], "log_id": case["log_name"], "raw_ego_log": query_rows[query]["raw_path"],
                    "sources": sources, "weights": weights, "clock_weights": clock_weights,
                    "plans": {arm: plan.tolist() for arm, plan in arms.items()}}, len(unique)


def score_shard(group_id, cases, output, split, seed, version, protocol_hash):
    raw_path = output / "raw" / (group_id + ".pkl.gz")
    input_path = output / "inputs" / (group_id + ".jsonl.gz")
    receipt_path = output / "raw" / (group_id + ".json")
    identity = {"protocol_sha256": protocol_hash, "tokens": [r["token"] for r in cases]}
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        if (receipt["identity"] != identity or receipt["inputs_sha256"] != digest(file_bytes(input_path)) or
                receipt["scores_sha256"] != digest(file_bytes(raw_path))):
            raise ValueError(f"Temporal checkpoint changed at {receipt_path}")
        return receipt
    raw, inputs, calls, coverage = [], [], 0, Counter()
    for case in cases:
        scores, record, actual = score_one(case, seed, version, split)
        raw.extend(scores)
        inputs.append(projection.v1.encode(record))
        calls += actual
        coverage[len(record["sources"]) - 1] += 1
    raw_data = gzip.compress(pickle.dumps(raw, protocol=5), compresslevel=1, mtime=0)
    input_data = gzip.compress(b"".join(inputs), compresslevel=3, mtime=0)
    receipt = dict(identity=identity, scores_sha256=digest(raw_data), inputs_sha256=digest(input_data),
                   singleton_calls=calls, predecessors=dict(coverage))
    projection.v1.atomic_bytes(raw_path, raw_data)
    projection.v1.atomic_bytes(input_path, input_data)
    projection.v1.atomic_bytes(receipt_path, projection.v1.encode(receipt))
    return receipt


def aggregate(output, panels, receipts, version, split, seed):
    raw = []
    for group_id, receipt in receipts.items():
        payload = file_bytes(output / "raw" / (group_id + ".pkl.gz"))
        if digest(payload) != receipt["scores_sha256"]:
            raise ValueError(f"Temporal scores changed in {group_id}")
        raw.extend(pickle.loads(gzip.decompress(payload)))
    scored = pd.DataFrame.from_records(raw)
    if len(scored) != len(panels) * len(ARMS) or scored.duplicated(["cell", "token"]).any():
        raise ValueError("Temporal panel coverage is not paired")
    if version == 2:
        from aggregate import V2_FIELDS, reduce_seed
        metrics = V2_FIELDS
    else:
        metrics = projection.v1.METRICS[1:]
    arm_scores, log_ids = {}, None
    cell_scores = {}
    for arm, rows in scored.groupby("cell", sort=False):
        if set(rows.token) != panels:
            raise ValueError(f"Incomplete temporal panel for {arm}")
        if version == 1:
            final = rows.copy()
        else:
            final, cell_scores[arm] = reduce_seed(rows.copy(), 2, None)
        if arm == "bb":
            baseline_delta = projection.parity(final, version, split, "rl", seed, metrics)
        keep = ["token", "log_id", "score", *metrics]
        if version == 2:
            keep += ["start_time", "pdm_score"]
        data = final[keep].sort_values("token").to_csv(index=False).encode()
        projection.v1.atomic_bytes(output / f"{arm}.csv.gz", gzip.compress(data, compresslevel=3, mtime=0))
        indexed = final.set_index("token").sort_index()
        arm_scores[arm] = indexed.score
        if log_ids is not None and not indexed.log_id.equals(log_ids):
            raise ValueError("Temporal arm has different driving logs")
        log_ids = indexed.log_id
    values = pd.DataFrame(arm_scores)
    for arm in ARMS[1:]:
        values[arm + "_minus_bb"] = values[arm] - values.bb
    sessions = log_ids.str.replace(r"_\d+_\d+$", "", regex=True)
    return {"max_baseline_delta": baseline_delta, "acquisition_sessions": int(sessions.nunique()),
            "driving_logs": int(log_ids.nunique()), "paired_session_bootstrap_0_1": projection.paired_summary(values, sessions),
            "paired_log_bootstrap_0_1": projection.paired_summary(values, log_ids), "official_v2_summary": cell_scores}


def select(split, smoke):
    all_rows = read_json(BINDING)[split]
    if len(all_rows) != projection.v2.COUNTS[split]:
        raise ValueError("Fixed NAVSIM panel size changed")
    queries = read_json(projection.QUERIES)
    subset = {row["query"]: queries[row["query"]] for row in all_rows}
    by_log = defaultdict(list)
    for query, row in subset.items():
        if row["frame_index"] is None:
            raise ValueError("Temporal ensembling needs published frame positions")
        by_log[(row["raw_path"], row["log_name"])].append((row["frame_index"], query))
    trailing = {}
    for entries in by_log.values():
        entries.sort()
        if len({pos for pos, _ in entries}) != len(entries):
            raise ValueError("Duplicate published frame positions in a driving log")
        ordered = [query for _, query in entries]
        for index, query in enumerate(ordered):
            trailing[query] = ordered[max(0, index - MAX_PRIORS):index][::-1]
    wanted = projection.v2.smoke_selection(split) if smoke else {row["token"] for row in all_rows}
    targets = [row for row in all_rows if row["token"] in wanted]
    predecessors = {row["query"]: trailing[row["query"]] for row in targets}
    sources = set(predecessors) | {q for group in predecessors.values() for q in group}
    groups = projection.prediction_groups(split, [r for r in all_rows if r["query"] in sources])
    index = {r["query"]: g["id"] for g in groups for r in g["rows"]}
    target_cases = {}
    for row in targets:
        target_cases.setdefault(index[row["query"]], []).append(row)
    return wanted, subset, predecessors, groups, index, target_cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, type=int, choices=(1, 2))
    parser.add_argument("--split", required=True, choices=("TEST", "TUNE"))
    parser.add_argument("--seed", type=int, choices=SEEDS, default=20261122)
    parser.add_argument("--workers", required=True, type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if (not output.is_relative_to(ROOT / "results") or not 1 <= args.workers <= len(os.sched_getaffinity(0)) or
            (args.smoke and args.split != "TUNE")):
        parser.error("Use project-local output, assigned workers and TUNE for the adjacent smoke")
    started = monotonic()
    for name in ("raw", "inputs", "cache"):
        (output / name).mkdir(exist_ok=True, parents=True)
    cache = output / "cache"
    os.environ.update(XDG_CACHE_HOME=str(cache), NUMBA_CACHE_DIR=str(cache / "numba"),
                      MPLCONFIGDIR=str(cache / "matplotlib"), TMPDIR=str(cache))
    print(f"Preparing v{args.version} {args.split} temporal ensembles", flush=True)
    global query_rows, predecessor_queries, archive_groups, archive_index
    wanted, query_rows, predecessor_queries, groups, archive_index, target_cases = select(args.split, args.smoke)
    archive_groups = {group["id"]: group for group in groups}
    sources = (Path(__file__), ROOT / "src/projection/score_main.py", ROOT / "src/inputs_v1.py", ROOT / "src/operators.py",
               ROOT / "src/score_v1.py", ROOT / "src/v2/score.py", BINDING, projection.QUERIES)
    protocol = {"version": args.version, "split": args.split, "seed": args.seed,
                "cells": ARMS, "max_prior_gap_us": MAX_GAP_US, "max_prior_plans": MAX_PRIORS,
                "full_horizon_us": int(TARGET_TIMES_US[-1]), "weights": "equal for all eligible plans",
                "tokens_sha256": digest(projection.v1.encode(sorted(wanted))),
                "source_archives": {g["id"]: g["qwen_sha256"] for g in groups},
                "files_sha256": {str(p): digest(file_bytes(p)) for p in sources},
                "citation": "Zhao et al., 2023, https://arxiv.org/abs/2304.13705; equal-weight driving adaptation"}
    protocol_data = projection.v1.encode(protocol)
    protocol_hash = digest(protocol_data)
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        target = output / "protocol.json"
        if target.exists() and file_bytes(target) != protocol_data:
            raise ValueError(f"Different temporal protocol already saved at {output}")
        if not target.exists():
            projection.v1.atomic_bytes(target, protocol_data)
        if args.version == 1:
            projection.v1.init_worker(cache)
        else:
            projection.v2.initialize(args.split, cache)
        receipts, n, calls, next_report = {}, 0, 0, 0.0
        coverage = Counter()
        progress = projection.v1.make_progress()
        progress(0, len(wanted))
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as executor:
            work = {executor.submit(score_shard, group, cases, output, args.split, args.seed, args.version, protocol_hash): group
                    for group, cases in target_cases.items()}
            for job in as_completed(work):
                receipt = job.result()
                receipts[work[job]] = receipt
                n += len(receipt["identity"]["tokens"])
                calls += receipt["singleton_calls"]
                coverage.update({int(k): v for k, v in receipt["predecessors"].items()})
                elapsed = monotonic() - started
                if elapsed >= next_report or n == len(wanted):
                    print(f"Coverage {n}/{len(wanted)}, {calls} singleton cases, {elapsed:.1f}s", flush=True)
                    progress(n, len(wanted))
                    next_report = elapsed + 10.0
        if n != len(wanted) or sum(coverage.values()) != len(wanted) or (args.smoke and not (coverage[1] or coverage[2])):
            raise ValueError("Temporal scoring needs complete coverage and a smoke with a qualifying predecessor")
        result = aggregate(output, wanted, receipts, args.version, args.split, args.seed)
        result.update(status="accepted", scenes=n, singleton_calls=calls, protocol_sha256=protocol_hash,
                      predecessor_counts=dict(sorted(coverage.items())), seconds=monotonic() - started)
        projection.v1.atomic_bytes(output / "acceptance.json", projection.v1.encode(result))
        print(f"Accepted {n} scenarios; predecessor coverage {dict(coverage)}; {result['max_baseline_delta']=}", flush=True)


if __name__ == "__main__":
    main()
