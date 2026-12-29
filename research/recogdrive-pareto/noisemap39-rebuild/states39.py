"""Formal full-state replay of existing supervision, independently restartable.

No learned reward model, candidate ranker, model sampling, or legacy verifier.
Existing plans are replayed by the native V1 simulator. Scores are official
simulation measurements. Full states and scene keys remain under OUT39/private.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import lzma
import os
from pathlib import Path
import pickle
import time

import numpy as np

from review39 import atomic

_context = None


def init(args):
    global _context
    import tracking19
    import semantic
    tracking19.init()
    names = ("offset", "group", "selected", "mask", "plan", "split")
    arrays = {name: np.load(args.labels / f"{name}.npy", mmap_mode="r", allow_pickle=False) for name in names}
    rows = json.loads((args.bank / "meta/train103.json").read_text())
    _context = args, tracking19, semantic, arrays, rows


def semantics(cache, world, semantic):
    poses, speed, dt, from_state = semantic._states(cache, world)
    start, end = np.median(speed[:5]), np.median(speed[-5:])
    delta = end - start
    lo, hi = np.quantile(speed, [.1, .9])
    span = hi - lo
    predicates = [
        (hi <= 1.5, hi >= 2.),
        (lo >= 2 and abs(delta) <= 1 and span <= 1.5,
         lo <= 1.5 or abs(delta) >= 1.5 or span >= 2),
        (delta >= 1.5, delta <= 1.),
        (delta <= -1.5, delta >= -1.),
    ]
    longitudinal = np.array([1 if yes else 0 if no else -1 for yes, no in predicates], dtype=np.int8)
    observation = {}
    lane, turn = semantic._lanes(observation, cache, poses[:, :2], dt)
    # Observed lane crossings do not establish adjacency / legal permission.
    # Keep those separate; do not upgrade a geometry proxy to a legal maneuver.
    topology = -1
    if lane == 0 and turn == 0:
        topology = 0  # observed corridor keeping outside junctions
    elif turn in (-1, 1):
        topology = 3 if turn == 1 else 4
    lane_observed = -2 if lane is None else lane
    turn_observed = -2 if turn is None else turn
    continuous = [start, end, delta, span, float(hi), float(lo)]
    evidence = [observation.get(k, 0) for k in (
        "map_available", "centerline_known", "lane_endpoints_unique", "roadblock_same",
        "within_block_change", "junction", "route_endpoints")]
    return longitudinal, topology, lane_observed, turn_observed, continuous, evidence


def run_chunk(part):
    args, tr, semantic, a, rows = _context
    output = args.out / "private" / "states" / f"part-{part:04d}.npz"
    event = args.out / "public" / "state-parts" / f"part-{part:04d}.json"
    if event.exists():
        return json.loads(event.read_text())
    start = part * args.chunk
    stop = min(len(rows), start + args.chunk)
    collected = {k: [] for k in ("row", "group", "historical_split", "world", "score", "longitudinal",
                                  "topology", "lane_observed", "turn_observed", "speed", "map_evidence")}
    failures = []
    counts = dict(scenes=0, trajectories=0, simulator_batches=0, simulator_proposals=0,
                  gt_trajectories=0, candidate_trajectories=0,
                  topology_known=0, lane_permission_unknown=0,
                  longitudinal_positive=[0] * 4, longitudinal_known=[0] * 4)
    for index in range(start, stop):
        first, last = a["offset"][index:index + 2]
        groups = a["group"][first:last]
        groups = groups[(a["selected"][groups] >= 0) & (a["mask"][groups] == 0)]
        plans = np.concatenate((np.asarray(rows[index]["gt"], dtype=np.float32)[None], a["plan"][groups]))
        row = rows[index]
        path = args.metrics / row["log"] / "unknown" / row["token"] / "metric_cache.pkl"
        try:
            with lzma.open(path, "rb") as stream:
                cache = pickle.load(stream)
            measurements = tr.pdm_score_batch_same_cache(
                cache, plans, tr.sampling, tr.sim, tr.scorer, use_exact_array_conversion=False)
            world = tr.sim.latest[1:].copy()
            scores = np.array([[m.score, m.no_at_fault_collisions, m.drivable_area_compliance,
                                m.ego_progress, m.time_to_collision_within_bound, m.comfort,
                                m.driving_direction_compliance] for m in measurements], dtype=np.float32)
            records = [semantics(cache, state, semantic) for state in world]
        except Exception as error:
            failures.append(dict(row=index, error=type(error).__name__, message=str(error)[:1500]))
            continue
        n = len(plans)
        counts["scenes"] += 1
        counts["trajectories"] += n
        counts["simulator_batches"] += 1
        counts["simulator_proposals"] += n + 1  # native scorer prepends its PDM reference
        counts["gt_trajectories"] += 1
        counts["candidate_trajectories"] += n - 1
        longitudinal = np.stack([r[0] for r in records])
        topology = np.array([r[1] for r in records], dtype=np.int8)
        lanes = np.array([r[2] for r in records], dtype=np.int8)
        turns = np.array([r[3] for r in records], dtype=np.int8)
        counts["topology_known"] += int((topology >= 0).sum())
        counts["lane_permission_unknown"] += int(np.isin(lanes, [-1, 1]).sum())
        for k in range(4):
            counts["longitudinal_positive"][k] += int((longitudinal[:, k] == 1).sum())
            counts["longitudinal_known"][k] += int((longitudinal[:, k] >= 0).sum())
        values = dict(row=np.full(n, index, np.int32), group=np.r_[-1, groups].astype(np.int32),
                      historical_split=np.full(n, a["split"][index], np.int8), world=world.astype(np.float32),
                      score=scores, longitudinal=longitudinal, topology=topology,
                      lane_observed=lanes, turn_observed=turns,
                      speed=np.array([r[4] for r in records], np.float32),
                      map_evidence=np.array([r[5] for r in records], np.int8))
        for key, value in values.items():
            collected[key].append(value)
    # Partial chunks retain successful rows; failures remain explicit and private.
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + f".{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **{k: np.concatenate(v) for k, v in collected.items() if v})
    temporary.replace(output)
    atomic(args.out / "private" / "state-failures" / f"part-{part:04d}.json", failures)
    result = dict(part=part, total_scene_rows=stop - start, failed_scenes=len(failures), **counts,
                  status="completed" if not failures else "partial")
    # Only a completed chunk is a resume completion event.
    if not failures:
        atomic(event, result)
    else:
        atomic(args.out / "public" / "state-partial" / event.name, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--chunk", type=int, default=128)
    args = parser.parse_args()
    rows = np.load(args.labels / "split.npy", mmap_mode="r", allow_pickle=False)
    parts = range((len(rows) + args.chunk - 1) // args.chunk)
    completed = args.out / "public" / "state-parts"
    pending = [part for part in parts if not (completed / f"part-{part:04d}.json").exists()]
    print("STATE_REPLAY_BEGIN", len(pending), "parts", args.workers, "workers", flush=True)
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(args,)) as pool:
        futures = {pool.submit(run_chunk, part): part for part in pending}
        for future in as_completed(futures):
            part = futures[future]
            try:
                result = future.result()
                print("STATE_PART", part, json.dumps(result), flush=True)
            except Exception as error:
                atomic(args.out / "private" / "state-task-errors" / f"part-{part:04d}.json",
                       dict(error=type(error).__name__, message=str(error)))
                print("STATE_TASK_ERROR", part, type(error).__name__, flush=True)
    print("STATE_REPLAY_RETURN", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main()
