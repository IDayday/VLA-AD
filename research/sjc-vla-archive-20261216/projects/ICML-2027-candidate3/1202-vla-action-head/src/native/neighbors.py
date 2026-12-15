"""Compare nominal versus executed neighbors on a fixed, same-scene TRAIN panel."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import sys
from time import monotonic

import score
from banks import SUPRIM_METRICS, StaticBank
import numpy as np


sys.path.insert(0, str(score.TASK / "src"))
from tracking_geometry import NativeExecution, activate_runtime


GATES = (0, 1, 4, 6)
W = np.array([0, 0, 5, 5, 0, 2, 0, 2], dtype=np.float64) / 14
ARMS = ("command", "executed", "shuffled_longitudinal")
METRICS = (*SUPRIM_METRICS, "historical_weighted_surrogate", "gate_disagreement", "validity_crossing")


def hash_order(text, seed):
    return score.sha256(f"{seed}:{text}".encode()).digest()


def make_panel(manifest, seeds, scene_count, queries, anchors):
    data = score.read(manifest)
    ordered = defaultdict(list)
    for i in data["indices"]["TRAIN"]:
        row = data["rows"][i]
        ordered[row["session"]].append(row)
    sessions = sorted(ordered, key=lambda s: hash_order(s, seeds))
    for rows in ordered.values():
        rows.sort(key=lambda row: hash_order(row["token"], seeds))
    # Traverse session ranks first, keeping all source sessions represented when budget permits.
    selected = [ordered[session][rank] for rank in range(max(map(len, ordered.values())))
                for session in sessions if rank < len(ordered[session])][:scene_count]
    if len(selected) != scene_count:
        raise ValueError("Requested more scenes than the frozen TRAIN split")
    selected.sort(key=lambda row: hash_order(row["token"], seeds))
    # Rotating a session-grouped list by max group size ensures donors use another recording.
    grouped = sorted(range(len(selected)), key=lambda i: (selected[i]["session"], hash_order(selected[i]["token"], seeds + 1)))
    width = max(Counter(row["session"] for row in selected).values())
    donors = dict(zip(grouped, grouped[width:] + grouped[:width], strict=True))
    if any(row["session"] == selected[donors[i]]["session"] for i, row in enumerate(selected)):
        raise ValueError("Cannot build a different-session shuffled-state control")
    candidates = np.random.default_rng(seeds).choice(8192, size=queries + anchors, replace=False)
    return selected, donors, np.sort(candidates[:queries]), np.sort(candidates[queries:])


def read_state(case):
    row, cache_path = case
    cache = score.load_cache(cache_path)
    if cache.log_name != row["log_name"] or getattr(cache, "token", row["token"]) != row["token"]:
        raise ValueError(f"Metric cache mismatch for {row['token']}")
    ego = cache.ego_state
    speed = ego.dynamic_car_state.rear_axle_velocity_2d
    accel = ego.dynamic_car_state.rear_axle_acceleration_2d
    return (speed.x, accel.x, speed.y, accel.y, ego.tire_steering_angle)


def nearest(poses, q, topk):
    """Rank by mean squared rear-axle displacement over the 40 matched time slots."""
    flat = np.ascontiguousarray(poses[..., :2]).reshape(len(poses), -1)
    queries, anchors = flat[:q], flat[q:]
    dis = (queries**2).sum(axis=1)[:, None] + (anchors**2).sum(axis=1)[None] - 2 * (queries @ anchors.T)
    return np.argsort(np.maximum(dis, 0), axis=1, kind="stable")[:, :topk]


def initialize(query_ids, anchor_ids, topk, runtime):
    global bank, tracker, ids, command, q
    activate_runtime("v2.2", runtime)
    bank = StaticBank()
    ids = np.concatenate((query_ids, anchor_ids))
    q = len(query_ids)
    poses = bank.vocabulary[ids]
    tracker = NativeExecution(poses)
    command = nearest(poses.astype(np.float64), q, topk)


def score_scene(job):
    token, causal, donor, topk = job
    vx, ax, vy, ay, steering = causal
    cvx, cax = donor[:2]
    executed = tracker.run(vx, ax, vy=vy, ay=ay, steering=steering)
    shuffled = tracker.run(cvx, cax, vy=vy, ay=ay, steering=steering)
    neighbors = np.stack((command, nearest(executed, q, topk), nearest(shuffled, q, topk)))
    labels = bank.get(token, ids)["metrics"].astype(np.float64)
    gates = labels[:, GATES].prod(axis=1)
    surrogate = gates * (labels @ W)
    measured = np.concatenate((labels, surrogate[:, None]), axis=1)
    compared = measured[q:][neighbors]
    errors = np.abs(compared - measured[:q][None, :, None])
    gate_n = gates[q:][neighbors]
    unequal = gate_n != gates[:q][None, :, None]
    crossing = (gate_n > 0) != (gates[:q][None, :, None] > 0)
    errors = np.concatenate((errors, unequal[..., None], crossing[..., None]), axis=-1)
    return ids[q:][neighbors], errors, gates[:q] > 0


def bootstrap(samples, sessions, seed, resamples=2000):
    # Every bootstrap draw resamples recording sessions with replacement and is scenario-weighted.
    unique, inverse = np.unique(sessions, return_inverse=True)
    sums = np.zeros((len(unique), *samples.shape[1:]), dtype=np.float64)
    np.add.at(sums, inverse, samples)
    counts = np.bincount(inverse)
    draws = np.random.default_rng(seed).integers(len(unique), size=(resamples, len(unique)))
    weights = np.zeros((resamples, len(unique)), dtype=int)
    np.add.at(weights, (np.arange(resamples)[:, None], draws), 1)
    replicated = np.einsum("rs,sam->ram", weights, sums) / counts[draws].sum(axis=1)[:, None, None]
    return np.quantile(replicated, (0.025, 0.975), axis=0)


def main(args):
    if (args.scenes < 2 or args.queries < 1 or not 1 <= args.topk <= args.anchors
            or args.queries + args.anchors > 8192 or args.workers < 1):
        raise ValueError("Invalid panel or parallelism settings")
    if not args.output.resolve().is_relative_to(score.TASK / "evidence/native"):
        raise ValueError("Write neighbor evidence under task-local evidence/native")
    started = monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    cases, _, manifest = score.population("TRAIN", "v2.2")
    scenes, donors, query_ids, anchor_ids = make_panel(manifest, args.seed, args.scenes, args.queries, args.anchors)
    tokens = [row["token"] for row in scenes]
    sessions = [row["session"] for row in scenes]
    donor_order = [donors[i] for i in range(len(tokens))]
    panel = {"tokens": tokens, "sessions": sessions, "donor_token": [tokens[i] for i in donor_order],
             "seed": args.seed, "query_ids": query_ids.tolist(), "anchor_ids": anchor_ids.tolist(), "topk": args.topk,
             "manifest_sha256": score.digest(manifest), "tracker_sha256": score.digest(score.TASK / "src/tracking_geometry.py"),
             "score_source_sha256": score.digest(Path(__file__))}
    score.dump(args.output / "panel.json", panel)
    runtime = score.TASK / "cache/native/runtime"
    activate_runtime("v2.2", runtime)
    states = [read_state((row, cases[row["token"]][1])) for row in scenes]
    jobs = [(token, states[i], states[donors[i]], args.topk) for i, token in enumerate(tokens)]
    options = (query_ids, anchor_ids, args.topk, runtime)
    if args.workers == 1:
        initialize(*options)
        records = list(map(score_scene, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=initialize, initargs=options) as pool:
            records = []
            for i, record in enumerate(pool.map(score_scene, jobs, chunksize=2), 1):
                records.append(record)
                if i % 16 == 0:
                    print(f"Scored {i}/{len(jobs)} TRAIN scenes", flush=True)
    neighbor_ids, errors, feasible = map(np.stack, zip(*records, strict=True))
    means = errors.mean(axis=(2, 3))
    differences = means[:, 1:] - means[:, :1]
    intervals = bootstrap(differences, sessions, args.seed + 2)
    change = (neighbor_ids[:, 1:, :, 0] != neighbor_ids[:, :1, :, 0]).mean(axis=2)
    states = np.asarray(states)
    feasible_count = int(feasible.sum())
    with (args.output / "scene-data.npz").open("wb") as stream:
        np.savez_compressed(stream, token=tokens, session=sessions, initial_state=states,
                            shuffled_index=donor_order,
                            anchor_ids=anchor_ids, query_ids=query_ids, feasible=feasible, neighbor_ids=neighbor_ids,
                            errors=errors, arms=ARMS, metric_names=METRICS)
    by_arm = {arm: {metric: float(means[:, a, m].mean()) for m, metric in enumerate(METRICS)} for a, arm in enumerate(ARMS)}
    comparisons = {arm: {metric: {"mean_difference": float(differences[:, a, m].mean()),
                                  "ci95": intervals[:, a, m].tolist()}
                         for m, metric in enumerate(METRICS)} for a, arm in enumerate(ARMS[1:])}
    positive = None
    if feasible_count:
        rows = errors.transpose(0, 2, 1, 3, 4)[feasible].mean(axis=(0, 2))
        positive = {arm: dict(zip(METRICS, rows[i].tolist(), strict=True)) for i, arm in enumerate(ARMS)}
    score.dump(args.output / "summary.json", {
        "split": "TRAIN", "scenes": len(tokens), "sessions": len(set(sessions)), "queries_per_scene": args.queries,
        "anchors_per_scene": args.anchors, "neighbors_per_query": args.topk, "elapsed_seconds": monotonic() - started,
        "actual_tracker_vs_command_top1_changed_fraction": float(change[:, 0].mean()),
        "shuffled_tracker_vs_command_top1_changed_fraction": float(change[:, 1].mean()),
        "shuffled_speed_mean_absolute_change_mps": float(np.abs(states[:, 0] - states[donor_order, 0]).mean()),
        "metrics_by_arm": by_arm, "paired_differences_vs_command": comparisons,
        "donor_gate_positive_queries": feasible_count, "metrics_by_arm_gate_positive_queries": positive,
        "scene_data_sha256": score.digest(args.output / "scene-data.npz"), "panel_sha256": score.digest(args.output / "panel.json"),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--scenes", type=int, default=256)
    parser.add_argument("--anchors", type=int, default=2048)
    parser.add_argument("--queries", type=int, default=64)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    main(parser.parse_args())
