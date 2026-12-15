"""Score custom 2 Hz TRAIN/TUNE candidates with singleton-equivalent NAVSIM feedback."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
import lzma
import multiprocessing
import os
from pathlib import Path
import pickle
from time import monotonic

import numpy as np

import score_navsim as native
from score_pack import atomic, digest, encode, read, write_array, write_bytes


V1_METRICS = (
    "no_at_fault_collisions", "drivable_area_compliance", "ego_progress", "time_to_collision_within_bound",
    "comfort", "driving_direction_compliance", "score",
)
V2_METRICS = (
    "no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance", "traffic_light_compliance",
    "ego_progress", "time_to_collision_within_bound", "lane_keeping", "history_comfort", "score_no_ec", "pdm_score",
)
MULTI_V1 = ("NO_COLLISION", "DRIVABLE_AREA")
MULTI_V2 = (*MULTI_V1, "DRIVING_DIRECTION", "TRAFFIC_LIGHT_COMPLIANCE")
WEIGHTED_V1 = ("PROGRESS", "TTC", "COMFORTABLE", "DRIVING_DIRECTION")
WEIGHTED_V2 = ("PROGRESS", "TTC", "LANE_KEEPING", "HISTORY_COMFORT")
PARITY_TOLERANCE = 1e-6


class CandidateScorer:
    """Use one pinned NAVSIM protocol per Python process."""

    def __init__(self, version, output):
        if version not in (1, 2):
            raise ValueError("Expected NAVSIM version 1 or 2")
        native.runtime(Path(output), version, False)
        from navsim.common.dataclasses import Trajectory
        from navsim.evaluate.pdm_score import get_trajectory_as_array, pdm_score, transform_trajectory
        from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import MultiMetricIndex, WeightedMetricIndex
        from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

        self.version = version
        self.names = V1_METRICS if version == 1 else V2_METRICS
        self.sampling, self.simulator, self.scorer, self.traffic = native.settings
        self.input_sampling = TrajectorySampling(num_poses=8, interval_length=0.5)
        self.trajectory = Trajectory
        self.transform = transform_trajectory
        self.interpolate = get_trajectory_as_array
        self.official = pdm_score
        multi_names, weighted_names = (MULTI_V1, WEIGHTED_V1) if version == 1 else (MULTI_V2, WEIGHTED_V2)
        self.gate_indices = [getattr(MultiMetricIndex, name) for name in multi_names]
        self.weighted_indices = [getattr(WeightedMetricIndex, name) for name in weighted_names]
        self.progress_index = WeightedMetricIndex.PROGRESS
        self.weights = self.scorer._config.weighted_metrics_array.copy()
        if version == 2:
            from navsim.common.enums import SceneFrameType
            from navsim.traffic_agents_policies.log_replay_traffic_agents import LogReplayTrafficAgents

            if type(self.traffic) is not LogReplayTrafficAgents:
                raise ValueError("The batch evaluator requires non-reactive log replay")
            self.original_frame_type = SceneFrameType.ORIGINAL
            self.weights[WeightedMetricIndex.TWO_FRAME_EXTENDED_COMFORT] = 0.0

    def get_cache(self, case):
        path = Path(case[f"cache_v{self.version}"])
        cache = pickle.loads(lzma.decompress(read(path)))
        if self.version == 2 and cache.log_name != case["log_name"]:
            raise ValueError(f"Wrong cache source for {case['token']}")
        return cache

    def simulated(self, cache, arrays):
        return self.simulator.simulate_proposals(np.stack(arrays), cache.ego_state)

    def states(self, cache, trajectory):
        return self.interpolate(trajectory, self.sampling, cache.ego_state.time_point)

    def score_simulated(self, cache, simulations, include_history):
        common = (simulations, cache.observation, cache.centerline, cache.route_lane_ids, cache.drivable_area_map)
        if self.version == 1:
            return self.scorer.score_proposals(*common)
        # Log replay depends on the cache and current ego box, independently of the proposal.
        traffic = self.traffic.simulate_environment(simulations[0], cache)
        if len(traffic) != simulations.shape[1]:
            raise ValueError("Traffic observations do not cover the simulation horizon")
        history = cache.past_human_trajectory if include_history else None
        return self.scorer.score_proposals(*common, cache.map_parameters, traffic, history)

    def human_override(self, cache):
        if self.version == 1 or not self.scorer._config.human_penalty_filter or cache.scene_type != self.original_frame_type:
            return ()
        human = self.transform(cache.human_trajectory, cache.ego_state)
        simulation = self.simulated(cache, [self.states(cache, human)])
        result = self.score_simulated(cache, simulation, include_history=False)[0].iloc[0]
        return tuple(index for index, name in enumerate(self.names[:8]) if result[name] == 0)

    def score_batch(self, cache, poses, batch_size):
        reference = self.states(cache, cache.trajectory)
        override = self.human_override(cache)
        pieces = []
        for offset in range(0, len(poses), batch_size):
            plan_states = [self.states(cache, self.transform(self.trajectory(plan, self.input_sampling), cache.ego_state))
                           for plan in poses[offset:offset + batch_size]]
            simulations = self.simulated(cache, [reference, *plan_states])
            self.score_simulated(cache, simulations, include_history=True)
            scorer = self.scorer
            gate = scorer._multi_metrics.prod(axis=0)
            masked_progress = scorer._progress_raw * gate
            denominator = np.maximum(masked_progress[:1], masked_progress[1:])
            above_threshold = denominator > scorer._config.progress_distance_threshold
            raw_weighted = scorer._weighted_metrics[:, 1:].copy()
            if self.version == 1:
                progress = (gate[1:] != 0).astype(np.float64)
                np.divide(masked_progress[1:], denominator, out=progress, where=above_threshold)
            else:
                progress = np.ones_like(denominator)
                np.divide(scorer._progress_raw[1:], denominator, out=progress, where=above_threshold)
                np.clip(progress, 0, 1, out=progress)
            raw_weighted[self.progress_index] = progress
            raw_score = gate[1:] * (raw_weighted * self.weights[:, None]).sum(axis=0) / self.weights.sum()
            gate_fields = scorer._multi_metrics[self.gate_indices, 1:]
            weighted_fields = raw_weighted[self.weighted_indices]
            fields = np.concatenate((gate_fields, weighted_fields), axis=0)
            if self.version == 1:
                pieces.append(np.vstack((fields, raw_score)).T)
                continue
            if override:
                fields[list(override)] = 1.0
                raw_weighted[self.weighted_indices] = fields[len(MULTI_V2):]
            score_no_ec = fields[:len(MULTI_V2)].prod(axis=0) * (raw_weighted * self.weights[:, None]).sum(axis=0) / self.weights.sum()
            pieces.append(np.vstack((fields, score_no_ec, raw_score)).T)
        return np.concatenate(pieces)

    def score_singletons(self, cache, poses):
        rows = []
        for plan in poses:
            trajectory = self.trajectory(plan, self.input_sampling)
            args = (cache, trajectory, self.sampling, self.simulator, self.scorer)
            if self.version == 1:
                result = asdict(self.official(*args))
            else:
                frame, _ = self.official(*args, self.traffic)
                result = frame.iloc[0].to_dict()
                result["score_no_ec"] = (result["multiplicative_metrics_prod"] *
                                         (result["weighted_metrics"] * self.weights).sum() / self.weights.sum())
            rows.append([float(result[name]) for name in self.names])
        return np.asarray(rows)


def load_cases(path, bank_path):
    if path.suffix == ".json":
        if bank_path is not None:
            raise ValueError("JSON candidates already include poses")
        data = json.loads(read(path), object_pairs_hook=native.unique_object)
        tokens = np.asarray(list(data))
        ids = np.asarray([list(candidates) for candidates in data.values()])
        poses = np.asarray([list(candidates.values()) for candidates in data.values()])
        return tokens, ids, poses
    if path.suffix != ".npz":
        raise ValueError("Input should be JSON or NPZ")
    with np.load(path, allow_pickle=False) as source:
        tokens = source["tokens"]
        ids = source["candidate_ids"]
        direct_poses = source["poses"] if bank_path is None else None
    if bank_path is None:
        return tokens, ids, direct_poses
    if bank_path.suffix == ".npz":
        with np.load(bank_path, allow_pickle=False) as source:
            bank = source["poses"]
    else:
        bank = np.load(bank_path, mmap_mode="r", allow_pickle=False)
    if bank.ndim != 3 or bank.shape[1:] != (8, 3) or bank.dtype.kind not in "iuf" or not np.isfinite(bank).all():
        raise ValueError("Expected a finite poses[B,8,3] action bank")
    if ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= len(bank)):
        raise ValueError("Candidate IDs must index the supplied bank")
    return tokens, ids, bank


def run_scene(job):
    token, case, poses, batch_size, to_verify = job
    poses = np.asarray(poses, dtype=np.float64)
    start = monotonic()
    cache = engine.get_cache(case)
    cache_s = monotonic() - start
    start = monotonic()
    score = engine.score_batch(cache, poses, batch_size)
    batch_s = monotonic() - start
    if score.shape != (len(poses), len(engine.names)) or not np.isfinite(score).all() or np.any((score < 0) | (score > 1)):
        raise ValueError(f"Invalid NAVSIM score for {token}")
    verify = np.linspace(0, len(poses) - 1, min(to_verify, len(poses)), dtype=int)
    errors = None
    singleton_s = None
    if len(verify):
        reference_cache = engine.get_cache(case)
        start = monotonic()
        official = engine.score_singletons(reference_cache, poses[verify])
        singleton_s = monotonic() - start
        errors = np.max(np.abs(official - score[verify]), axis=0)
        if not np.isfinite(errors).all() or np.max(errors) >= PARITY_TOLERANCE:
            raise ValueError(f"Official NAVSIM parity failed for {token}: {dict(zip(engine.names, errors))}")
    return score, {"token": token, "candidates": len(poses), "cache_s": cache_s, "batch_s": batch_s,
                   "verified": len(verify), "singleton_s": singleton_s,
                   "max_error_by_metric": dict(zip(engine.names, errors.tolist(), strict=True)) if errors is not None else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, choices=("v1", "v2"))
    parser.add_argument("--split", required=True, choices=("TRAIN", "TUNE"))
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--bank", type=Path, help="Optional [B,8,3] NPY or poses array in NPZ")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", default=1, type=int)
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--verify-per-scene", default=0, type=int)
    args = parser.parse_args()
    if not 1 <= args.workers <= len(os.sched_getaffinity(0)) or args.batch_size < 1 or args.verify_per_scene < 0:
        parser.error("Invalid worker, batch-size or verification count")
    start = monotonic()
    output = args.output.resolve()
    if not output.is_relative_to(native.TASK) or output == native.TASK or output.exists():
        raise ValueError("Use a new output directory within this task")
    binding = read(native.BINDING)
    cases = native.load_cohort(binding, args.split)
    tokens, ids, poses = load_cases(args.input, args.bank)
    if tokens.ndim != 1 or tokens.dtype.kind != "U" or len(tokens) == 0 or set(tokens) - cases.keys() or len(set(tokens)) != len(tokens):
        raise ValueError(f"Expected unique scene tokens from {args.split}")
    if ids.ndim != 2 or ids.shape[0] != len(tokens) or not ids.shape[1] or ids.dtype.kind not in "iuU":
        raise ValueError("Expected candidate_ids[N,M] containing unique IDs per scene")
    if any(len(set(row)) != len(row) for row in ids):
        raise ValueError("Candidate IDs are duplicated within a scene")
    if args.bank is None and (poses.shape != (*ids.shape, 8, 3) or poses.dtype.kind not in "iuf" or not np.isfinite(poses).all()):
        raise ValueError("Expected finite numeric poses[N,M,8,3]")

    global engine
    engine = CandidateScorer(native.VERSION[args.protocol], output)
    jobs = ((str(token), cases[token], poses[row] if args.bank is None else poses[ids[row]],
             args.batch_size, args.verify_per_scene) for row, token in enumerate(tokens))
    output.mkdir(parents=True, exist_ok=False)
    metrics_path = output / "metrics.npy"
    storage = np.lib.format.open_memmap(output / ".metrics.pending", mode="w+", dtype=np.float64,
                                        shape=(*ids.shape, len(engine.names)))
    details = []
    if args.workers == 1:
        for index, (values, receipt) in enumerate(map(run_scene, jobs)):
            storage[index] = values
            details.append(receipt)
    else:
        ectx = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ectx) as executor:
            for index, (values, receipt) in enumerate(executor.map(run_scene, jobs)):
                storage[index] = values
                details.append(receipt)
    storage.flush()
    del storage
    (output / ".metrics.pending").replace(metrics_path)
    write_array(output / "tokens.npy", tokens)
    write_array(output / "candidate_ids.npy", ids)
    write_bytes(output / "per-scene.jsonl", b"".join(encode(row) for row in details))
    verified = sum(row["verified"] for row in details)
    summary = {
        "protocol": args.protocol, "split": args.split, "scenes": len(tokens), "candidates_per_scene": ids.shape[1],
        "metric_names": list(engine.names), "verified": verified, "parity_tolerance": PARITY_TOLERANCE,
        "max_error_by_metric": {name: max(row["max_error_by_metric"][name] for row in details) for name in engine.names} if verified else None,
        "cache_worker_s": sum(row["cache_s"] for row in details), "batch_worker_s": sum(row["batch_s"] for row in details),
        "singleton_worker_s": sum(row["singleton_s"] for row in details) if verified else None,
        "input_sha256": digest(args.input), "bank_sha256": digest(args.bank) if args.bank else None,
        "binding_sha256": hashlib.sha256(binding).hexdigest(), "source_sha256": digest(Path(__file__)),
        "files_sha256": {name: digest(output / name) for name in ("tokens.npy", "candidate_ids.npy", "metrics.npy", "per-scene.jsonl")},
        "elapsed_s": monotonic() - start,
    }
    write_bytes(output / "complete.json", encode(summary))
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
