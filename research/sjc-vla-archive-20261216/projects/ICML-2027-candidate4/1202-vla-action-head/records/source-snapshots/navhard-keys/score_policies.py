"""Evaluate aligned NAVSIM policies in one cache pass, keeping each policy's rollouts."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
import json
import lzma
import multiprocessing
import os
from pathlib import Path
import pickle
import re
from time import monotonic

import numpy as np
import pandas as pd

from score_candidates import CandidateScorer, V1_METRICS, V2_METRICS
import score_navsim as native
from score_pack import digest, encode, read, write_array, write_bytes


class SharedLogReplay(CandidateScorer):
    def score_simulated(self, cache, simulations, include_history):
        if self.version == 2 and include_history:
            self.rollout_batches.append(simulations[1:])
        return super().score_simulated(cache, simulations, include_history)

    def evaluate(self, cache, poses):
        self.rollout_batches = []
        scores = self.score_batch(cache, poses, 64)
        states = np.concatenate(self.rollout_batches) if self.version == 2 else None
        return scores, states


def initialize(output, protocol):
    global engine, settings, official_score, trajectory_type, input_sampling, weighted_indices, state_shape
    version = native.VERSION[protocol]
    if protocol == "navhard":
        engine = None
        native.runtime(output, version, True)
    else:
        engine = SharedLogReplay(version, output)
    settings = native.settings
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex, WeightedMetricIndex
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    trajectory_type, official_score = Trajectory, pdm_score
    input_sampling = TrajectorySampling(num_poses=8, interval_length=0.5)
    state_shape = (settings[0].num_poses + 1, StateIndex.size())
    if version == 2:
        weighted_indices = [WeightedMetricIndex.PROGRESS, WeightedMetricIndex.TTC,
                            WeightedMetricIndex.LANE_KEEPING, WeightedMetricIndex.HISTORY_COMFORT]


def reactive(payload, poses):
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.common.geometry.convert import relative_to_absolute_poses

    sampling, simulator, scorer, traffic = settings
    weights = no_ec_weights()
    scores = []
    states = []
    endpoints = []
    for plan in poses:
        # The official reactive scorer mutates observation. Recreate it with the rest of the scene
        # from already-decoded bytes for every policy, keeping traffic and observation isolated.
        cache = pickle.loads(payload)
        prediction = trajectory_type(plan, input_sampling)
        raw, simulated = official_score(cache, prediction, sampling, simulator, scorer, traffic)
        row = raw.iloc[0]
        no_ec = row["multiplicative_metrics_prod"] * (row["weighted_metrics"] * weights).sum() / weights.sum()
        scores.append([*(float(row[name]) for name in V2_METRICS[:8]), float(no_ec), float(row["pdm_score"])])
        states.append(simulated)
        rear_axle = cache.ego_state.rear_axle
        endpoint, = relative_to_absolute_poses(rear_axle, [StateSE2(*plan[-1])])
        endpoints.append((rear_axle.x, rear_axle.y, endpoint.x, endpoint.y))
    return np.asarray(scores), np.asarray(states), np.asarray(endpoints), cache


def no_ec_weights():
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import WeightedMetricIndex

    weights = settings[2]._config.weighted_metrics_array.copy()
    weights[WeightedMetricIndex.TWO_FRAME_EXTENDED_COMFORT] = 0.0
    return weights


def scenes(job):
    protocol, case, poses, verify = job
    version = native.VERSION[protocol]
    path = Path(case[f"cache_v{version}"])
    begin = monotonic()
    data = lzma.decompress(read(path))
    load_s = monotonic() - begin
    start = monotonic()
    if protocol == "navhard":
        metrics, states, endpoints, cache = reactive(data, poses)
    else:
        cache = pickle.loads(data)
        metrics, states = engine.evaluate(cache, poses)
        endpoints = None
    elapsed = monotonic() - start
    error = None
    if verify and engine is not None:
        start = monotonic()
        official = engine.score_singletons(pickle.loads(data), poses)
        error = np.abs(official - metrics).max(axis=0)
        if not np.isfinite(error).all() or error.max() >= 1e-6:
            raise ValueError(f"Multi-policy singleton parity failed at {case['token']}: {error}")
        verify_s = monotonic() - start
    else:
        verify_s = None
    if not np.isfinite(metrics).all() or np.any((metrics < 0) | (metrics > 1)):
        raise ValueError(f"Invalid metrics for {case['token']}")
    common = None
    if version == 2:
        if cache.log_name != case["log_name"] or not np.isfinite(states).all():
            raise ValueError(f"Unexpected v2 source or rollout for {case['token']}")
        common = (cache.log_name, cache.scene_type, float(cache.timepoint.time_s))
    return metrics, states, endpoints, common, (load_s, elapsed, verify_s), error


def load_panel(path):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as panel:
            values = (panel["tokens"] if "tokens" in panel else panel["token"]).tolist()
    elif path.suffix == ".json":
        value = json.loads(read(path), object_pairs_hook=native.unique_object)
        values = value["tokens"] if isinstance(value, dict) else value
    else:
        values = read(path).decode().split()
    tokens = [v.decode("ascii") if isinstance(v, bytes) else v for v in values]
    if not tokens or any(not isinstance(token, str) for token in tokens) or len(set(tokens)) != len(tokens):
        raise ValueError("Expected unique panel tokens")
    return tokens


def inputs(args, cohort):
    declarations = {}
    for item in args.predictions:
        name, sep, path = item.partition("=")
        if (not sep or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name in declarations
                or name in {"complete.json", "tokens.npy"}):
            raise ValueError("Every prediction must have a unique model name and path as NAME=FILE")
        declarations[name] = Path(path)
    tokens = sorted(load_panel(args.panel)) if args.panel else None
    loaded = []
    metadata = {}
    for name, path in declarations.items():
        contents = read(path)
        predictions = json.loads(contents, object_pairs_hook=native.unique_object)
        if not isinstance(predictions, dict) or not predictions or predictions.keys() - cohort.keys():
            raise ValueError(f"{name} has an empty submission or unknown split tokens")
        if tokens is None:
            tokens = sorted(predictions if args.smoke else cohort)
        if predictions.keys() != set(tokens) and (args.panel is None or predictions.keys() != cohort.keys()):
            raise ValueError(f"{name} does not predict the same {len(tokens)} selected scene tokens")
        try:
            values = np.asarray([predictions[token] for token in tokens])
        except KeyError as error:
            raise ValueError(f"{name} is missing selected scenes") from error
        if values.shape != (len(tokens), 8, 3) or values.dtype.kind not in "iuf" or not np.isfinite(values).all():
            raise ValueError(f"{name} must provide finite ego-relative numeric plans [8,3]")
        loaded.append(values.astype(np.float64, copy=False))
        metadata[name] = {"file": str(path.resolve()), "sha256": hashlib.sha256(contents).hexdigest(),
                          "source_scene_count": len(predictions)}
    if not tokens or set(tokens) - cohort.keys():
        raise ValueError("Panel includes scenes outside the requested split")
    return tokens, np.stack(loaded, axis=1), metadata


def parallel(jobs, workers):
    if workers == 1:
        for index, job in jobs:
            yield index, scenes(job)
        return
    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as executor:
        active = {}
        for _ in range(workers * 2):
            item = next(jobs, None)
            if item is None:
                break
            index, job = item
            active[executor.submit(scenes, job)] = index
        while active:
            completed, _ = wait(active, return_when=FIRST_COMPLETED)
            for task in completed:
                yield active.pop(task), task.result()
                item = next(jobs, None)
                if item is not None:
                    index, job = item
                    active[executor.submit(scenes, job)] = index


def raw_frame(tokens, scores, states, endpoints, common, version):
    names = V1_METRICS if version == 1 else V2_METRICS
    frame = pd.DataFrame(scores, columns=names)
    frame["token"] = tokens
    if version == 2:
        log, frame_types, time = zip(*common, strict=True)
        frame["log_name"] = log
        frame["frame_type"] = frame_types
        frame["start_time"] = time
        weights = settings[2]._config.weighted_metrics_array
        values = np.zeros((len(tokens), len(weights)))
        values[:, weighted_indices] = scores[:, 4:8]
        frame["weighted_metrics"] = list(values)
        frame["weighted_metrics_array"] = [weights] * len(tokens)
        frame["multiplicative_metrics_prod"] = scores[:, :4].prod(axis=1)
        frame["ego_simulated_states"] = list(states)
        if endpoints is not None:
            frame[["start_point_x", "start_point_y", "endpoint_x", "endpoint_y"]] = endpoints
    return frame


def evaluate(args):
    begin = monotonic()
    output = args.output.resolve()
    if not output.is_relative_to(native.TASK) or output == native.TASK or output.exists():
        raise ValueError("Use a new output directory within this task")
    protocol = args.protocol
    version = native.VERSION[protocol]
    binding = read(native.BINDING)
    cohort = native.load_cohort(binding, args.split)
    tokens, plans, metadata = inputs(args, cohort)
    names = list(metadata)
    map_data = read(native.HARD_MAPPING) if protocol == "navhard" else None
    mapping = native.load_mapping(map_data, dict.fromkeys(tokens), cohort) if map_data else None
    initialize(output, protocol)
    columns = V1_METRICS if version == 1 else V2_METRICS
    output.mkdir(parents=True, exist_ok=False)
    names_dirs = [output / name for name in names]
    raw = np.empty((len(tokens), len(names), len(columns)), dtype=np.float64)
    endpoints = np.empty((len(tokens), len(names), 4), dtype=np.float64) if mapping else None
    common = [None] * len(tokens)
    rollouts = []
    for directory in names_dirs:
        directory.mkdir()
        if version == 2:
            rollouts.append(np.lib.format.open_memmap(directory / "states.npy", mode="w+", dtype=np.float64,
                                                      shape=(len(tokens), *state_shape)))
    capacity = min(args.verify_scenes, len(tokens)) if protocol != "navhard" else 0
    verify = set(np.linspace(0, len(tokens) - 1, capacity, dtype=int))
    jobs = ((idx, (protocol, cohort[token], plans[idx], idx in verify)) for idx, token in enumerate(tokens))
    elapsed = np.zeros(3)
    parity = np.zeros(len(columns)) if verify else None
    completed = 0
    for idx, (values, states, points, info, timing, error) in parallel(jobs, args.workers):
        raw[idx] = values
        common[idx] = info
        if states is not None:
            for target, state in zip(rollouts, states, strict=True):
                target[idx] = state
        if points is not None:
            endpoints[idx] = points
        elapsed += np.array([0 if x is None else x for x in timing])
        if error is not None:
            parity = np.maximum(parity, error)
        completed += 1
        if completed % 256 == 0:
            print(f"Scored {completed}/{len(tokens)} scenes for {len(names)} policies", flush=True)
    if completed != len(tokens):
        raise ValueError("Multi-policy scenes are incomplete")

    write_array(output / "tokens.npy", np.asarray(tokens, dtype="U16"))
    from aggregate import V1_FIELDS, V2_FIELDS, reduce_seed

    per_model = {}
    for index, (name, directory) in enumerate(zip(names, names_dirs, strict=True)):
        state = rollouts[index] if version == 2 else None
        if state is not None:
            state.flush()
        points = endpoints[:, index] if endpoints is not None else None
        frame = raw_frame(tokens, raw[:, index], state, points, common, version)
        final, result = reduce_seed(frame, version, mapping)
        keep = ["token", "score", *(V1_FIELDS if version == 1 else V2_FIELDS)]
        if version == 2:
            keep += ["pdm_score", "log_name", "start_time"]
        if mapping is not None:
            keep += ["weight"]
        if len(final) != len(tokens) or set(final["token"]) != set(tokens):
            raise ValueError(f"Aggregation did not cover {name}'s planned scenes")
        path = directory / "per-scene.csv.gz"
        final[keep].sort_values("token").to_csv(path, index=False)
        artifacts = {path.name: digest(path)}
        if state is not None:
            artifacts["states.npy"] = digest(directory / "states.npy")
        per_model[name] = {**result, "files_sha256": artifacts}

    receipt = {"status": "smoke" if args.smoke else "panel" if args.panel else "complete",
               "protocol": protocol, "split": args.split, "models": per_model, "predictions": metadata,
               "value_unit": "percentage_points", "per_scene_value_unit": "0_to_1", "scenes": len(tokens),
               "full_split_count": len(cohort), "full_split_covered": len(tokens) == len(cohort),
               "groups": len(mapping) if mapping else None, "metric_cache_reads": len(tokens),
               "binding_sha256": hashlib.sha256(binding).hexdigest(), "tokens_sha256": digest(output / "tokens.npy"),
               "hard_mapping_sha256": hashlib.sha256(map_data).hexdigest() if map_data else None,
               "source_sha256": digest(Path(__file__)), "singleton_verified_scenes": len(verify),
               "dependency_files_sha256": {str(path): digest(path) for path in (
                   Path(__file__).with_name("score_candidates.py"), Path(native.__file__),
                   native.PDM_WRAPPER / "score.py", native.PDM_WRAPPER / "aggregate.py")},
               "singleton_max_error_by_metric": dict(zip(columns, parity.tolist())) if parity is not None else None,
               "worker_seconds": dict(zip(("load", "score", "singleton_verification"), elapsed.tolist())),
               "elapsed_s": monotonic() - begin}
    write_bytes(output / "complete.json", encode(receipt))
    print(json.dumps(receipt, indent=2, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, choices=native.VERSION)
    parser.add_argument("--split", required=True, choices=native.COUNT)
    parser.add_argument("--predictions", required=True, action="append", help="Repeat NAME=FILE for each model")
    parser.add_argument("--panel", type=Path, help="Optional frozen TUNE token panel")
    parser.add_argument("--smoke", action="store_true", help="Allow a partial diagnostic cohort")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--verify-scenes", type=int, default=2)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if (args.protocol == "navhard") != (args.split == "NAVHARD"):
        parser.error("Use navhard with the NAVHARD split")
    if args.panel and args.split != "TUNE":
        parser.error("Explicit panels are for TUNE development")
    if not 1 <= args.workers <= len(os.sched_getaffinity(0)) or args.verify_scenes < 0:
        parser.error("Unexpected workers or verification count")
    evaluate(args)


if __name__ == "__main__":
    main()
