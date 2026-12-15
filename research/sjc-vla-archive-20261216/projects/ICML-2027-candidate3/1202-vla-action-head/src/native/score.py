"""Score NAVSIM predictions and training-only candidate banks with the pinned evaluator."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import errno
from hashlib import sha256
from io import BytesIO
import json
import lzma
import multiprocessing
import os
from pathlib import Path
import pickle
import re
import sys
from time import monotonic, sleep
from uuid import uuid4


for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
sys.dont_write_bytecode = True

import numpy as np

from banks import SUPRIM_METRICS


TASK = Path(__file__).resolve().parents[2]
WORKSPACE = TASK.parents[1]
V1 = WORKSPACE / "ReCogDrive/1015-query_fp32_baseline"
V2 = WORKSPACE / "ReCogDrive/1102-navsim_v2_epdms_evaluation"
NAVSIM_V2 = V2 / "vendor/navsim_v2"
FAST_EC = V2 / "frozen_code/r035"
NUPLAN_V2 = Path("/mnt/yehr_workspace/DrivoR/nuplan-devkit")
DEPS = WORKSPACE / "Alpamayo/1121-first-baselines/work"
COUNTS = {"TRAIN": 85813, "TUNE": 17475, "TEST": 12146, "NAVHARD": 5912}
V1_FIELDS = ("no_at_fault_collisions", "drivable_area_compliance", "ego_progress",
             "time_to_collision_within_bound", "comfort", "driving_direction_compliance", "score")
V2_FIELDS = (*SUPRIM_METRICS, "two_frame_extended_comfort", "score")
IO_ERRORS = {errno.ESTALE, errno.EIO, errno.EAGAIN, errno.ETIMEDOUT}


def retry(operation):
    for attempt in range(6):
        try:
            return operation()
        except OSError as error:
            if error.errno not in IO_ERRORS or attempt == 5:
                raise
            sleep(0.1 * 2 ** attempt)


def read(path):
    return json.loads(retry(path.read_bytes))


class MetricCacheUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if np.__version__.startswith("1.") and module.startswith("numpy._core"):
            module = module.replace("numpy._core", "numpy.core", 1)
        return super().find_class(module, name)


def load_cache(path):
    return MetricCacheUnpickler(BytesIO(lzma.decompress(retry(path.read_bytes)))).load()


def digest(path):
    with path.open("rb") as stream:
        result = sha256()
        while block := stream.read(8 << 20):
            result.update(block)
        return result.hexdigest()


def atomic(path, data):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        retry(lambda: temporary.write_bytes(data))
        retry(lambda: os.replace(temporary, path))
    finally:
        retry(lambda: temporary.unlink(missing_ok=True))


def dump(path, value):
    atomic(path, (json.dumps(value, allow_nan=False, indent=2, sort_keys=True) + "\n").encode())


def population(split, version, cache_root=None):
    if split == "NAVHARD":
        manifest = V2 / "resources/NAVHARD_CASES.json"
        data = read(manifest)
        rows = data["cases"]
        mapping = {(a, b): [tuple(pair) for pair in pairs] for a, b, pairs in data["mapping"]}
        map_tokens = [token for group, pairs in mapping.items() for pair in (group, *pairs) for token in pair]
        if len(mapping) != 225 or len(map_tokens) != len(set(map_tokens)):
            raise ValueError("NAVHARD mapping has inconsistent group membership")
    else:
        manifest = V2 / "resources/DATA.json"
        data = read(manifest)
        rows = [data["rows"][i] for i in data["indices"][split]]
        mapping = None
    cases = {}
    for row in rows:
        token, log = row["token"], row["log_name"]
        if version == "v1.1" and cache_root is None:
            path = Path(row["metric_cache"])
        else:
            default = "metric_cache_navhard_v2" if split == "NAVHARD" else "metric_cache_v2"
            path = (cache_root or V2 / default) / log / "unknown" / token / "metric_cache.pkl"
        cases[token] = (log, path)
    if len(cases) != len(rows) or len(cases) != COUNTS[split]:
        raise ValueError(f"Unexpected official {split} membership")
    if mapping is not None and set(map_tokens) != set(cases):
        raise ValueError("NAVHARD raw observations disagree with the aggregation mapping")
    return cases, mapping, manifest


def load_predictions(path, interval, oracle):
    with np.load(path, allow_pickle=False) as data:
        tokens = data["token"]
        poses = data["poses"]
        if "interval" in data.files and not np.isclose(float(data["interval"]), interval, atol=1e-8, rtol=0):
            raise ValueError("Prediction sampling metadata disagrees with --interval")
        if "coordinate_system" in data.files and str(data["coordinate_system"]) != "ego_relative_x_y_heading":
            raise ValueError("Expected physical poses relative to the current ego rear axle")
    if tokens.ndim != 1 or tokens.dtype.kind != "U" or not tokens.size:
        raise ValueError("token must be a nonempty 1D Unicode array")
    tokens = tokens.tolist()
    if len(tokens) != len(set(tokens)) or not all(re.fullmatch(r"[0-9a-f]{16,17}", token) for token in tokens):
        raise ValueError("Predictions must contain unique original or synthetic NAVSIM hexadecimal tokens")
    if poses.ndim == 3:
        poses = poses[:, None]
    if (poses.ndim != 4 or poses.shape[0] != len(tokens) or poses.shape[1] < 1
            or poses.shape[-2:] != (round(4 / interval), 3) or poses.dtype.kind != "f"
            or not np.isfinite(poses).all()):
        raise ValueError("Invalid poses. Use float [N,T,3] or [N,K,T,3] at the declared interval")
    if not oracle and poses.shape[1] != 1:
        raise ValueError("Evaluation expects one model-selected trajectory per token")
    return tokens, poses


def initialize(version, split, interval, runtime_dir):
    global sampling, trajectory_sampling, simulator, scorer, traffic
    if version == "v1.1":
        paths = [V1 / "runtime", V1 / "runtime/nuplan-devkit"]
    else:
        paths = [NAVSIM_V2, NUPLAN_V2]
    sys.path[:0] = [str(DEPS / "navsim/deps"), str(DEPS / "hugsim/runtime/deps"), *map(str, paths)]
    runtime_dir.mkdir(parents=True, exist_ok=True)
    for variable in ("MPLCONFIGDIR", "XDG_CACHE_HOME", "NUMBA_CACHE_DIR", "TMPDIR"):
        os.environ[variable] = str(runtime_dir)
    os.environ.update(NUPLAN_MAPS_ROOT="/mnt/data/navsim/maps", NUPLAN_MAP_VERSION="nuplan-maps-v1.0",
                      NAVSIM_EXP_ROOT=str(runtime_dir), NAVSIM_DEVKIT_ROOT=str(paths[0]),
                      OPENSCENE_DATA_ROOT="/mnt/data/navsim")
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator

    traffic = None
    if version == "v1.1":
        configuration = read(V1 / "inputs/binding.json")["metric"]
        sampling = TrajectorySampling(**configuration["proposal_sampling"])
        scorer_config = configuration["scorer"]
    else:
        from omegaconf import OmegaConf
        from navsim.traffic_agents_policies.log_replay_traffic_agents import LogReplayTrafficAgents

        sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
        configuration = NAVSIM_V2 / "navsim/planning/script/config"
        scorer_config = OmegaConf.to_container(OmegaConf.load(configuration / "pdm_scoring/scorer/pdm_scorer.yaml").config)
        scorer_config = {k: v for k, v in scorer_config.items() if not k.startswith("_")}
        traffic = LogReplayTrafficAgents(sampling)
        if split == "NAVHARD":
            from hydra.utils import instantiate

            policy = OmegaConf.load(configuration / "common/traffic_agents_policy/navsim_IDM_traffic_agents.yaml")
            traffic = instantiate(policy.reactive, sampling)
    trajectory_sampling = TrajectorySampling(num_poses=round(4 / interval), interval_length=interval)
    simulator = PDMSimulator(sampling)
    scorer = PDMScorer(sampling, PDMScorerConfig(**scorer_config))


def score_token(job):
    token, (log, path), plans, version, split, reference_audit, verify_reference = job
    cache = load_cache(path)
    verify_cache_identity(cache, version, log, token)
    if reference_audit:
        from reference import audit

        return [dict(row, token=token, log_name=log, candidate_id=i, valid=True) for i, row in enumerate(
            audit(cache, plans, version, sampling, trajectory_sampling, simulator, scorer, traffic, verify_reference)
        )]
    return [dict(score_plan(cache, poses, version, split, log, token), candidate_id=i)
            for i, poses in enumerate(plans)]


def verify_cache_identity(cache, version, log, token):
    if version == "v2.2" and (cache.log_name != log or getattr(cache, "token", token) != token):
        raise ValueError(f"Cache identity mismatch at {token}")


def score_plan(cache, poses, version, split, log, token, proposal_grid=None):
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score

    grid = trajectory_sampling if proposal_grid is None else proposal_grid
    trajectory = Trajectory(np.asarray(poses, dtype=np.float64), grid)
    if version == "v1.1":
        result = pdm_score(cache, trajectory, sampling, simulator, scorer)
        row = {name: float(getattr(result, name)) for name in V1_FIELDS}
        value = row["score"]
    else:
        result, states = pdm_score(cache, trajectory, sampling, simulator, scorer, traffic)
        row = result.iloc[0].to_dict()
        value = row["pdm_score"]
        if not np.isfinite(states).all():
            raise ValueError(f"Invalid simulated states at {token}")
        row.update(log_name=log, start_time=cache.timepoint.time_s, frame_type=cache.scene_type,
                   ego_simulated_states=states)
        if split == "NAVHARD":
            from nuplan.common.actor_state.state_representation import StateSE2
            from nuplan.common.geometry.convert import relative_to_absolute_poses

            start = cache.ego_state.rear_axle
            end, = relative_to_absolute_poses(start, [StateSE2(*poses[-1])])
            row.update(endpoint_x=end.x, endpoint_y=end.y, start_point_x=start.x, start_point_y=start.y)
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Invalid per-candidate score at {token}")
    return dict(row, token=token, valid=True)


def summary_frame(records, version, split, mapping, oracle, reference_audit, fast_ec=False):
    import pandas as pd

    frame = pd.DataFrame.from_records(records)
    extra = {}
    if reference_audit:
        valid = frame.independent_score.notna()
        values = frame["singleton_score"]
        if not values.between(0, 1).all():
            raise ValueError("Invalid reconstructed singleton score")
        return frame, {"oracle_mean": float(frame.groupby("token").singleton_score.max().mean()),
                       "candidate_zero_mean": float(values.loc[frame.candidate_id == 0].mean()),
                       "independent_calls": int(valid.sum()),
                       "max_score_error": float((values[valid] - frame.independent_score[valid]).abs().max())
                       if valid.any() else None}
    if oracle:
        fields = V1_FIELDS
        if version == "v2.2":
            from navsim.planning.script.run_pdm_score_one_stage import compute_final_scores

            frame["two_frame_extended_comfort"] = np.nan
            frame = compute_final_scores(frame.rename(columns={"pdm_score": "pdm_score_pre_human_filter"}))
            fields = (*SUPRIM_METRICS, "pdm_score_pre_human_filter", "score")
        key = "score"
        extra = {"oracle_mean": float(frame.groupby("token")[key].max().mean()),
                 "candidate_zero_mean": float(frame.loc[frame.candidate_id == 0, key].mean())}
    elif version == "v1.1":
        fields = V1_FIELDS
        extra = {"score": float(frame["score"].mean())}
    elif split == "NAVHARD":
        from navsim.planning.script.run_pdm_score import (
            calculate_individual_mapping_scores, compute_final_scores, create_scene_aggregators,
        )

        fields = V2_FIELDS
        frame = compute_final_scores(create_scene_aggregators(mapping, frame, sampling))
        if frame["weight"].isna().any() or (frame["weight"] < 0).any():
            raise ValueError("Invalid NAVHARD aggregation weights")
        total, stage_one, stage_two = calculate_individual_mapping_scores(frame[["token", "weight", *fields]], mapping)
        extra = {"score": float(total["score"]), "stage_one": float(stage_one["score"]),
                 "stage_two": float(stage_two["score"]), "mapping_groups": len(mapping),
                 "weighted_metrics": {name: float(total[name]) if pd.notna(total[name]) else None for name in fields}}
    else:
        from navsim.planning.script.run_pdm_score_one_stage import (
            compute_final_scores, create_scene_aggregators, infer_start_adjacent_mapping,
        )

        fields = V2_FIELDS
        adjacent = infer_start_adjacent_mapping(frame)
        if adjacent and fast_ec:
            if str(FAST_EC) not in sys.path:
                sys.path.insert(0, str(FAST_EC))
            from nv2_fast_ec import aggregate

            frame = aggregate(adjacent, frame, sampling)
        elif adjacent:
            frame = create_scene_aggregators(adjacent, frame, sampling)
        else:
            frame["two_frame_extended_comfort"] = np.nan
        frame = compute_final_scores(frame)
        extra = {"score": float(frame["score"].mean()), "adjacent_pairs": len(adjacent)}
    if not frame[fields[-1]].between(0, 1).all():
        raise ValueError("Invalid final score")
    kept = ["token", "candidate_id", "valid"] + [name for name in ("log_name", "start_time", "weight") if name in frame]
    means = {name: float(frame[name].mean()) if frame[name].notna().any() else None for name in fields}
    return frame[kept + list(fields)], dict(extra, metrics=means,
                                            metric_counts={name: int(frame[name].notna().sum()) for name in fields})


def main(args):
    if args.reference_audit:
        args.oracle = True
    if args.version == "v1.1" and args.split == "NAVHARD":
        raise ValueError("NAVHARD requires the official v2.2 reactive two-stage protocol")
    if args.oracle and args.split != "TRAIN":
        raise ValueError("Counterfactual oracle labels are restricted to TRAIN")
    if not 0 <= args.shard < args.shards or args.workers < 1 or args.verify_reference < 0:
        raise ValueError("Invalid sharding or worker count")
    if args.output.resolve().is_relative_to(TASK / "evidence/native") is False:
        raise ValueError("Write scores under task-local evidence/native")
    tokens, poses = load_predictions(args.predictions, args.interval, args.oracle)
    cases, mapping, manifest = population(args.split, args.version, args.cache_root)
    observed = set(tokens)
    if observed - cases.keys():
        raise ValueError(f"{len(observed - cases.keys())} prediction tokens outside {args.split}")
    if not args.oracle and not args.smoke and observed != cases.keys():
        raise ValueError("Formal evaluation requires full split coverage")
    if mapping is not None and args.smoke:
        mapping = {group: pairs for group, pairs in mapping.items() if set(group) <= observed}
        mapped = {token for group, pairs in mapping.items() for pair in (group, *pairs) for token in pair}
        if not mapping or mapped != observed:
            raise ValueError("NAVHARD smoke must contain complete official groups")
    identity = {"predictions_sha256": digest(args.predictions), "manifest_sha256": digest(manifest),
                "scorer_entry_sha256": digest(Path(__file__)), "split": args.split, "version": args.version,
                "cache_root": str(args.cache_root.resolve()) if args.cache_root else None,
                "interval": args.interval, "oracle": args.oracle, "smoke": args.smoke, "shards": args.shards,
                "reference_audit": args.reference_audit, "verify_reference": args.verify_reference,
                "reference_source_sha256": digest(Path(__file__).with_name("reference.py")) if args.reference_audit else None}
    args.output.mkdir(parents=True, exist_ok=True)
    env = (args.version, args.split, args.interval, TASK / "cache/native/runtime")
    prefix = f"shard-{args.shard:04d}"
    receipt_path = args.output / f"{prefix}.json"
    score_initialized = False
    if not args.merge and receipt_path.is_file():
        if read(receipt_path)["identity"] != identity:
            raise ValueError(f"Existing shard belongs to another run: {receipt_path}")
        if args.shards != 1:
            payload = retry((args.output / f"{prefix}.pkl").read_bytes)
            if sha256(payload).hexdigest() != read(receipt_path)["sha256"]:
                raise ValueError(f"Existing shard payload disagrees with receipt: {receipt_path}")
            return
    elif not args.merge:
        started = monotonic()
        indices = range(args.shard, len(tokens), args.shards)
        if not indices:
            raise ValueError("Shard contains zero predictions")
        jobs = ((tokens[i], cases[tokens[i]], poses[i], args.version, args.split, args.reference_audit,
                 args.verify_reference) for i in indices)
        rows = []
        initialize(*env)
        score_initialized = True
        if args.workers == 1:
            for job in jobs:
                rows.extend(score_token(job))
        else:
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                                     initializer=initialize, initargs=env) as pool:
                for i, result in enumerate(pool.map(score_token, jobs, chunksize=2), 1):
                    rows.extend(result)
                    if i % 100 == 0:
                        print(f"{i}/{len(indices)} tokens scored", flush=True)
        payload = pickle.dumps(rows, protocol=pickle.HIGHEST_PROTOCOL)
        atomic(args.output / f"{prefix}.pkl", payload)
        dump(receipt_path, {"identity": identity, "sha256": sha256(payload).hexdigest(),
                            "predictions": len(rows), "elapsed_seconds": monotonic() - started})
        if args.shards != 1:
            return
    if not score_initialized:
        initialize(*env)
    rows = []
    for i in range(args.shards):
        prefix = f"shard-{i:04d}"
        receipt = read(args.output / f"{prefix}.json")
        payload = retry((args.output / f"{prefix}.pkl").read_bytes)
        if receipt["identity"] != identity or receipt["sha256"] != sha256(payload).hexdigest():
            raise ValueError(f"Invalid shard receipt {prefix}")
        shard = pickle.loads(payload)
        expected = [(token, k) for token in tokens[i::args.shards] for k in range(poses.shape[1])]
        if [(row["token"], row["candidate_id"]) for row in shard] != expected:
            raise ValueError(f"Wrong token/candidate coverage at {prefix}")
        rows.extend(shard)
    result, summary = summary_frame(rows, args.version, args.split, mapping, args.oracle, args.reference_audit)
    atomic(args.output / "scores.csv", result.sort_values(["token", "candidate_id"]).to_csv(index=False).encode())
    dump(args.output / "summary.json", dict(summary, **identity, tokens=len(tokens),
                                            candidates_per_token=poses.shape[1], units="fraction"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--version", choices=("v1.1", "v2.2"), required=True)
    parser.add_argument("--split", choices=tuple(COUNTS), required=True)
    parser.add_argument("--interval", type=float, choices=(0.1, 0.5), default=0.5)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--reference-audit", action="store_true", help="Train-only pooled and reconstructed singleton progress")
    parser.add_argument("--verify-reference", type=int, default=2, help="Independent singleton native calls per token")
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args())
