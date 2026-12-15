"""Score IL on its own native geometry under native and frozen retiming clocks."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import gzip
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
from time import monotonic
from uuid import uuid4
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
ORIGINAL = ROOT.parent / "1202-factorial-policy"
REPLICATION = ORIGINAL / "delivery/replication"
HELPER = WORKSPACE / "Alpamayo/1121-first-baselines/code/navsim_r2"
V2RUN = WORKSPACE / "ReCogDrive/1102-navsim_v2_epdms_evaluation"
VENDOR = V2RUN / "vendor/navsim_v2"
FAST_EC = V2RUN / "frozen_code/r035"
CACHE = V2RUN / "metric_cache_v2"
SOURCE_FILES = {"qwen": "qwen-navtest-pairs", "recog_camera": "recog-camera-navtest-pairs"}
N_SCENES = 12146
N_PAIRS = 10040
SMOKE_LOG = "2021.05.25.17.54.41_veh-35_04967_05098"
ARMS = ("native", "measured_speed_cubic", "free_clock", "retime")
METHODS = [(model, arm) for model in SOURCE_FILES for arm in ARMS]
MOTION = ("tracker_mean_long_velocity", "tracker_distance", "tracker_p95_abs_long_jerk",
          "tracker_rms_long_jerk", "tracker_mean_speed")
COORDINATES = ("log_name", "start_time", "frame_type")

sys.path[:0] = [str(REPLICATION), str(HELPER), str(FAST_EC)]
from clock_policy import clock_bank
from comparators import controls
from single_head import refit_clock
from aggregate import V2_FIELDS
from score import runtime, score_case, scoring
from contract import retry


def encode(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def atomic(path, data):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        retry(lambda: temporary.write_bytes(data))
        retry(lambda: os.replace(temporary, path))
    finally:
        retry(lambda: temporary.unlink(missing_ok=True))


def digest(path):
    return sha256(retry(path.read_bytes)).hexdigest()


def initialize(cache_dir):
    global settings, S, official_mapping, official_ec, fast_ec, final_scores
    runtime(2)
    os.environ["NAVSIM_EXP_ROOT"] = str(cache_dir)
    from navsim.planning.script.run_pdm_score_one_stage import compute_final_scores, create_scene_aggregators, infer_start_adjacent_mapping
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex
    from nv2_fast_ec import aggregate
    settings = scoring(2)
    S = StateIndex
    official_mapping = infer_start_adjacent_mapping
    official_ec = create_scene_aggregators
    fast_ec = aggregate
    final_scores = compute_final_scores


def input_data():
    global token, log, velocity, plans
    hashes = {}
    plans = {}
    token, log = None, None
    for model, stem in SOURCE_FILES.items():
        archive = REPLICATION / f"{stem}.npz"
        metadata = REPLICATION / f"{stem}.json"
        hashes[str(archive)] = digest(archive)
        if hashes[str(archive)] != json.loads(metadata.read_bytes())["filesha256"]:
            raise ValueError(f"Trajectory archive digest mismatch at {archive}")
        with np.load(archive, allow_pickle=False) as source:
            if token is None:
                token, log = source["token"], source["log"]
            if not (np.array_equal(token, source["token"]) and np.array_equal(log, source["log"])):
                raise ValueError(f"Trajectory archive membership mismatch at {archive}")
            plans[model] = np.asarray(source["supervised"][:, :8], dtype=np.float64)
        if plans[model].shape != (N_SCENES, 8, 3) or not np.isfinite(plans[model]).all():
            raise ValueError(f"Invalid IL poses in {archive}")
    if len(token) != N_SCENES or len(set(token)) != N_SCENES:
        raise ValueError("Expected 12,146 unique NAVTEST inputs")
    speed_archive = REPLICATION / "qwen-navtest-velocity.npz"
    hashes[str(speed_archive)] = digest(speed_archive)
    with np.load(speed_archive, allow_pickle=False) as source:
        if not np.array_equal(token, source["token"]):
            raise ValueError("Observed speeds and pose rows use differing anchors")
        velocity = source["velocity"].astype(np.float64)
    if velocity.shape != (N_SCENES, 2) or not np.isfinite(velocity).all():
        raise ValueError("Invalid observed velocity archive")
    return hashes


def candidates(plan, observed):
    return (plan, refit_clock(plan, observed), clock_bank(plan, plan, observed)["free_clock"], controls(plan)["retime"])


def motion_metrics(states):
    if states.shape[0] != 41 or not np.isfinite(states).all():
        raise ValueError("Expected 41 finite simulated states for t=0…4s")
    longitudinal = states[1:, S.VELOCITY_X]
    lateral = states[1:, S.VELOCITY_Y]
    jerk = np.diff(states[1:, S.ACCELERATION_X]) / 0.1
    return (longitudinal.mean(), np.linalg.norm(np.diff(states[:, :2], axis=0), axis=1).sum(),
            np.quantile(np.abs(jerk), .95), np.sqrt(np.mean(jerk**2)), np.hypot(longitudinal, lateral).mean())


def score_segment(log_name, indices, target, run_sha, smoke):
    receipt = target.with_suffix(".json")
    if receipt.exists():
        meta = json.loads(retry(receipt.read_bytes))
        if meta["protocol_sha256"] != run_sha or meta["sha256"] != digest(target):
            raise ValueError(f"Invalid segment checkpoint {target}")
        return meta
    began = monotonic()
    rows = {key: [] for key in METHODS}
    max_endpoint_xy = {m: dict.fromkeys(ARMS, 0.) for m in SOURCE_FILES}
    max_endpoint_heading = {m: dict.fromkeys(ARMS, 0.) for m in SOURCE_FILES}
    largest_endpoint_heading_case = {m: dict.fromkeys(ARMS) for m in SOURCE_FILES}
    heading_changed_count = {m: dict.fromkeys(ARMS, 0) for m in SOURCE_FILES}
    n_clamped = dict.fromkeys(SOURCE_FILES, 0)
    calls = 0
    for i in indices:
        tok = str(token[i])
        all_plans = []
        for model, trajectory in plans.items():
            native = trajectory[i]
            bank = candidates(native, velocity[i])
            distance = np.linalg.norm(np.diff(np.vstack([np.zeros(2), native[:, :2]]), axis=0), axis=1).sum()
            n_clamped[model] += int(4 * np.linalg.norm(velocity[i]) / 3 > distance)
            for arm, poses in zip(ARMS, bank, strict=True):
                delta = poses[-1] - native[-1]
                xy = float(np.linalg.norm(delta[:2]))
                heading = float(abs(np.arctan2(np.sin(delta[2]), np.cos(delta[2]))))
                max_endpoint_xy[model][arm] = max(max_endpoint_xy[model][arm], xy)
                if heading > max_endpoint_heading[model][arm]:
                    max_endpoint_heading[model][arm] = heading
                    largest_endpoint_heading_case[model][arm] = tok
                heading_changed_count[model][arm] += int(heading > 1e-8)
            all_plans.extend(bank)
        # Reuse identical requests only; each unique trajectory has its own official pdm_score call.
        unique = {np.ascontiguousarray(poses).tobytes(): poses for poses in all_plans}
        result = score_case(2, {"token": tok, "log_name": log_name},
                            {"token": tok, "candidate_count": 1, "model": "il_retiming",
                             "seeds": unique.keys(), "plans": unique.values()}, settings)
        calls += len(result)
        lookup = {}
        for row in result:
            key = row.pop("seed")
            if row["log_name"] != log_name:
                raise ValueError(f"Cache log disagrees with archived trajectory for {tok}")
            row.update(zip(MOTION, motion_metrics(row["ego_simulated_states"]), strict=True))
            lookup[key] = row
        for key, poses in zip(METHODS, all_plans, strict=True):
            rows[key].append(lookup[np.ascontiguousarray(poses).tobytes()])
    blocks = []
    mapping = None
    for (model, arm), records in rows.items():
        raw = pd.DataFrame.from_records(records)
        if mapping is None:
            mapping = official_mapping(raw)
            metadata = raw[list(COORDINATES)]
        elif not metadata.equals(raw[list(COORDINATES)]):
            raise ValueError("Cross-arm adjacency metadata changed")
        final = final_scores(fast_ec(mapping, raw, settings[0]))
        if smoke:
            reference = final_scores(official_ec(mapping, raw.copy(), settings[0]))
            fields = ["score", *V2_FIELDS]
            if not np.array_equal(final[fields].to_numpy(), reference[fields].to_numpy(), equal_nan=True):
                raise ValueError(f"Batch aggregation differs from official EC for {model}/{arm}")
        if not final["score"].between(0, 1).all() or final["two_frame_extended_comfort"].notna().sum() != len(mapping):
            raise ValueError(f"Invalid official results for {model}/{arm}")
        keep = ["token", "log_name", "start_time", "score", "pdm_score", *V2_FIELDS, *MOTION]
        blocks.append(final[keep].assign(model=model, arm=arm, previous_token=final["token"].map(mapping)))
    table = pd.concat(blocks, ignore_index=True)
    if len(table) != len(indices) * len(METHODS) or table.duplicated(["model", "arm", "token"]).any():
        raise ValueError(f"Incorrect score coverage for {log_name}")
    if max(x for arms in max_endpoint_xy.values() for x in arms.values()) > 1e-8:
        raise ValueError(f"IL knot endpoint changed in {log_name}")
    data = gzip.compress(table.to_csv(index=False).encode(), compresslevel=2, mtime=0)
    atomic(target, data)
    meta = dict(log_name=log_name, protocol_sha256=run_sha, sha256=sha256(data).hexdigest(),
                scenarios=len(indices), pairs=len(mapping), singleton_calls=calls, seconds=monotonic() - began,
                n_speed_clamped=n_clamped, max_endpoint_xy_m=max_endpoint_xy, max_endpoint_heading_rad=max_endpoint_heading,
                largest_endpoint_heading_case=largest_endpoint_heading_case, heading_changed_count=heading_changed_count)
    atomic(receipt, encode(meta))
    return meta


def run(args):
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "results"):
        raise ValueError("Results must stay in the task package")
    if not 1 <= args.workers <= len(os.sched_getaffinity(0)):
        raise ValueError("Worker count exceeds assigned CPU availability")
    for name in ("segments", "cache"):
        (output / name).mkdir(parents=True, exist_ok=True)
    cache = output / "cache"
    for name in ("XDG_CACHE_HOME", "NUMBA_CACHE_DIR", "MPLCONFIGDIR", "TMPDIR"):
        path = cache / name.lower()
        path.mkdir(exist_ok=True)
        os.environ[name] = str(path)
    sources = input_data()
    method_paths = [Path(__file__), *(REPLICATION / f for f in ("operators.py", "single_head.py", "clock_policy.py", "comparators.py")),
                    *(HELPER / f for f in ("score.py", "aggregate.py", "contract.py")),
                    FAST_EC / "nv2_fast_ec.py", FAST_EC / "nv2_common.py",
                    VENDOR / "navsim/planning/script/run_pdm_score_one_stage.py",
                    VENDOR / "navsim/planning/script/config/pdm_scoring/scorer/pdm_scorer.yaml",
                    VENDOR / "navsim/evaluate/pdm_score.py",
                    VENDOR / "navsim/planning/simulation/planner/pdm_planner/scoring/pdm_comfort_metrics.py"]
    sources.update({str(p): digest(p) for p in method_paths})
    groups = {name: np.flatnonzero(log == name) for name in sorted(set(log)) if not args.smoke or name == SMOKE_LOG}
    expected = (8, 7) if args.smoke else (N_SCENES, N_PAIRS)
    if sum(len(x) for x in groups.values()) != expected[0]:
        raise ValueError("Unexpected population")
    head = (VENDOR / ".git/HEAD").read_text().strip()
    commit = (VENDOR / ".git" / head.removeprefix("ref: ")).read_text().strip() if head.startswith("ref: ") else head
    if commit != "359c7f72304bfa8273e754224a213d3751bd2340":
        raise ValueError(f"Unexpected NAVSIM v2.2 commit {commit}")
    protocol = dict(split="NAVTEST", navsim="v2.2", vendor_commit=commit,
                    cache_root=str(CACHE), files_sha256=sources, arms=METHODS, smoke=args.smoke,
                    logs=list(groups), expected_scenarios=expected[0], expected_pairs_per_arm=expected[1])
    protocol_bytes = encode(protocol)
    run_sha = sha256(protocol_bytes).hexdigest()
    scores = output / "protocol.json"
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if scores.exists() and scores.read_bytes() != protocol_bytes:
            raise ValueError(f"Existing output protocol changed at {scores}")
        atomic(scores, protocol_bytes)
        start = monotonic()
        records = []
        print(f"Starting {len(groups)} complete segments, {expected[0]} anchors, {args.workers} CPU workers", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(cache,),
                                 mp_context=multiprocessing.get_context("fork")) as executor:
            jobs = [executor.submit(score_segment, name, indices, output / "segments" / f"{name}.csv.gz", run_sha, args.smoke)
                    for name, indices in sorted(groups.items(), key=lambda item: len(item[1]), reverse=True)]
            next_update = 0
            for job in as_completed(jobs):
                records.append(job.result())
                done = sum(row["scenarios"] for row in records)
                elapsed = monotonic() - start
                if elapsed >= next_update or done == expected[0]:
                    progress = dict(segments=len(records), scenarios=done, total=expected[0], elapsed_s=elapsed)
                    print(json.dumps(progress), flush=True)
                    atomic(output / "progress.json", encode(progress))
                    next_update = elapsed + 10
        pairs = sum(row["pairs"] for row in records)
        if (done, pairs) != expected:
            raise ValueError(f"Expected coverage {expected}, got {(done, pairs)}")
        atomic(output / "score-complete.json", encode(dict(status="scored", protocol_sha256=run_sha, scenarios=done,
               pair_count_per_arm=pairs, elapsed_s=monotonic() - start, records=sorted(records, key=lambda row: row["log_name"]))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
