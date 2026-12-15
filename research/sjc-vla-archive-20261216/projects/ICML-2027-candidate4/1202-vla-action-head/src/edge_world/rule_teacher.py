"""Read genuine PDM-Closed TRAIN plans from the model-independent NAVSIM v2 cache."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import lzma
import multiprocessing
from pathlib import Path
import pickle
import sys
from time import monotonic

import numpy as np

TASK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TASK / "src"))
import score_navsim
from score_pack import read


def initialize():
    score_navsim.runtime(Path("edge-pdm-closed-source"), 2, False)


def extract(row):
    from nuplan.common.actor_state.state_representation import TimePoint
    from nuplan.planning.training.preprocessing.features.trajectory_utils import convert_absolute_to_relative_poses
    tok, cache_path, log = row
    cache = pickle.loads(lzma.decompress(read(Path(cache_path))))
    if cache.log_name != log or cache.human_trajectory is None:
        raise ValueError(f"Expected the original TRAIN driving scene for {tok}")
    anchor = cache.ego_state.rear_axle
    start = cache.ego_state.time_point.time_us
    times = [TimePoint(start + i * 500000) for i in range(1, 9)]
    plan = cache.trajectory
    if plan.start_time.time_us > start or plan.end_time.time_us < times[-1].time_us:
        raise ValueError(f"The stored PDM-Closed reference does not cover four seconds for {tok}")
    poses = [s.rear_axle for s in plan.get_state_at_times(times)]
    result = convert_absolute_to_relative_poses(anchor, poses)
    angle = anchor.heading
    delta = np.asarray([[p.x - anchor.x, p.y - anchor.y] for p in poses])
    xy = delta @ np.asarray([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    yaw = np.asarray([p.heading - angle for p in poses])
    checked = np.column_stack((xy, np.arctan2(np.sin(yaw), np.cos(yaw))))
    error = float(np.max(np.abs(checked - result)))
    if result.shape != (8, 3) or not np.isfinite(result).all() or error > 2e-5:
        raise ValueError(f"Inconsistent ego-frame PDM-Closed command {tok}: {error}")
    return tok, result, error, float((plan.end_time.time_us - start) / 1e6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", choices=["smoke", "fit", "full-fit"])
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    source = TASK / "runtime/edge-teacher-source" / args.cohort / "trajectories.npz"
    with np.load(source) as z:
        tokens = z["tokens"]
        demonstration = z["poses"][:, 0]
    world = score_navsim.load_cohort(score_navsim.BINDING.read_bytes(), "TRAIN")
    if any(t not in world for t in tokens):
        raise ValueError("PDM labels are limited to the source TRAIN roster")
    rows = [(str(t), world[t]["cache_v2"], world[t]["log_name"]) for t in tokens]
    output = TASK / "runtime/edge-world-teacher/pdm" / args.cohort
    output.mkdir(parents=True, exist_ok=True)
    initialize()
    started = monotonic()
    if args.workers == 1:
        result = list(map(extract, rows))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
            result = list(pool.map(extract, rows, chunksize=8))
    keys, plans, error, horizons = zip(*result, strict=True)
    plans = np.stack(plans)
    if not np.array_equal(keys, tokens):
        raise ValueError("PDM source order changed")
    source_file = output / "plans.npz"
    np.savez(source_file, tokens=tokens, poses=plans.astype(np.float32))
    distance = np.linalg.norm(plans[..., :2] - demonstration[..., :2], axis=-1).mean(1)
    receipt = {"status": "PDM_CLOSED_PRIVILEGED_TRAIN_SOURCE", "cohort": args.cohort, "scenes": len(keys),
               "xy_ade_to_logged_median": float(np.median(distance)), "xy_ade_to_logged_mean": float(distance.mean()),
               "ego_frame_max_abs_error": max(error), "horizon_s_range": [min(horizons), max(horizons)],
               "seconds": monotonic() - started, "output_sha256": hashlib.sha256(source_file.read_bytes()).hexdigest(),
               "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (output / "complete.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt)


if __name__ == "__main__":
    main()
