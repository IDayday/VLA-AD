"""Trace first TTC risks with the frozen NAVSIM v1 scorer and TRAIN cache."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache
import inspect
import lzma
import math
import pickle
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from PIL import Image

from base import SEEDS, WORK3, case, read, write
from scoring import Scoring


TTC_KEY = "time_to_collision_within_bound"
TTC_UPDATE = "self._ttc_time_idcs[proposal_idx] = min(time_idx, self._ttc_time_idcs[proposal_idx])"
OUTPUT = WORK3 / "ttc"
SCHEMA_VERSION = 1
CAMERAS = ("CAM_F0", "CAM_L0", "CAM_R0")


def rotation(heading):
    c, s = np.cos(heading), np.sin(heading)
    return np.array([[c, -s], [s, c]])


def coordinates(point):
    return [round(float(value), 4) for value in point]


class TTCRecorder:
    """Record inputs at the actual qualifying branch, with no replacement TTC calculation."""

    def __init__(self, scorer):
        self.scorer = scorer
        self.calculate = scorer._calculate_ttc
        self.code = self.calculate.__func__.__code__
        lines, start = inspect.getsourcelines(self.calculate)
        update_lines = [start + i for i, line in enumerate(lines) if line.strip() == TTC_UPDATE]
        if len(update_lines) != 1:
            raise RuntimeError("The frozen TTC implementation has changed")
        self.update_line, = update_lines
        self.interval = scorer.proposal_sampling.interval_length
        self.events = []

    def dispatch(self, frame, event, arg):
        if frame.f_code is self.code:
            return self.record
        return None

    def record(self, frame, event, arg):
        if event != "line" or frame.f_lineno != self.update_line:
            return self.record
        values = frame.f_locals
        if values["proposal_idx"] != 1:
            return self.record
        step = int(values["time_idx"])
        if self.events and step != self.events[0]["proposal_step"]:
            return self.record
        projected = int(values["current_time_idx"])
        ego = values["ego_rear_axle"]
        track = values["track_state"]
        relative = np.array([track.x - ego.x, track.y - ego.y]) @ rotation(ego.heading)
        speed = float(values["speeds"][1, step])
        self.events.append({
            "track_token": values["token"],
            "proposal_step": step,
            "proposal_time_s": round(step * self.interval, 6),
            "projection_offset_s": round((projected - step) * self.interval, 6),
            "observation_time_s": round(projected * self.interval, 6),
            "ego_speed_m_s": round(speed, 4),
            "track_xy_at_projection_in_ego_pose_m": coordinates(relative),
            "multiple_lanes_or_nondrivable": bool(values["ego_in_multiple_lanes_or_nondrivable_area"]),
        })
        return self.record

    def run(self):
        self.events = []
        previous_trace = sys.gettrace()
        try:
            sys.settrace(self.dispatch)
            return self.calculate()
        finally:
            sys.settrace(previous_trace)

    def result(self):
        from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import WeightedMetricIndex

        ttc = float(self.scorer._weighted_metrics[WeightedMetricIndex.TTC, 1])
        official = self.scorer.time_to_ttc_infraction(1)
        first = round(float(official), 6) if np.isfinite(official) else None
        traced = self.events[0]["proposal_time_s"] if self.events else None
        if first != traced or (ttc < 1.0) != bool(self.events):
            raise RuntimeError(f"TTC trace disagrees with the scorer: {ttc=}, {first=}, {traced=}")
        return {"ttc_score": ttc, "first_ttc_s": first, "events": self.events}


@lru_cache(maxsize=1)
def runtime():
    engine = Scoring()
    return engine, TTCRecorder(engine.scorer)


def replay(engine, recorder, cache, plan):
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    original_simulator = engine.simulator.simulate_proposals
    capture = {}

    def store_reference(states, start):
        capture["reference"] = states.copy()
        return original_simulator(states, start)

    def direct(reference_states):
        metrics = engine.reference_metrics(cache, reference_states)
        return {**recorder.result(), "metrics": metrics}

    trajectory = Trajectory(np.asarray(plan), TrajectorySampling(num_poses=8, interval_length=0.5))
    with patch.object(engine.scorer, "_calculate_ttc", recorder.run):
        with patch.object(engine.simulator, "simulate_proposals", store_reference):
            metrics = asdict(pdm_score(cache, trajectory, engine.sampling, engine.simulator, engine.scorer))
            simulation = {**recorder.result(), "metrics": {k: float(v) for k, v in metrics.items()}}
        reference = capture["reference"]
        raw = direct(reference)
        # The official trajectory conversion initializes future velocity to zero.
        # Keep its positions and headings and estimate speed from position differences.
        motion = reference.copy()
        velocity = np.gradient(reference[1, :, StateIndex.POINT], recorder.interval, axis=0)
        motion[1, 1:, StateIndex.VELOCITY_2D] = velocity[1:]
        estimated = direct(motion)
    return {"simulation": simulation, "submitted_raw": raw, "submitted_with_estimated_speed": estimated}


@lru_cache(maxsize=4096)
def image_size(path):
    with Image.open(path) as image:
        return image.size


def camera_location(center, camera, sensor_root):
    # Raw annotation centers and camera extrinsics use the same lidar frame.
    camera_point = (center - camera["sensor2lidar_translation"]) @ camera["sensor2lidar_rotation"]
    if camera_point[2] <= 0:
        return None
    x, y = camera_point[:2] / camera_point[2]
    r2 = x * x + y * y
    if r2 > 2:
        return None
    k1, k2, p1, p2, k3 = np.asarray(camera["distortion"]).reshape(-1)
    radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    distorted = np.array([x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
                          y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y, 1.0])
    if not np.isfinite(distorted).all():
        return None
    px, py, _ = camera["cam_intrinsic"] @ distorted
    path = sensor_root / camera["data_path"]
    if not path.is_file():
        return None
    width, height = image_size(path)
    if 0 <= px < width and 0 <= py < height:
        return {"image": str(path), "projected_center_px": coordinates([px, py]),
                "image_size_px": [width, height], "camera_depth_m": round(float(camera_point[2]), 4)}
    return None


@lru_cache(maxsize=2)
def load_frames(path):
    with Path(path).open("rb") as stream:
        return pickle.load(stream)


def tracks_in_history(tokens, query, input_index, observation):
    if not tokens:
        return {}
    end = query["frame_index"]
    history_frames = load_frames(query["raw_path"])[end - 3:end + 1]
    if [frame["token"] for frame in history_frames] != input_index["history_frame_tokens"]:
        raise ValueError(f"History scene differs from the frozen input for {query['token']}")
    by_time = {frame["timestamp"]: frame for frame in history_frames}
    times = input_index["camera_timestamps_us"]
    sensor_root = Path(query["sensor_root"])
    history = {}
    for token in sorted(tokens):
        track = observation.unique_objects[token]
        box = track.box
        records = []
        for slot, time in enumerate(times):
            frame = by_time[time]
            entries = frame["anns"]
            matches = [j for j, value in enumerate(entries["track_tokens"]) if value == token]
            record = {"camera_slot": slot, "frame_token": frame["token"],
                      "time_s": round(float(time - input_index["published_timestamps_us"][-1]) / 1e6, 6),
                      "annotation_found": bool(matches)}
            if len(matches) > 1:
                raise ValueError(f"Duplicate object track {token} in frame {frame['token']}")
            if matches:
                index, = matches
                center = np.asarray(entries["gt_boxes"][index][:3])
                record["center_in_lidar_m"] = coordinates(center)
                record["bearing_deg_from_forward_left_positive"] = round(math.degrees(math.atan2(center[1], center[0])), 2)
                record["camera_candidates"] = {}
                for camera in CAMERAS:
                    candidate = camera_location(center, frame["cams"][camera], sensor_root)
                    if candidate is not None:
                        record["camera_candidates"][camera] = candidate
            records.append(record)
        history[token] = {
            "type": track.tracked_object_type.name,
            "box_length_width_height_m": coordinates([box.length, box.width, box.height]),
            "history": records,
        }
    return history


def diagnose(token):
    engine, recorder = runtime()
    data = case(token)
    evidence_path = WORK3 / "evidence" / token / "ready.json"
    evidence = read(evidence_path)
    cache_path = data["scoring"]["cache_v1"]
    with lzma.open(cache_path, "rb") as stream:
        cache = pickle.load(stream)
    by_seed = {}
    tracks = set()
    for seed in map(str, SEEDS):
        saved = evidence["trajectories"][seed]
        replayed = replay(engine, recorder, cache, saved["submitted_trajectory"])
        simulation, reference = replayed["simulation"], replayed["submitted_raw"]
        if simulation["metrics"] != data["scores"][seed] or simulation["metrics"] != saved["metrics"]:
            raise RuntimeError(f"Official score changed for {token}/{seed}")
        if "first_ttc_s" in saved:
            first = saved["first_ttc_s"]
            if simulation["first_ttc_s"] != (round(first, 6) if first is not None else None):
                raise RuntimeError(f"Frozen first TTC time changed for {token}/{seed}")
        if any(reference["metrics"][key] != value for key, value in saved["submitted_reference_metrics"].items()):
            raise RuntimeError(f"Direct reference score changed for {token}/{seed}")
        by_seed[seed] = replayed
        tracks.update(event["track_token"] for branch in replayed.values() for event in branch["events"])
    return {
        "schema_version": SCHEMA_VERSION,
        "token": token,
        "cache": cache_path,
        "source_evidence": str(evidence_path),
        "scorer": recorder.code.co_filename,
        "scorer_ttc_qualifying_line": recorder.update_line,
        "interval_s": recorder.interval,
        "by_seed": by_seed,
        "tracks": tracks_in_history(tracks, data["query"], evidence["input"], cache.observation),
    }


def run(token):
    output = OUTPUT / f"{token}.json"
    if output.exists() and read(output).get("schema_version") == SCHEMA_VERSION:
        return token, "cached"
    write(output, diagnose(token))
    return token, "ok"


def run_and_report(token):
    try:
        return (*run(token), None)
    except Exception as error:
        return token, "error", f"{type(error).__name__}: {error}"


def prioritize(mode):
    history = read(WORK3 / "history.json")
    population = read(WORK3 / "population.json")["tokens"]
    priority = {"primary": [], "mixed": []}
    for token in population:
        if token in history:
            continue
        data = case(token)
        low = [row for row in data["scores"].values() if row["score"] < 0.7 and row[TTC_KEY] < 1.0]
        if low:
            group = "primary" if any(
                row["no_at_fault_collisions"] == row["drivable_area_compliance"] == 1.0 for row in low
            ) else "mixed"
            priority[group].append((data["query"]["log_name"], data["query"]["frame_index"], token))
    groups = ("primary", "mixed") if mode == "all" else (mode,)
    return [token for group in groups for _, _, token in sorted(priority[group])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokens", nargs="*")
    parser.add_argument("--new-ttc", choices=("primary", "mixed", "all"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if not (args.tokens or args.new_ttc):
        parser.error("Give specific tokens or --new-ttc")
    if args.workers < 1:
        parser.error("--workers must be positive")
    explicit = list(dict.fromkeys(args.tokens))
    errors = False

    def report(rows):
        nonlocal errors
        for token, status, error in rows:
            if error is None:
                print(token, status, flush=True)
            else:
                errors = True
                print(token, status, error, file=sys.stderr, flush=True)

    if args.workers == 1:
        report(map(run_and_report, explicit))
        if args.new_ttc:
            report(map(run_and_report, prioritize(args.new_ttc)))
    else:
        runtime()
        with ProcessPoolExecutor(args.workers) as pool:
            report(pool.map(run_and_report, explicit))
            if args.new_ttc:
                report(pool.map(run_and_report, prioritize(args.new_ttc)))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
