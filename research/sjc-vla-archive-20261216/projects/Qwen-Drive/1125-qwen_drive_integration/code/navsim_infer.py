"""Predict on NAVTEST or on complete NAVHARD groups."""

import argparse
import json
from pathlib import Path
import pickle
from contextlib import closing
from functools import lru_cache
import sqlite3
from time import perf_counter

import numpy as np
from scipy.signal import savgol_filter

from navsim_inputs import MANIFEST, navhard_cases, navtest_cases
from policy import (
    CAMERA_VIEWS, FRAME_OFFSETS_US, HEADS, HISTORY_OFFSETS_US, Policy, driving_scene, interpolate,
    local_history, yaw_from_quaternion,
)


DB_ROOT = Path("/mnt/data/nuplan-full/full_root/splits")
CAMERAS = ("CAM_F0", "CAM_L0", "CAM_R0")
COMMANDS = ("left", "straight", "right", "unknown")
POSE_FIELDS = "timestamp,x,y,qw,qx,qy,qz,vx,vy,acceleration_x,acceleration_y"


@lru_cache(maxsize=1)
def load_frames(path):
    with Path(path).open("rb") as stream:
        return pickle.load(stream)


def navsim_scene(case, history_frames, database):
    if len(history_frames) != 4:
        raise ValueError(f"Expected four NAVSIM camera instants for {case['token']}")
    frame = history_frames[-1]
    tokens = [item["token"] for item in history_frames]
    if frame["token"] != case["token"] or case.get("history_frame_tokens", tokens) != tokens:
        raise ValueError(f"Bad NAVSIM frame index for {case['token']}")
    camera_times = np.array([f["timestamp"] for f in history_frames])
    if not np.all(np.abs(np.diff(camera_times) - 500_000) < 25_000):
        raise ValueError(f"Unexpected NAVSIM camera intervals for {case['token']}")
    images = {
        view: [Path(case["sensor_root"]) / f["cams"][camera]["data_path"] for f in history_frames]
        for view, camera in zip(CAMERA_VIEWS, CAMERAS, strict=True)
    }
    raw_command = np.asarray(frame["driving_command"])
    if raw_command.shape != (4,) or raw_command.sum() != 1 or not np.isin(raw_command, (0, 1)).all():
        raise ValueError(f"Bad route command for {case['token']}")
    command = COMMANDS[int(raw_command.argmax())]
    if case.get("synthetic"):
        xy = np.array([f["ego2global_translation"][:2] for f in history_frames])
        yaw = np.unwrap(yaw_from_quaternion(*np.array([f["ego2global_rotation"] for f in history_frames]).T))
        dynamics = np.array([f["ego_dynamic_state"] for f in history_frames])
        fixed = interpolate(FRAME_OFFSETS_US, np.column_stack((xy, yaw, dynamics)), HISTORY_OFFSETS_US)
        return driving_scene(images, local_history(fixed[:, :2], fixed[:, 2]),
                             fixed[:, 3:5], fixed[:, 5:7], command, token=case["token"])

    anchor = database.execute(
        "SELECT p.timestamp, p.x, p.y FROM ego_pose p JOIN lidar_pc l "
        "ON p.token=l.ego_pose_token WHERE l.token=? AND l.timestamp=?",
        (bytes.fromhex(frame["token"]), int(frame["timestamp"])),
    ).fetchone()
    if anchor is None or not np.allclose(anchor[1:3], frame["ego2global_translation"][:2], rtol=0, atol=0.01):
        raise ValueError(f"Cannot bind nuPlan pose to NAVSIM token {case['token']}")
    now = anchor[0]
    rows = database.execute(
        f"SELECT {POSE_FIELDS} FROM ego_pose WHERE timestamp BETWEEN ? AND ? ORDER BY timestamp",
        (now - 1_550_000, now),
    ).fetchall()
    history = np.asarray(rows)
    yaw = np.unwrap(yaw_from_quaternion(*history[:, 3:7].T))
    values = np.column_stack((history[:, 1:3], yaw, history[:, 7:]))
    fixed = interpolate(history[:, 0], values, now + HISTORY_OFFSETS_US)
    acceleration = savgol_filter(fixed[:, 5:7], window_length=8, polyorder=2, axis=0)
    return driving_scene(images, local_history(fixed[:, :2], fixed[:, 2]),
                         fixed[:, 3:5], acceleration, command, token=case["token"])


def load_scene(case, db_root):
    frames = load_frames(case["raw_path"])
    index = case["frame_index"]
    if case.get("synthetic"):
        index, = [i for i, frame in enumerate(frames) if frame["token"] == case["token"]]
    history = frames[index - 3:index + 1]
    if case.get("synthetic"):
        scene = navsim_scene(case, history, None)
        database = None
    else:
        name = f"{case['log_name']}.db"
        databases = [path for path in (db_root / "test" / name, db_root / "trainval" / name) if path.is_file()]
        if len(databases) != 1:
            raise ValueError(f"Expected one original nuPlan DB for {name}: {databases}")
        database, = databases
        with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro&immutable=1", uri=True)) as db:
            scene = navsim_scene(case, history, db)
    return scene, database, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("head", choices=HEADS)
    parser.add_argument("output", type=Path)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--token", action="append", help="NAVTEST scene token")
    selection.add_argument("--navhard-group", action="append",
                           help="First-stage current token identifying a complete NAVHARD group")
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--mode", choices=("reasoning_planning", "direct_planning"), default="reasoning_planning")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--db-root", type=Path, default=DB_ROOT)
    args = parser.parse_args()
    identifiers = args.navhard_group or args.token
    if len(set(identifiers)) != len(identifiers):
        parser.error("Each scene token or group identifier must be unique")
    split = "navhard" if args.navhard_group else "navtest"
    try:
        cases = navhard_cases(identifiers) if args.navhard_group else navtest_cases(args.manifest, identifiers)
    except ValueError as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model = Policy(args.head, mode=args.mode)
    with args.output.open("x") as output:
        for case in cases:
            token = case["token"]
            scene, database, history = load_scene(case, args.db_root)
            started = perf_counter()
            plan, reasoning = model.plan(scene, args.seed)
            record = {
                "token": token, "log_name": case["log_name"], "head": args.head, "mode": args.mode, "split": split,
                "seed": args.seed, "raw_path": case["raw_path"], "sensor_root": case["sensor_root"],
                "nuplan_database": str(database) if database else None, "metric_cache": case.get("metric_cache"),
                "ego_history_source": "nuplan_db" if database else "synthetic_2hz_interpolated",
                "history_frame_tokens": [frame["token"] for frame in history], "scene_token": history[-1]["scene_token"],
                "trajectories": [plan.tolist()], "reasoning": reasoning,
                "inference_seconds": perf_counter() - started,
            }
            output.write(json.dumps(record, allow_nan=False) + "\n")
            output.flush()
            print(token, args.head, record["inference_seconds"], flush=True)


if __name__ == "__main__":
    main()
