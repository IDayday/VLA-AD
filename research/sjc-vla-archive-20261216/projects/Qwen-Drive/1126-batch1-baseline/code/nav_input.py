"""Build the Qwen scene using only public NAVSIM agent observations."""

from functools import lru_cache
import pickle
from pathlib import Path

import numpy as np

from policy import CAMERA_VIEWS, FRAME_OFFSETS_US, HISTORY_OFFSETS_US, driving_scene, interpolate, local_history
from policy import yaw_from_quaternion

CAMERAS = ("CAM_F0", "CAM_L0", "CAM_R0")
COMMANDS = ("left", "straight", "right", "unknown")


@lru_cache(maxsize=8)
def load_frames(path):
    with Path(path).open("rb") as stream:
        return pickle.load(stream)


def observations(case):
    frames = load_frames(case["raw_path"])
    end = case.get("frame_index")
    if end is None:
        end, = [i for i, frame in enumerate(frames) if frame["token"] == case["token"]]
    history = frames[end - 3:end + 1]
    if len(history) != 4 or history[-1]["token"] != case["token"]:
        raise ValueError(f"Invalid agent observations for {case['token']}")
    if [frame["token"] for frame in history] != case.get("history_frame_tokens",
                                                          [frame["token"] for frame in history]):
        raise ValueError(f"NAVHARD history mismatch for {case['token']}")
    times = np.asarray([frame["timestamp"] for frame in history], dtype=np.int64)
    if np.any(np.diff(times) <= 0):
        raise ValueError(f"Nonincreasing camera clock for {case['token']}: {times}")
    regular = bool(np.all(np.abs(np.diff(times) - 500_000) < 25_000))
    if regular:
        selected = list(range(4))
    else:
        # Match the 2 Hz slots using actual time, allowing capture jitter.
        # A dropped packet repeats the latest available frame in that slot.
        slot_times = np.minimum(times[-1], times[-1] + FRAME_OFFSETS_US + 25_000)
        selected = np.maximum(0, np.searchsorted(times, slot_times, side="right") - 1).tolist()
    cameras = {
        view: [str(Path(case["sensor_root"]) / history[index]["cams"][camera]["data_path"]) for index in selected]
        for view, camera in zip(CAMERA_VIEWS, CAMERAS, strict=True)
    }
    return history, times, cameras, selected, regular


def load_scene(case):
    history, times, cameras, selected, regular = observations(case)
    frame = history[-1]
    command = np.asarray(frame["driving_command"])
    if command.shape != (4,) or command.sum() != 1 or not np.isin(command, (0, 1)).all():
        raise ValueError(f"Invalid published navigation command for {case['token']}")
    command_name = COMMANDS[int(command.argmax())]
    xy = np.array([item["ego2global_translation"][:2] for item in history])
    quats = np.array([item["ego2global_rotation"] for item in history])
    yaw = np.unwrap(yaw_from_quaternion(*quats.T))
    dynamics = np.array([item["ego_dynamic_state"] for item in history])
    source_grid = FRAME_OFFSETS_US if regular else times - times[-1]
    history_grid = np.maximum(HISTORY_OFFSETS_US, source_grid[0])
    nominal = interpolate(source_grid, np.column_stack((xy, yaw, dynamics)), history_grid)
    scene = driving_scene(cameras, local_history(nominal[:, :2], nominal[:, 2]),
                          nominal[:, 3:5], nominal[:, 5:7], command_name, token=case["token"])
    return scene, {
        "camera_paths": cameras, "camera_timestamps_us": times[selected].tolist(),
        "published_timestamps_us": times.tolist(), "dropped_camera_slot": not regular,
        "history_frame_tokens": [item["token"] for item in history],
        "raw_path": case["raw_path"], "current_frame_index": case.get("frame_index"),
        "history_offsets_us": HISTORY_OFFSETS_US.tolist(),
        "navigation_raw": command.tolist(), "navigation": command_name,
        "nav_command": int(scene.nav_command), "driving_command": scene.driving_command.tolist(),
        "history_recipe": "navsim_public_2hz" if regular else "navsim_timestamped_gap", "scene": frame["scene_token"],
    }
