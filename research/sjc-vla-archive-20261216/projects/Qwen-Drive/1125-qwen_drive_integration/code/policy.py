"""Qwen-Drive inference and the input conventions shared by all three evaluators."""

from bisect import bisect_right
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from qwen_drive import QwenDriveForPlanning
from qwen_drive.scene import CAMERA_VIEWS, CameraFrame, DrivingScene


TASK = Path(__file__).resolve().parents[1]
MODEL_ROOT = Path(os.environ.get("QWEN_DRIVE_WEIGHTS", TASK.parent / "weights/Qwen-Drive-1.0-4B"))
CAMERAS = ("camera_front_wide_120fov", "camera_cross_left_120fov", "camera_cross_right_120fov")
HEADS = {"il": "planner-sft", "rl": "planner-rl"}
FRAME_OFFSETS_US = np.arange(-1_500_000, 1, 500_000, dtype=np.int64)
HISTORY_OFFSETS_US = np.arange(-1_500_000, 1, 100_000, dtype=np.int64)
FUTURE_OFFSETS_US = np.arange(100_000, 5_000_001, 100_000, dtype=np.int64)
DRIVING_COMMAND = {"straight": 1, "left": 0, "right": 2, "unknown": 3}
NAV_COMMAND = {"straight": 0, "left": 1, "right": 2, "unknown": 0}


def yaw_from_quaternion(w, x, y, z):
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def interpolate(times, values, targets):
    times, targets = np.asarray(times, dtype=np.int64), np.asarray(targets, dtype=np.int64)
    if len(times) < 2 or np.any(np.diff(times) <= 0) or targets[0] < times[0] or targets[-1] > times[-1]:
        raise ValueError(f"Observations do not cover the requested history: {times}, {targets}")
    origin = times[0]
    return np.column_stack([np.interp(targets - origin, times - origin, col) for col in np.asarray(values).T])


def local_history(xy, yaw):
    angle = yaw[-1]
    world_to_ego = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return np.column_stack(((xy - xy[-1]) @ world_to_ego, (yaw - angle + np.pi) % (2 * np.pi) - np.pi))


def body_dynamics(xy, yaw):
    speed_world = np.gradient(xy, 0.1, axis=0, edge_order=2)
    accel_world = np.gradient(speed_world, 0.1, axis=0, edge_order=2)

    def rotate(vectors):
        x, y = vectors.T
        return np.column_stack((x * np.cos(yaw) + y * np.sin(yaw), y * np.cos(yaw) - x * np.sin(yaw)))

    return rotate(speed_world), rotate(accel_world)


def causal_frames(frames, targets, max_lag_us, pad_start=False):
    times = [sample[0] for sample in frames]
    selected = []
    for target in targets:
        index = bisect_right(times, target) - 1
        if index < 0 and pad_start and times:
            selected.append(frames[0][1])
        elif index < 0 or target - times[index] > max_lag_us:
            raise ValueError(f"No camera frame for t={target} in {times}")
        else:
            selected.append(frames[index][1])
    return selected


def driving_scene(images, samples, velocity, acceleration, command, *, token=""):
    if samples.shape != (16, 3) or velocity.shape != (16, 2) or acceleration.shape != (16, 2):
        raise ValueError("Expected 16 ego poses and 16 pairs of velocity and acceleration")
    if not all(np.isfinite(x).all() for x in (samples, velocity, acceleration)):
        raise ValueError("Invalid ego history")
    if any(len(images[view]) != 4 for view in CAMERA_VIEWS):
        raise ValueError("Expected four images for each of the three Qwen camera views")
    return DrivingScene(
        views={view: [CameraFrame(Image.fromarray(frame) if isinstance(frame, np.ndarray) else frame)
                      for frame in images[view]] for view in CAMERA_VIEWS},
        history=samples, history_velocity=velocity, history_acceleration=acceleration,
        ego_velocity=velocity[-1], ego_acceleration=acceleration[-1],
        driving_command=np.eye(4, dtype=np.float32)[DRIVING_COMMAND[command]],
        nav_command=NAV_COMMAND[command], token=token,
    )


class Policy:
    def __init__(self, head, *, weights=MODEL_ROOT, mode="reasoning_planning", device="cuda"):
        self.head = head
        self.mode = mode
        for checkpoint in (weights / "model.safetensors", weights / HEADS[head] / "model.safetensors"):
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
        self.model = QwenDriveForPlanning.from_pretrained(
            str(weights), planner=weights / HEADS[head], dtype=torch.bfloat16,
            attn_implementation="sdpa", local_files_only=True,
        ).to(device).eval()
        cfg = self.model.config
        if (cfg.num_history_points, cfg.num_future_points, cfg.trajectory_hz) != (16, 50, 10):
            raise ValueError("Unexpected published Qwen-Drive trajectory timing")

    def plan(self, scene, seed):
        result = self.model.generate_trajectory(scene, mode=self.mode, num_samples=1, seed=seed)
        if result.trajectories.shape != (1, 50, 3) or not np.isfinite(result.trajectories).all():
            raise RuntimeError(f"Invalid predicted trajectory for {scene.token}")
        return result.trajectory, result.reasoning
