"""Run Qwen-Drive in a process isolated from HUGSIM's random stream."""

import argparse
from collections import deque
from multiprocessing.connection import Connection
from time import perf_counter
import traceback

import numpy as np
import torch

from policy import (
    CAMERA_VIEWS, FRAME_OFFSETS_US, HEADS, HISTORY_OFFSETS_US, Policy,
    causal_frames, driving_scene, interpolate, local_history,
)


HUG_CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT")
COMMANDS = ("right", "left", "straight")


class History:
    def __init__(self):
        self.images = {camera: deque(maxlen=7) for camera in HUG_CAMERAS}
        self.motion = deque(maxlen=8)

    def scene(self, rgb, info):
        now = round(float(info["timestamp"]) * 1_000_000)
        x, y, _, _, _, _, yaw = map(float, info["ego_box"])
        speed, acceleration = float(info["ego_velo"]), float(info["accelerate"])
        if self.motion and now - self.motion[-1][0] != 250_000:
            raise ValueError(f"Unexpected HUGSIM step clock at {now}")
        self.motion.append((now, x, y, yaw, speed, acceleration))
        cameras = {}
        for camera, view in zip(HUG_CAMERAS, CAMERA_VIEWS, strict=True):
            image = rgb[camera]
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
                raise ValueError(f"Invalid HUGSIM RGB: {camera}, {image.shape}, {image.dtype}")
            self.images[camera].append((now, image))
            cameras[view] = causal_frames(self.images[camera], now + FRAME_OFFSETS_US, 250_000, pad_start=True)

        motion = np.array(self.motion)
        target = now + HISTORY_OFFSETS_US
        if target[0] < motion[0, 0]:
            # HUGSIM starts with one observation. Extend its initial pose back
            # at the measured speed and keep only real frames when available.
            first = motion[0].copy()
            dt = (target[0] - first[0]) / 1e6
            first[0] = target[0]
            first[1:3] += dt * first[4] * np.array((np.cos(first[3]), np.sin(first[3])))
            first[5] = 0
            motion = np.vstack((first, motion))
        motion[:, 3] = np.unwrap(motion[:, 3])
        fixed = interpolate(motion[:, 0], motion[:, 1:], target)
        yaw = fixed[:, 2]
        velocity = np.column_stack((fixed[:, 3], np.zeros(len(target))))
        lateral_accel = fixed[:, 3] * np.gradient(yaw, 0.1)
        accel = np.column_stack((fixed[:, 4], lateral_accel))
        return driving_scene(cameras, local_history(fixed[:, :2], yaw), velocity, accel,
                             COMMANDS[int(info["command"])], token=str(now))


def serve(connection, head):
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1:
        raise ValueError("Assign one device to the HUGSIM actor")
    properties = torch.cuda.get_device_properties(0)
    policy = Policy(head)
    connection.send({"status": "READY", "device": properties.name, "uuid": str(properties.uuid)})
    history = None
    while True:
        kind, *args = connection.recv()
        if kind == "QUIT":
            return
        if kind == "BEGIN":
            seed, = args
            index = 0
            history = History()
            connection.send({"status": "BEGIN", "session_seed": seed})
            continue
        if kind != "STEP" or history is None:
            raise ValueError(f"Unexpected HUGSIM actor message {kind!r}")
        started = perf_counter()
        images, info = args
        scene = history.scene(images, info)
        plan, _ = policy.plan(scene, seed + index)
        points = plan[4:40:5, :2]
        # Qwen uses (forward, left). HUGSIM control uses (right, forward).
        control = np.column_stack((-points[:, 1], points[:, 0]))
        connection.send({"status": "STEP", "plan": control, "choice": 0, "candidate_count": 1,
                         "inference_seed": seed + index, "forced_candidates": [],
                         "milliseconds": 1000 * (perf_counter() - started)})
        index += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("head", choices=HEADS)
    parser.add_argument("fd", type=int)
    args = parser.parse_args()
    with Connection(args.fd) as connection:
        try:
            serve(connection, args.head)
        except EOFError:
            pass
        except Exception:
            connection.send({"status": "FAILED", "error": traceback.format_exc()})
            raise


if __name__ == "__main__":
    main()
