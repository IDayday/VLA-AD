"""Serve the selected DrivoR planner behind the NavSafe policy pipe."""

import argparse
from collections import deque
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

from navsim_data import COMMANDS, resample
from closed_policy import InertialPolicy


def telephoto(front):
    height, width = front.shape[:2]
    ratio = np.tan(np.deg2rad(15)) / np.tan(np.deg2rad(63.71026476 / 2))
    crop_w, crop_h = round(width * ratio), round(height * ratio)
    x, y = (width - crop_w) // 2, (height - crop_h) // 2
    return np.asarray(Image.fromarray(front[y:y+crop_h, x:x+crop_w]).resize(
        (width, height), Image.Resampling.BILINEAR))


def observation(frames, payload):
    rgb = np.load(payload["images"], allow_pickle=False)
    frames.append({0: rgb[0], 1: rgb[1], 2: rgb[2], 3: rgb[3], 5: rgb[4], 6: telephoto(rgb[1])})
    history = [frames[0]] * (4 - len(frames)) + list(frames)
    images, cameras, stamps = [], [], []
    for camera in history[0]:
        slots = (0, 1, 2, 2, 3) if camera in (1, 6) else (1, 2, 3)
        for index in slots:
            images.append(history[index][camera])
            cameras.append(camera)
            stamps.append((index - 3) * 500_000)
    xyz, rotation = resample(np.arange(-3, 1) * 500_000, np.asarray(payload["history"]),
                             np.arange(-19, 1) * 100_000)
    return dict(image_frames=torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)[:, None],
                camera_indices=torch.tensor(cameras), absolute_timestamps=torch.tensor(stamps),
                nav_text=[COMMANDS[payload["command"]]], ego_history_xyz=xyz, ego_history_rot=rotation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        policy = InertialPolicy(args.checkpoint)
    frames = deque(maxlen=4)
    print("READY", flush=True)
    for line in sys.stdin:
        payload = json.loads(line)
        scene = payload["scenario"]
        offset = int.from_bytes(hashlib.blake2b(scene.encode(), digest_size=4).digest(), "little")
        seed = payload["seed"] + offset + payload["frame"]
        with redirect_stdout(sys.stderr):
            item = policy.item(observation(frames, payload), scene, 0)
            track = policy.plan(item, payload["velocity"], payload["acceleration"], payload["command"],
                                seed, payload["pose"], payload["frame"] * 100_000)
        print(json.dumps(dict(trajectory=track.tolist())), flush=True)
