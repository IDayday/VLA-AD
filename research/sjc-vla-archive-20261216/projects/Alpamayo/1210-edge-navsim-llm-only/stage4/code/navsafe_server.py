"""Run a resident Edge model behind the NavSafe subprocess policy interface."""

import argparse
from collections import deque
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

from cache_format import BOUNDS
from native_agent import B4, load_module, native_agent
from navsim_data import COMMANDS, resample


def telephoto(front):
    height, width = front.shape[:2]
    ratio = np.tan(np.deg2rad(15)) / np.tan(np.deg2rad(63.71026476 / 2))
    crop_w, crop_h = round(width * ratio), round(height * ratio)
    x, y = (width - crop_w) // 2, (height - crop_h) // 2
    return np.asarray(Image.fromarray(front[y:y+crop_h, x:x+crop_w]).resize((width, height), Image.Resampling.BILINEAR))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("variant", choices=("plain", "coc"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    with_coc = args.variant == "coc"
    with redirect_stdout(sys.stderr):
        if with_coc:
            native = native_agent()
            actor_type, prompt = native.NativeAgent, native.PREPROCESS_PROMPT
        else:
            plain = load_module("batch4_generation", B4 / "selection/code/generation.py")
            actor_type, prompt = plain.Agent, plain.OPTIONS

        class NavSafeAgent(actor_type):
            def __init__(self, path):
                super().__init__(path, wide=False)
                self.frames = deque(maxlen=4)

            def item(self, case, check=False):
                scene, item, rgb = case
                front = telephoto(rgb[1])
                self.frames.append({0: rgb[0], 1: rgb[1], 2: rgb[2], 3: rgb[3], 5: rgb[4], 6: front})
                frames = [self.frames[0]] * (4 - len(self.frames)) + list(self.frames)
                images, cameras, timestamps = [], [], []
                for camera in frames[0]:
                    slots = (0, 1, 2, 2, 3) if camera in (1, 6) else (1, 2, 3)
                    for index in slots:
                        images.append(frames[index][camera])
                        cameras.append(camera)
                        timestamps.append((index - 3) * 500000)
                xyz, rot = resample(np.arange(-3, 1) * 500000, np.asarray(item["history"]), np.arange(-19, 1) * 100000)
                sample = dict(image_frames=torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)[:, None],
                              camera_indices=torch.tensor(cameras), absolute_timestamps=torch.tensor(timestamps),
                              nav_text=[COMMANDS[item["command"]]], camera_pixel_bounds=BOUNDS)
                return dict(clip_id=scene, requested_t0_us=0, t0_us=0,
                            tokenized_data=self.processor.preprocess(sample, **prompt), ego_history_xyz=xyz, ego_history_rot=rot)

        model = NavSafeAgent(args.checkpoint)
    print("READY", flush=True)
    for line in sys.stdin:
        item = json.loads(line)
        case = (item["scenario"], item, np.load(item["images"], allow_pickle=False))
        scene_seed = int.from_bytes(hashlib.blake2b(item["scenario"].encode(), digest_size=4).digest(), "little")
        seed = item["seed"] + scene_seed + item["frame"]
        with redirect_stdout(sys.stderr):
            result = model.predict(case, seed=seed)
        if with_coc:
            trajectory, evidence = result
            with Path(os.environ["SFT_NAVSAFE_EVIDENCE"]).open("a") as stream:
                stream.write(json.dumps(dict(frame=item["frame"], **evidence), ensure_ascii=False) + "\n")
            print(json.dumps(dict(trajectory=trajectory.tolist(), coc=evidence)), flush=True)
        else:
            print(json.dumps(dict(trajectory=result.tolist())), flush=True)


if __name__ == "__main__":
    main()
