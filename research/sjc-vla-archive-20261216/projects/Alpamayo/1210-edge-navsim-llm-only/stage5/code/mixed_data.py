"""Use the accepted 64-step NAVSIM packs and materialize screened 40-step rows."""

from functools import lru_cache
import math
from pathlib import Path

from hydra.utils import instantiate
import numpy as np
import torch

from alpamayo2edge_sft.processor import Alpamayo2EdgeCollator
from navsim_data import load, observation, resample
from prepare import FIELDS, global_planar, local_poses
from sampling import epoch_order, pool_indices
from screen import CAMERAS, NAV_INDEX, SIM_ROOT, frames_at, read


@lru_cache(maxsize=12)
def raw_frames(path):
    return frames_at(path)


class MixedDataset(torch.utils.data.Dataset):
    """Shuffle all ranks identically and add zero-weight positions only at the epoch tail."""

    def __init__(self, roster, global_batch, data_seed, model_config, preprocess,
                 camera_pixel_bounds, shuffle=True, pdm_epoch=False):
        self.rows = read(Path(roster))
        if not self.rows or global_batch < 1:
            raise ValueError("A nonempty roster and a positive global batch are required")
        self.batch = global_batch
        self.seed = data_seed
        self.shuffle = shuffle
        self.pools = pool_indices(self.rows) if pdm_epoch else None
        self.bounds = {int(k): tuple(v) for k, v in camera_pixel_bounds.items()}
        self.preprocess = instantiate(preprocess, _partial_=True)(model_config=model_config)
        self.set_epoch(0)

    def set_epoch(self, epoch):
        if self.pools is not None:
            self.order = epoch_order(self.pools, self.seed, epoch)
        elif self.shuffle:
            self.order = np.random.default_rng(self.seed + epoch).permutation(len(self.rows))
        else:
            self.order = np.arange(len(self.rows))

    def __len__(self):
        return math.ceil(len(self.order) / self.batch) * self.batch

    def row_at(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        padded = index >= len(self.order)
        tail = len(self.order) % self.batch
        last_batch = tail and index >= len(self.order) - tail
        weight = 0.0 if padded else self.batch / tail if last_batch else 1.0
        return self.rows[self.order[index if not padded else 0]], weight

    def __getitem__(self, index):
        source, weight = self.row_at(index)
        kind, *row = source
        if kind == "navsim6":
            _, token, log, current = row
            root, frames, inputs = load(NAV_INDEX / f"{log}.inputs.pkl")
            history, command = inputs[current]
            sample = observation(root, [frames[i] for i in range(current - 3, current + 1)],
                                 history, command, False, self.bounds)
            times, labels = load(NAV_INDEX / f"{log}.targets.pkl")[current]
            steps = 64
        else:
            if kind == "navsim4":
                _, token, path, root, current, end = row
                frames = raw_frames(path)
            elif kind == "simscale4":
                partition, token, log, _, end = row
                path = SIM_ROOT / "navsim_logs" / partition / log
                root = SIM_ROOT / "sensor_blobs" / partition
                current = 3
                frames = frames_at(path)
            else:
                raise ValueError(f"Unrecognized training source {kind}")
            frame = frames[current]
            if (frame["log_token"] if kind == "simscale4" else frame["token"]) != token:
                raise ValueError(f"Trajectory identity changed at {path}")
            segment = frames[current - 3:end + 1]
            poses = np.array([global_planar(item) for item in segment])
            history = local_poses(poses[:4], poses[3])
            labels = local_poses(poses[3:], poses[3])
            times = np.array([item["timestamp"] - frame["timestamp"] for item in segment[3:]], dtype=np.int64)
            views = [
                {cam: (item["cams"][cam]["data_path"], tuple(np.concatenate([
                    np.asarray(item["cams"][cam][field]).ravel() for field in FIELDS
                ]))) for cam in CAMERAS}
                for item in segment[:4]
            ]
            sample = observation(root, views, history, int(np.argmax(frame["driving_command"])),
                                 False, self.bounds)
            steps = 40
            if times[-1] < 4_000_000:
                raise ValueError(f"Screened future window has changed for {token}")

        xyz, rot = resample(times, labels, np.arange(1, steps + 1) * 100_000)
        sample["ego_future_xyz"], sample["ego_future_rot"] = xyz, rot
        return dict(clip_id=token, t0_us=0, requested_t0_us=0, tokenized_data=self.preprocess(data=sample),
                    steps=steps, sample_weight=weight,
                    **{key: value for key, value in sample.items() if key.startswith("ego_")})


class MixedCollator(Alpamayo2EdgeCollator):
    """Each process uses one example per microbatch, as in the original nCoC recipe."""

    def __call__(self, samples):
        if len(samples) != 1:
            raise ValueError("The mixed SFT recipe requires per-device batch size 1")
        batch = super().__call__(samples)
        batch["traj_data"]["valid_steps"] = torch.tensor(samples[0]["steps"], dtype=torch.int64)
        batch["sample_weight"] = torch.tensor(samples[0]["sample_weight"], dtype=torch.float32)
        return batch
