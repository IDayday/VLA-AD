"""nCoC observations and NAVSIM action labels, collated separately."""
from functools import lru_cache
import numpy as np
import torch
from torch.utils.data import Dataset

from alpamayo2edge_sft.processor import Alpamayo2EdgeCollator, Alpamayo2EdgeProcessor
from navsim_data import observation
from navsim_data import RAW, load

from assets import ROOT, SPLITS, TEST_LABELS, read

BOUNDS = {c: (163840, 196608) if c in (1, 6) else (81920, 98304) for c in RAW}
OPTIONS = dict(components_order=["image", "traj_history", "nav_instruction", "prompt", "traj_future"],
               components_prompt=["traj_future"], label_components=["traj_future"], generation_mode=True)
CAMERA_INDEX = {camera: index for index, camera in enumerate(RAW)}


class Scenes(Dataset):
    def __init__(self, config, split, smoke=False):
        self.split = split
        self.rows = read(ROOT / f"work/data/smoke-{split}.json" if smoke else SPLITS[split])
        self.index = SPLITS[split].parent
        self.processor = Alpamayo2EdgeProcessor(config)
        self.collator = Alpamayo2EdgeCollator(config, 8192, False)

    def __len__(self):
        return len(self.rows)

    @lru_cache(12)
    def labels(self, log):
        directory = TEST_LABELS if self.split == "TEST" else ROOT / "work/data" / self.split
        return read(directory / f"{log}.json")

    def __getitem__(self, position):
        token, log, index = self.rows[position]
        root, frames, inputs = load(self.index / f"{log}.inputs.pkl")
        history, command = inputs[index]
        sample = observation(root, [frames[j] for j in range(index-3, index+1)], history, command, False, BOUNDS)
        tokens = self.processor.preprocess(sample, **OPTIONS)
        metadata = self.labels(log)[str(index)]
        assert metadata["token"] == token
        source_cameras = sample["camera_indices"]
        stamps = sample["absolute_timestamps"]
        order = torch.argsort(stamps, stable=True)
        order = order[torch.argsort(source_cameras[order], stable=True)]
        cameras = torch.tensor([CAMERA_INDEX[int(camera)] for camera in source_cameras[order]])
        times = (stamps[order] // 500000 + 3).long()
        return (
            dict(clip_id=token, requested_t0_us=0, t0_us=0, tokenized_data=tokens,
                 ego_history_xyz=sample["ego_history_xyz"], ego_history_rot=sample["ego_history_rot"]),
            token, log, cameras, times, np.asarray(metadata["ego"], np.float32),
            None if self.split == "TEST" else np.asarray(metadata["future"], np.float32),
        )

    def collate(self, samples):
        inputs, tokens, logs, cams, times, ego, targets = zip(*samples, strict=True)
        batch = self.collator(list(inputs))
        return dict(
            tokens=tokens, logs=logs, tokenized=batch["tokenized_data"], history=batch["traj_data"],
            cameras=torch.cat(cams), times=torch.cat(times), ego=torch.from_numpy(np.stack(ego)),
            target=None if targets[0] is None else torch.from_numpy(np.stack(targets)),
        )


def to_device(batch, device):
    for key in ("cameras", "times", "ego", "target"):
        if batch[key] is not None:
            batch[key] = batch[key].to(device, non_blocking=True)
    for key in ("tokenized", "history"):
        batch[key] = {name: value.to(device, non_blocking=True) for name, value in batch[key].items()}
    return batch
