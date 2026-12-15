"""Attach audited explanation text to the exact existing NAVSIM training inputs."""

from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from navsim_data import NavsimDataset, load, observation, resample


@lru_cache(maxsize=1)
def read_labels(path):
    return json.loads(path.read_text())


class NavsimCoCDataset(NavsimDataset):
    def __init__(self, *, label_path, **kwargs):
        super().__init__(**kwargs)
        self.labels = read_labels(Path(label_path))
        missing = [row[0] for row in self.rows if row[0] not in self.labels]
        if missing:
            raise ValueError(f"TRAIN has {len(missing)} unlabelled rows, first: {missing[0]}")

    def __getitem__(self, position):
        token, log, index = self.rows[position]
        root, frames, inputs = load(self.directory / f"{log}.inputs.pkl")
        history, command = inputs[index]
        sample = observation(root, [frames[i] for i in range(index - 3, index + 1)],
                             history, command, self.wide, self.bounds)
        times, labels = load(self.directory / f"{log}.targets.pkl")[index]
        sample["ego_future_xyz"], sample["ego_future_rot"] = resample(times, labels, np.arange(1, 65) * 100000)
        sample["cot"] = self.labels[token]
        return {"clip_id": token, "t0_us": 0, "requested_t0_us": 0,
                "tokenized_data": self.preprocess(data=sample),
                **{key: value for key, value in sample.items() if key.startswith("ego_")}}
