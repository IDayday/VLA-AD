"""Use equivalent cached prompt and resize operations in the standard dataset."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import torch

from input_fast import FastObservation
from navsim_data import RAW, load

spec = spec_from_file_location("edge_reference_data", Path(__file__).resolve().parents[1]/"code/data.py")
reference = module_from_spec(spec)
spec.loader.exec_module(reference)
to_device = reference.to_device

IMAGE_LAYOUT = [(camera, slot) for camera, cam in enumerate(RAW)
                for slot in ((0, 1, 2, 2, 3) if cam in (1, 6) else (1, 2, 3))]
CAMERA_IDS, FRAME_TIMES = (torch.tensor(seq) for seq in zip(*IMAGE_LAYOUT, strict=True))


class Scenes(reference.Scenes):
    def __init__(self, config, split, smoke=False):
        super().__init__(config, split, smoke)
        self.fast = FastObservation(self.processor, reference.BOUNDS, reference.OPTIONS)

    def __getitem__(self, position):
        token, log, index = self.rows[position]
        root, frames, inputs = load(self.index/f"{log}.inputs.pkl")
        history, command = inputs[index]
        indices = tuple(range(index-3, index+1))
        xyz, rot, tokens = self.fast(root, log, indices, [frames[j] for j in indices], history, command)
        metadata = self.labels(log)[str(index)]
        assert metadata["token"] == token
        return (
            dict(clip_id=token, requested_t0_us=0, t0_us=0, tokenized_data=tokens,
                 ego_history_xyz=xyz, ego_history_rot=rot),
            token, log, CAMERA_IDS, FRAME_TIMES, np.asarray(metadata["ego"], np.float32),
            None if self.split == "TEST" else np.asarray(metadata["future"], np.float32),
        )
