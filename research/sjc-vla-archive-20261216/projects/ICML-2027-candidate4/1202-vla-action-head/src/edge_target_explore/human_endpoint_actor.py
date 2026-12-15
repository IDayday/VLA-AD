"""Apply the fixed original-time taper while retaining the complete hard terminal pose."""

import json
from pathlib import Path
import sys

import numpy as np
import torch

TASK = Path(__file__).resolve().parents[2]
source = str(TASK / "delivery/edge-g2-ab-human")
if source not in sys.path:
    sys.path.insert(0, source)

from run_shared import Readout, SharedForward

TIMES = np.arange(1, 9, dtype=np.float32) / np.float32(8)
TAPER = np.square(1 - np.square(TIMES))


def tapered(hard, soft):
    if (hard.shape != soft.shape or hard.shape[-2:] != (8, 3)
            or hard.dtype != np.float32 or soft.dtype != np.float32):
        raise ValueError("Expected bitwise-replayable eight-point physical commands")
    output = np.empty_like(hard)
    output[..., :2] = hard[..., :2] + TAPER[:, None] * (soft[..., :2] - hard[..., :2])
    offset = soft[..., 2] - hard[..., 2]
    aligned = hard[..., 2] + TAPER * np.arctan2(np.sin(offset), np.cos(offset))
    output[..., 2] = np.arctan2(np.sin(aligned), np.cos(aligned))
    output[..., -1, :] = hard[..., -1, :]
    return output


class EndpointForward:
    def __init__(self, assets):
        self.common = SharedForward(assets)

    @torch.inference_mode()
    def __call__(self, z, query, aux, score_columns, epsilon, alpha, keep_hard_endpoint=True):
        if alpha == 0 or not keep_hard_endpoint:
            return self.common(z, query, aux, score_columns, epsilon, alpha)
        rules = (Readout(tuple(score_columns), epsilon, 0.), Readout(tuple(score_columns), epsilon, alpha))
        hard, soft = self.common.for_readouts(z, query, aux, rules)
        return torch.from_numpy(tapered(hard.numpy(), soft.numpy()))


def load_policy(checkpoint_path, device=None):
    registered = json.loads(Path(checkpoint_path).read_bytes())
    actor = EndpointForward(registered["numeric_assets"])
    rule = registered["readout"]

    def run(z, query, aux):
        return actor(z, query, aux, **rule)

    return run
