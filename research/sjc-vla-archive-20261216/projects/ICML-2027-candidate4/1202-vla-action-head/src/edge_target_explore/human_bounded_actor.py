"""Apply a causal whole-command displacement limit to the common six-head readout."""

from contextvars import ContextVar
import json
from pathlib import Path
import sys

import numpy as np
import torch

TASK = Path(__file__).resolve().parents[2]
shared = str(TASK / "delivery/edge-g2-ab-human")
if shared not in sys.path:
    sys.path.insert(0, shared)

from run_shared import Readout, SharedForward


class HardCapture:
    def native(self):
        return {**Readout(("v2",), .004, 0.).native(), "capture_hard_slots": True}


class V2ScoreOnly:
    def native(self):
        return {"column": "v2", "epsilon": None, "alpha": 0.}


class BoundedForward:
    def __init__(self, numeric_assets):
        self.common = SharedForward(numeric_assets)
        self.captures = ContextVar("bounded_hard_slots")
        original = self.common.ensemble.original.apply

        def capture(poses, scores, rule):
            output = original(poses, scores, rule)
            if rule.get("capture_hard_slots"):
                self.captures.get().append((output, poses[:, 64]))
            return output

        self.common.ensemble.original.apply = capture

    @torch.inference_mode()
    def bank(self, z, query, aux, fixed=(), caps=()):
        capture = []
        snapshot = self.captures.set(capture)
        try:
            plain = self.common.for_readouts(z, query, aux, (HardCapture(), *fixed))
        finally:
            self.captures.reset(snapshot)
        if len(capture) != 6:
            raise ValueError("Exactly one hard trajectory from each frozen generator is required")
        hard = plain[0].numpy()
        chosen = np.stack([item[0] for item in capture], axis=1)
        reference = capture[0][1]
        if any(not np.array_equal(item[1], reference) for item in capture[1:]):
            raise ValueError("The six proposals used different causal human reference trajectories")
        d = np.linalg.norm(reference[..., :2].astype(np.float64)-hard[..., :2], axis=-1).max(axis=-1)
        pair = np.stack((chosen, np.broadcast_to(reference[:, None], chosen.shape)), axis=2)
        predicted, telemetry = {}, {}
        for cap in caps:
            limit = np.divide(cap, d, out=np.full_like(d, np.inf), where=d > 0.)
            beta = np.minimum(1/3, limit).astype(np.float32)
            weight = np.column_stack((1-beta, beta))
            weight = weight / weight.sum(axis=1, keepdims=True)
            position = (pair[..., :2] * weight[:, None, :, None, None]).sum(2)
            sine = (np.sin(pair[..., 2]) * weight[:, None, :, None]).sum(2)
            cosine = (np.cos(pair[..., 2]) * weight[:, None, :, None]).sum(2)
            each = np.concatenate((position, np.arctan2(sine, cosine)[..., None]), axis=-1).astype(np.float32)
            representative, _ = self.common.geometry.medoid(each)
            issued = self.common.geometry.se2_mean(each, representative)
            shift = np.linalg.norm(issued[..., :2].astype(np.float64)-hard[..., :2], axis=-1).max(axis=-1)
            if np.any(shift > cap + 2e-5) or np.any(np.abs(shift - beta * d) > 2e-5):
                raise ValueError("Emitted planar motion violated the path-wide shared-scalar bound")
            predicted[cap], telemetry[cap] = torch.from_numpy(issued), np.column_stack((d, beta, shift))
        return plain, predicted, telemetry

    def __call__(self, z, query, aux, score_columns, epsilon, alpha, rho=None):
        if rho is None:
            return self.common(z, query, aux, score_columns, epsilon, alpha)
        if tuple(score_columns) != ("v2",) or epsilon != .004 or alpha != 1/3 or rho not in (.25, .75):
            raise ValueError("Only the frozen bounded v2 readout is admitted")
        return self.bank(z, query, aux, caps=(rho,))[1][rho]


def load_policy(path, device=None):
    document = json.loads(Path(path).read_bytes())
    actor = BoundedForward(document["numeric_assets"])
    rule = document["readout"]

    def run(z, query, aux):
        return actor(z, query, aux, **rule)

    return run
