"""Keep the hard endpoint and adjust the first waypoint only on a causal conflict."""

from contextvars import ContextVar
import json
from pathlib import Path
import sys

import numpy as np
import torch

TASK = Path(__file__).resolve().parents[2]
PACKAGE = TASK / "delivery/edge-g2-ab-human"
if str(PACKAGE) not in sys.path:
    sys.path.insert(0, str(PACKAGE))

from run_shared import Readout, SharedForward

ROLES = {"A": Readout(("v1",), .001, 0.), "B": Readout(("v2",), .004, 0.)}
TAPER = (1. - (np.arange(1, 9) / 8.)**2)**2
CONTROLS = ("hard", "zero", "half")
LONGITUDINAL_VELOCITY_SLOT = 16


def correct(hard, reference, velocity, variant):
    if (hard.ndim != 3 or hard.shape != reference.shape or hard.shape[-2:] != (8, 3) or hard.dtype != np.float32
            or reference.dtype != np.float32 or hard.shape[:-2] != velocity.shape):
        raise ValueError("Expected aligned physical poses and signed local longitudinal velocities")
    if variant not in CONTROLS:
        raise ValueError("Unknown frozen initial waypoint treatment")
    h0, r0 = (x[..., 0, 0].astype(np.float64) for x in (hard, reference))
    enabled = (velocity >= -.1) & (h0 <= .02) & (r0 >= .10)
    gamma = np.zeros_like(h0)
    if variant != "hard":
        target = np.zeros_like(r0) if variant == "zero" else r0 / 2
        gamma[enabled] = np.clip((target[enabled] - h0[enabled]) / (TAPER[0] * (r0[enabled] - h0[enabled])), 0., 1.)
    used = gamma > 0.
    output = hard.copy()
    y = hard[used].astype(np.float64)
    r = reference[used].astype(np.float64)
    weight = gamma[used, None] * TAPER
    output[used, :, :2] = y[..., :2] + weight[..., None] * (r[..., :2] - y[..., :2])
    yaw = r[..., 2] - y[..., 2]
    align = y[..., 2] + weight * np.arctan2(np.sin(yaw), np.cos(yaw))
    output[used, :, 2] = np.arctan2(np.sin(align), np.cos(align))
    output[..., -1, :] = hard[..., -1, :]
    return output, enabled, gamma


class ReferenceReadout:
    def __init__(self, readout):
        self.readout = readout

    def native(self):
        return {**self.readout.native(), "prefix_reference": True}


class PrefixForward:
    def __init__(self, assets):
        self.common = SharedForward(assets)
        self.reference = ContextVar("causal_prefix_reference")
        original = self.common.ensemble.original.apply

        def capture(poses, scores, rule):
            if rule.get("prefix_reference"):
                self.reference.get().append(poses[:, 64])
            return original(poses, scores, rule)

        self.common.ensemble.original.apply = capture

    @torch.inference_mode()
    def bank(self, z, query, aux, roles=("A", "B")):
        references = []
        token = self.reference.set(references)
        try:
            rules = tuple(ROLES[name] for name in roles)
            hard = self.common.for_readouts(z, query, aux, (ReferenceReadout(rules[0]), *rules[1:]))
        finally:
            self.reference.reset(token)
        if len(references) != 6 or any(not np.array_equal(r, references[0]) for r in references[1:]):
            raise ValueError("All six frozen proposal heads must see exactly the same three-BC reference")
        velocity = aux[:, LONGITUDINAL_VELOCITY_SLOT].numpy()
        output, trigger, fraction = {}, {}, {}
        for role, arm in zip(roles, hard, strict=True):
            evaluated = [correct(arm.numpy(), references[0], velocity, variant) for variant in CONTROLS]
            output[role] = np.stack([item[0] for item in evaluated], axis=1)
            trigger[role] = evaluated[0][1]
            fraction[role] = np.stack([item[2] for item in evaluated], axis=1)
        return output, trigger, fraction, references[0]


def load_policy(checkpoint_path, device=None):
    locked = json.loads(Path(checkpoint_path).read_bytes())
    role, variant = locked["role"], locked["variant"]
    actor = PrefixForward(locked["numeric_assets"])
    selected = CONTROLS.index(variant)

    def predict(z, query, aux):
        return torch.from_numpy(actor.bank(z, query, aux, roles=(role,))[0][role][:, selected])

    return predict
