"""Choose a signed complete command using current causal observation only."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from navhard_selector_actor import BANK, EXTRA, GEOMETRY, checked, extras, load_module, paths


class OffsetSelector(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(GEOMETRY + EXTRA, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 3),
        )

    def forward(self, observation):
        return self.encoder(observation)


def causal_features(z, commands, auxiliary):
    geometry, _, visual = extras(z, commands, auxiliary)
    return torch.cat((geometry, visual), dim=-1)


def choose(estimates, rule):
    if rule["mode"] == "fallback":
        return np.full(len(estimates), 2, dtype=np.int64)
    displacement = np.expm1(np.clip(estimates[:, 2], 0, 6))
    changed = displacement >= rule["estimated_shift_m"]
    if rule["mode"] == "fixed-reactive":
        best = np.full(len(estimates), rule["reactive_command"], dtype=np.int64)
    else:
        # Ties favor the hard BC reference, without comparing scores between generators.
        best = 1 - estimates[:, :2][:, ::-1].argmax(1)
        estimated_gain = 5 * estimates[np.arange(len(estimates)), best]
        changed &= estimated_gain >= rule["estimated_idm_gain"]
    return np.where(changed, best, 2)


class OffsetPolicy:
    def __init__(self, config_path, committee=None):
        config = json.loads(Path(config_path).read_bytes())
        if tuple(config["bank"]) != BANK:
            raise ValueError("Changed full exposed action bank")
        if committee is None:
            program = load_module("offset_selector_same_six_generators", checked(config["committee_program"]))
            committee = program.DrivoRCommittee(config["committee"])
        self.committee = committee
        self.rule = config["rule"]
        self.mean = torch.tensor(config["features"]["mean"])
        self.std = torch.tensor(config["features"]["std"])
        self.voters = []
        for weight in config["models"]:
            voter = OffsetSelector()
            voter.load_state_dict(torch.load(checked(weight), weights_only=True, map_location="cpu"))
            self.voters.append(voter.eval().requires_grad_(False))
        if len(self.voters) != 3:
            raise ValueError("The policy requires its three signed training replicates")

    def infer(self, variables):
        normalized = ((variables - self.mean) / self.std).clamp(-15, 15)
        return torch.stack([x(normalized) for x in self.voters]).mean(0).numpy()

    @torch.inference_mode()
    def __call__(self, z, query, auxiliary):
        commands = paths(self.committee, z, query, auxiliary)
        selected = choose(self.infer(causal_features(z, commands, auxiliary)), self.rule)
        return torch.from_numpy(commands[np.arange(len(commands)), selected])


def load_policy(config_path, device=None):
    return OffsetPolicy(config_path)
