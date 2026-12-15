"""One fixed joint near-tie behavior readout with three independent BC references."""

from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anchor_actor import Actor as MeanActor


EPSILON = .008
ALPHA = np.float32(1 / 3)


def distance(left, right):
    delta = left - right
    heading = abs(np.arctan2(np.sin(delta[..., 2]), np.cos(delta[..., 2])))
    return np.linalg.norm(delta[..., :2], axis=-1).mean(-1) + 1.5 * heading.mean(-1)


def mean_pose(poses, weights):
    weight = weights[..., None]
    xy = (poses[..., :2] * weight[..., None]).sum(1)
    yaw = poses[..., 2]
    angle = np.arctan2((weight * np.sin(yaw)).sum(1), (weight * np.cos(yaw)).sum(1))
    return np.concatenate((xy, angle[..., None]), axis=-1).astype(np.float32)


def blend(choice, reference):
    weights = np.broadcast_to(np.array([np.float32(1) - ALPHA, ALPHA], np.float32), (len(choice), 2))
    return mean_pose(np.stack((choice, reference), axis=1), weights)


def readout(proposals, scores, seeds, averaged, temperature, hard=False):
    rows = np.arange(len(proposals))
    utility = scores.mean(-1)
    winner = utility.argmax(1)
    eligible = (scores[rows, winner, None] - scores).max(-1) <= EPSILON + 1e-8
    tie_cost = 1e-7 * (1 - utility)
    distances = distance(proposals[:, :, None], seeds[:, None])
    baseline = distance(proposals, averaged[:, None]) + tie_cost
    original_slot = np.where(eligible, baseline, np.inf).argmin(1)
    scaled = -distances / np.float32(temperature)
    maximum = scaled.max(-1, keepdims=True)
    kernel = np.exp(scaled - maximum)
    nll = -(maximum[..., 0] + np.log(kernel.mean(-1))) + tie_cost
    slot = np.where(eligible, nll, np.inf).argmin(1)
    conditional = kernel[rows, slot]
    conditional /= conditional.sum(1, keepdims=True)
    target = mean_pose(seeds, conditional)
    out = {'original_slot': original_slot, 'slot': slot, 'weights': conditional, 'plan': blend(proposals[rows, slot], target)}
    if hard:
        idx = np.where(eligible, distances.min(-1) + tie_cost, np.inf).argmin(1)
        pick = distances[rows, idx].argmin(1)
        out.update(hard_slot=idx, hard_plan=blend(proposals[rows, idx], seeds[rows, pick]))
    return out


class Actor(MeanActor):
    def __init__(self, checkpoint_path):
        import json

        super().__init__(checkpoint_path)
        config = json.loads(Path(checkpoint_path).read_bytes())
        self.temperature = config['temperature']
        if (not np.isfinite(self.temperature) or self.temperature <= 0 or len(self.references) != 3
                or self.rule != {'column': 'joint', 'epsilon': .008, 'alpha': 1 / 3}):
            raise ValueError('Expected one source-bound temperature and the fixed three-head readout')

    @torch.inference_mode()
    def paths(self, z, query, aux):
        observed = self.model.observations(z, query, aux)
        proposals, confidence = self.model.proposals(*observed)
        seeds = torch.stack([reference(*observed) for reference in self.references], dim=1)
        averaged = self.core.decode(self.core.encode(seeds).mean(1))
        return proposals.numpy(), confidence.sigmoid().numpy(), seeds.numpy(), averaged.numpy()

    @torch.inference_mode()
    def __call__(self, z, query, aux):
        positions, scores, seeds, mean = self.paths(z, query, aux)
        return torch.from_numpy(readout(positions, scores, seeds, mean, self.temperature)['plan'])


def load_policy(checkpoint_path, device=None):
    return Actor(checkpoint_path)
