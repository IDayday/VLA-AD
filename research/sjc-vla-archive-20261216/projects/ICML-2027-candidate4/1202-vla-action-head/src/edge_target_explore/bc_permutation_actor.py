"""Use the same three BC reference heads with permuted paired scores."""

from pathlib import Path
import json
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anchor_actor import Actor as MeanActor


def eligibility(scores, rule, winner_scores=None):
    rows = np.arange(len(scores))
    if winner_scores is None:
        winner_scores = scores[rows, scores.mean(-1).argmax(1)]
    return (winner_scores[:, None] - scores).max(-1) <= rule['epsilon'] + 1e-8


def nearest_slots(paths, scores, eligible):
    delta = paths[:, :64] - paths[:, 64, None]
    xy = np.linalg.norm(delta[..., :2], axis=-1).mean(-1)
    yaw = abs(np.arctan2(np.sin(delta[..., 2]), np.cos(delta[..., 2]))).mean(-1)
    cost = xy + 1.5 * yaw + 1e-7 * (1 - scores.mean(-1))
    return np.where(eligible, cost, np.inf).argmin(1)


def permuted_readout(paths, scores, permutation, rule):
    rows = np.arange(len(paths))
    original_winner_scores = scores[rows, scores.mean(-1).argmax(1)]
    rotated_scores = scores[:, permutation]
    rotated_mask = eligibility(rotated_scores, rule, original_winner_scores)
    slots = nearest_slots(paths, rotated_scores, rotated_mask)
    pair = np.stack((paths[rows, slots], paths[:, 64]), axis=1)
    alpha = np.full(len(paths), rule['alpha'], dtype=np.float32)
    weights = np.column_stack((1 - alpha, alpha))
    weights = weights / weights.sum(1, keepdims=True)
    xy = (pair[..., :2] * weights[:, :, None, None]).sum(1)
    s = (np.sin(pair[..., 2]) * weights[:, :, None]).sum(1)
    c = (np.cos(pair[..., 2]) * weights[:, :, None]).sum(1)
    trajectory = np.concatenate((xy, np.arctan2(s, c)[..., None]), axis=-1).astype(np.float32)
    return trajectory, rotated_mask, slots


class Actor(MeanActor):
    def __init__(self, checkpoint_path):
        super().__init__(checkpoint_path)
        config = json.loads(Path(checkpoint_path).read_bytes())
        self.permutation = np.asarray(config['permutation'], dtype=np.int64)
        if (not np.array_equal(np.sort(self.permutation), np.arange(64)) or len(self.references) != 3
                or {k: self.rule[k] for k in ('column', 'epsilon', 'alpha')} != {'column': 'joint', 'epsilon': .008, 'alpha': 1 / 3}):
            raise ValueError('Expected the fixed 64 slots, joint score rule and three original references')

    @torch.inference_mode()
    def parts(self, z, query, aux):
        observed = self.model.observations(z, query, aux)
        proposals, confidence = self.model.proposals(*observed)
        independent = [reference(*observed) for reference in self.references]
        average = self.core.decode(self.core.encode(torch.stack(independent, dim=1)).mean(1))
        return np.concatenate((proposals.numpy(), average.numpy()[:, None]), axis=1), confidence.sigmoid().numpy()

    @torch.inference_mode()
    def __call__(self, z, query, aux):
        poses, scores = self.parts(z, query, aux)
        return torch.from_numpy(permuted_readout(poses, scores, self.permutation, self.rule)[0])


def load_policy(checkpoint_path, device=None):
    return Actor(checkpoint_path)
