"""Execute one G2 proposal composition chosen from a tight, frozen score neighborhood."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from gtrs_teacher_actor import RELEASE, TASK, digest, module

RULE = {'epsilon': .008, 'direct_weight': .5, 'near_behavior_m': .35, 'predicted_gain_m': .15, 'max_slots': 4}
TARGET_READOUT = TASK / 'src/edge_target_explore/readout.py'


def neighborhood(proposals, scores, reference):
    size = len(proposals)
    rows = np.arange(size)
    utility = scores.mean(-1)
    winner = utility.argmax(1)
    score_gap = (scores[rows, winner][:, None] - scores).max(-1)
    offset = proposals - reference[:, None]
    heading = offset[..., 2]
    distance = np.linalg.norm(offset[..., :2], axis=-1).mean(-1)
    distance += 1.5*np.abs(np.arctan2(np.sin(heading), np.cos(heading))).mean(-1)
    behavior = distance + 1e-7*(1-utility)
    same_score = score_gap <= RULE['epsilon'] + 1e-8
    first = np.where(same_score, behavior, np.inf).argmin(1)
    close = same_score & (distance <= distance[rows, first, None] + RULE['near_behavior_m'])
    ordering = np.argsort(np.where(close, behavior, np.inf), axis=1, kind='stable')[:, :RULE['max_slots']]
    present = close[rows[:, None], ordering]
    if not np.array_equal(first, ordering[:,0]) or not present[:,0].all():
        raise ValueError('Joint behavior anchor must remain in the original admitted score set')
    return ordering, present


def compose(a, b):
    xy = .5*a[..., :2] + .5*b[..., :2]
    s = .5*np.sin(a[..., 2]) + .5*np.sin(b[..., 2])
    c = .5*np.cos(a[..., 2]) + .5*np.cos(b[..., 2])
    return np.concatenate((xy, np.arctan2(s,c)[...,None]), axis=-1).astype(np.float32)


class Prepared:
    def __init__(self):
        api = module('source_clearance_release', RELEASE / 'predict.py')
        self.base = api.load_policy()
        self.core = api.core
        self.existing_rule = module('source_clearance_existing_rule', TARGET_READOUT).apply

    @torch.inference_mode()
    def options(self, z, q, aux):
        observations = self.base.observations(z, q, aux)
        layer_input = []
        hook = self.base.proposals.value.register_forward_pre_hook(lambda _mod, args: layer_input.append(args[0]))
        try:
            proposals, logits = self.base.proposals(*observations)
        finally:
            hook.remove()
        if len(layer_input) != 1:
            raise ValueError('Need the frozen G2 candidate score features')
        values = torch.stack([head(*observations) for head in self.base.direct], dim=1)
        reference = self.core.decode(self.core.encode(values).mean(1)).numpy()
        frames = proposals.numpy()
        logits = logits.sigmoid().numpy()
        slots, mask = neighborhood(frames, logits, reference)
        indices = np.arange(len(frames))[:,None]
        trajectories = compose(frames[indices, slots], reference[:,None])
        latent = layer_input[0].numpy()[indices, slots, :-32]
        final_encoded = self.core.encode(torch.from_numpy(trajectories)).flatten(-2).numpy()
        mixed = np.concatenate((latent, final_encoded), axis=-1).astype(np.float32, copy=False)
        return trajectories, mixed, mask, slots, logits, frames, reference


class Policy:
    def __init__(self, checkpoint_path):
        config = json.loads(Path(checkpoint_path).read_text())
        if config['rule'] != RULE:
            raise ValueError('This deployment differs from the tested source clearance rule')
        for path, identity in config['dependencies'].items():
            if digest(TASK / path) != identity:
                raise ValueError(f'Changed frozen road-clearance inference input {path}')
        weights = TASK / config['student']
        if digest(weights) != config['student_sha256']:
            raise ValueError('Changed source-trained scoring head')
        state = torch.load(weights, weights_only=True, map_location='cpu')
        self.network = nn.Sequential(nn.Linear(len(state['mean']),32), nn.GELU(), nn.Linear(32,1)).eval()
        self.network.load_state_dict(state['model'], strict=True)
        self.mean, self.scale = state['mean'], state['scale']
        self.prepared = Prepared()

    @torch.inference_mode()
    def __call__(self, z, q, aux):
        poses, features, mask, *_ = self.prepared.options(z,q,aux)
        margin = self.network((torch.from_numpy(features)-self.mean)/self.scale).squeeze(-1).numpy()
        rows = np.arange(len(margin))
        choice = np.where(mask, margin, -np.inf).argmax(1)
        chosen = np.where(margin[rows,choice]-margin[:,0] >= RULE['predicted_gain_m'], choice, 0)
        return torch.from_numpy(poses[rows, chosen])


def load_policy(checkpoint_path, device=None):
    return Policy(checkpoint_path)
