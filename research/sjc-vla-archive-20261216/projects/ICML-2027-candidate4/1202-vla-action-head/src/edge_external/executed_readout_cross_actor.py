"""Deploy fixed reference heads independently for near-optimal selection and final pullback."""

import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from executed_readout import Actor, ALPHA, RULE, averaged, choose, legal
from gtrs_teacher_source import TASK, verify


def joined(selected, reference):
    poses = np.stack((selected, reference), axis=1)
    a = np.full(len(poses), ALPHA, dtype=np.float32)
    w = np.column_stack((1-a, a))
    w /= w.sum(1, keepdims=True)
    xy = (poses[..., :2]*w[:, :, None, None]).sum(1)
    s = (np.sin(poses[..., 2])*w[:, :, None]).sum(1)
    c = (np.cos(poses[..., 2])*w[:, :, None]).sum(1)
    return np.concatenate((xy, np.arctan2(s, c)[:, :, None]), axis=-1).astype(np.float32)


def actor_from(signature):
    path = TASK/signature['path']
    verify(path, signature['sha256'])
    model = Actor(path)
    if model.rule.get('column') != RULE['column'] or any(model.rule[k]!=RULE[k] for k in ('epsilon','alpha')):
        raise ValueError('Changed original joint soft columns, epsilon or pullback')
    return model


def reference(model, features):
    return averaged(model.core, [head(*features) for head in model.references]).numpy()


class CrossActor:
    def __init__(self, path):
        model = json.loads(path.read_text())
        self.selector = actor_from(model['selection'])
        self.repair = self.selector if model['selection']==model['pullback'] else actor_from(model['pullback'])

    @torch.inference_mode()
    def __call__(self, z, q, aux):
        feat = self.selector.model.observations(z, q, aux)
        poses, score = self.selector.model.proposals(*feat)
        p, s = poses.numpy(), score.sigmoid().numpy()
        elig, tie = legal(s)
        first = reference(self.selector, feat)
        final = first if self.repair is self.selector else reference(self.repair, feat)
        index = choose(p, elig, tie, first)
        return torch.from_numpy(joined(p[np.arange(len(p)), index], final))


def load_policy(checkpoint_path, device=None):
    return CrossActor(checkpoint_path)
