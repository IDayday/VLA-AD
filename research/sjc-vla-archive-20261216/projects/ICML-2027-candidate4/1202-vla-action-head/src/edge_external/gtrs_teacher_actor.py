"""Deploy the trained G2 reference through the established ungated candidate readout."""

import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import numpy as np
import torch

TASK = Path(__file__).resolve().parents[2]
RELEASE = TASK / 'delivery/edge-g2-94-92'
UNGATED = TASK / 'src/edge_evening/hug_fixed_readout.py'


def module(name, path):
    spec = spec_from_file_location(name, path)
    value = module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


class MatchedReadout:
    def __init__(self, configs):
        self.api = module('source_teacher_shared_g2', RELEASE / 'predict.py')
        self.g2 = self.api.load_policy()
        self.ungated = module('source_teacher_ungated', UNGATED).ungated
        self.references = {}
        for key, path in configs.items():
            cfg = json.loads(Path(path).read_text())
            if cfg['name'] != key or cfg['rule'] != {'epsilon': .008, 'direct_weight': 1/3, 'support_gate': False}:
                raise ValueError('Changed independent G2 reference readout')
            for name, signature in cfg['dependencies'].items():
                if digest(TASK / name) != signature:
                    raise ValueError(f'Changed input to frozen policy: {name}')
            checkpoint = TASK / cfg['weight']
            if digest(checkpoint) != cfg['weight_sha256']:
                raise ValueError('Changed G2 reference checkpoint')
            net = self.api.core.TrajectoryHead(192)
            net.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'), strict=True)
            self.references[key] = net.eval().requires_grad_(False)

    @torch.inference_mode()
    def details(self, z, query, aux):
        observed = self.g2.observations(z, query, aux)
        proposals, score_logits = self.g2.proposals(*observed)
        poses, score = proposals.numpy(), score_logits.sigmoid().numpy()
        rows = np.arange(len(poses))

        def readout(reference):
            candidate = self.api.choose(poses, score, reference)['behavior_slot']
            return torch.from_numpy(self.ungated(poses[rows, candidate], reference))

        return {key: readout(net(*observed).numpy()) for key, net in self.references.items()}


def load_policy(checkpoint_path, device=None):
    key = json.loads(Path(checkpoint_path).read_text())['name']
    actor = MatchedReadout({key: checkpoint_path})

    def action(z, query, aux):
        return actor.details(z, query, aux)[key]

    return action
