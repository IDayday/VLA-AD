"""Keep the trained G2 reference fixed while evaluating a small readout grid."""

import json
from pathlib import Path

import numpy as np
import torch

from gtrs_teacher_actor import MatchedReadout, TASK, digest, module

READOUT = TASK / 'src/edge_target_explore/readout.py'
RULES = {
    'gtrs-joint-a20': {'column': 'joint', 'epsilon': .008, 'alpha': .2},
    'gtrs-joint-a50': {'column': 'joint', 'epsilon': .008, 'alpha': .5},
    'gtrs-v2-a33': {'column': 'v2', 'epsilon': .008, 'alpha': 1/3},
}


class AdaptiveReadout:
    def __init__(self, configs):
        self.rules = {}
        original = None
        for name, path in configs.items():
            cfg = json.loads(Path(path).read_text())
            if name != cfg['name'] or cfg['rule'] != RULES[name] or digest(READOUT) != cfg['readout_sha256']:
                raise ValueError('Unregistered GTRS readout')
            source = TASK / cfg['original_policy']
            if digest(source) != cfg['original_sha256'] or (original and source != original):
                raise ValueError('Changed fixed G2 reference checkpoint')
            original = source
            self.rules[name] = cfg['rule']
        self.key = json.loads(original.read_text())['name']
        self.common = MatchedReadout({self.key: original})
        self.apply = module('source_teacher_adaptive_rule', READOUT).apply

    @torch.inference_mode()
    def details(self, z, query, state):
        observed = self.common.g2.observations(z, query, state)
        proposals, logits = self.common.g2.proposals(*observed)
        direct = self.common.references[self.key](*observed)
        menu = torch.cat((proposals, direct[:, None]), dim=1).numpy()
        scores = logits.sigmoid().numpy()
        return {key: self.apply(menu, scores, rule) for key, rule in self.rules.items()}


def load_policy(checkpoint_path, device=None):
    name = json.loads(Path(checkpoint_path).read_text())['name']
    model = AdaptiveReadout({name: checkpoint_path})

    def predict(z, query, state):
        return torch.from_numpy(np.array(model.details(z, query, state)[name], copy=False))

    return predict
