"""The exact BC reference can execute directly or select a fixed near-best hard candidate."""

from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import torch


_BASE = spec_from_file_location('fixed_anchor_actor', Path(__file__).with_name('anchor_actor.py'))
base = module_from_spec(_BASE)
_BASE.loader.exec_module(base)


class PureReference(base.Actor):
    @torch.inference_mode()
    def __call__(self, z, query, aux):
        inputs = self.model.observations(z, query, aux)
        direct = torch.stack([model(*inputs) for model in self.references], dim=1)
        return self.core.decode(self.core.encode(direct).mean(1))


def load_policy(checkpoint_path, device=None):
    mode = json.loads(Path(checkpoint_path).read_bytes())['mode']
    if mode == 'pure':
        return PureReference(checkpoint_path)
    if mode == 'hard':
        return base.Actor(checkpoint_path)
    raise ValueError('Unrecognized BC reference control')
