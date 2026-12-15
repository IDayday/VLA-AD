"""Execute exactly the frozen direct trajectory reference used by a qualified mixture."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch


_spec=spec_from_file_location('qualified_anchor_base',Path(__file__).with_name('anchor_actor.py'))
_base=module_from_spec(_spec)
_spec.loader.exec_module(_base)


class Direct(_base.Actor):
    @torch.inference_mode()
    def __call__(self,z,query,aux):
        observation=self.model.observations(z,query,aux)
        if len(self.references)==1:
            return self.references[0](*observation)
        predicted=torch.stack([model(*observation) for model in self.references],dim=1)
        return self.core.decode(self.core.encode(predicted).mean(1))


def load_policy(checkpoint_path,device=None):
    return Direct(checkpoint_path)
