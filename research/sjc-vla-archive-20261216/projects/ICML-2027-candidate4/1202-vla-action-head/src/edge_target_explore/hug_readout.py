"""Load the exact target-exploration rule directly on live causal G2 features."""

import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import numpy as np
import torch


TASK=Path(__file__).resolve().parents[2]


def module(name,file):
    spec=spec_from_file_location(name,file)
    m=module_from_spec(spec);spec.loader.exec_module(m)
    return m


class Actor:
    def __init__(self,weights):
        d=json.loads(Path(weights).read_bytes()); files=d['dependencies']
        for name,ref in files.items():
            if hashlib.sha256((TASK/ref['path']).read_bytes()).hexdigest()!=ref['sha256']:
                raise ValueError('Changed live target policy dependency '+name)
        api=module('g2_target_base',TASK/files['head']['path']); self.model=api.load_policy(); self.core=api.core
        self.rule=d['rule'];self.apply=module('g2_target_rule',TASK/files['readout']['path']).apply

    @torch.inference_mode()
    def __call__(self,z,q,aux):
        inputs=self.model.observations(z,q,aux); p,conf=self.model.proposals(*inputs)
        samples=torch.stack([h(*inputs) for h in self.model.direct],axis=1)
        direct=self.core.decode(self.core.encode(samples).mean(1))
        return torch.from_numpy(self.apply(torch.cat((p,direct[:,None]),axis=1).numpy(),conf.sigmoid().numpy(),self.rule))


def load_policy(checkpoint_path,device=None):
    return Actor(checkpoint_path)
