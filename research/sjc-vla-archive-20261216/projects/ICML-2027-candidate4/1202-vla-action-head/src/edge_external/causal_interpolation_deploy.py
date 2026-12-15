"""Run the source-qualified scalar-only actor on the unchanged online policy input."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from causal_interpolation_actor import BoundedAlpha, Components, TASK, blend


def check(binding):
    artifact=TASK/binding['path']
    with artifact.open('rb') as f:
        actual=hashlib.file_digest(f,'sha256').hexdigest()
    if actual!=binding['sha256']:
        raise ValueError(f'Frozen causal-interpolation policy member changed: {artifact}')
    return artifact


class Actor(Components):
    def __init__(self,checkpoint):
        config=json.loads(Path(checkpoint).read_bytes())
        super().__init__(check(config['base']))
        self.networks=[]
        for entry in config['three_source_heads']:
            packed=torch.load(check(entry),weights_only=True,map_location='cpu')
            center=packed['feature_center']
            scale=packed['feature_scale']
            model=BoundedAlpha(len(center)).eval().requires_grad_(False)
            model.load_state_dict(packed['model'],strict=True)
            self.networks.append((model,center,scale))
        if len(self.networks)!=3:
            raise ValueError('Use the same original mean of three independently frozen alpha heads')

    @torch.inference_mode()
    def __call__(self,z,query,aux):
        hard,reference,features=self.endpoints(z,query,aux)
        values=torch.from_numpy(features)
        alpha=torch.stack([head((values-center)/scale) for head,center,scale in self.networks]).mean(0)
        return torch.from_numpy(blend(hard,reference,alpha.numpy()))


def load_policy(checkpoint_path,device=None):
    return Actor(checkpoint_path)
