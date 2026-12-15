"""Adapt a source-frozen policy to the unchanged external G2 observation interface."""
import importlib.util
from pathlib import Path
import sys

import torch

from policy import DELIVERY, G2, TASK, read, sha


def resolve_file(reference):
    path = (TASK / reference['path']).resolve(strict=True)
    if not path.is_relative_to(TASK) or not path.is_file() or sha(path) != reference['sha256']:
        raise ValueError(f'External actor input does not match the approved project file: {path}')
    return path


class OnePlan:
    def __init__(self, predict):
        self.predict = predict

    def __call__(self, z, query, aux):
        plan = self.predict(z, query, aux)
        if not isinstance(plan, torch.Tensor) or plan.shape != (len(z), 8, 3) or not torch.isfinite(plan).all():
            raise ValueError('The attached actor must produce one finite float trajectory per observation')
        plan = plan.detach().to(device='cpu', dtype=torch.float32)
        return plan[:, None], plan.new_zeros((len(z), 1, 2))


def locked_actor(lock, arm, *, check_causal=False):
    """Load a named actor from a frozen manifest without touching the baseline runs."""
    lock = Path(lock).resolve(strict=True)
    if not lock.is_relative_to(TASK):
        raise ValueError('Keep every actor extension receipt in the active project')
    document = read(lock)
    delivery = read(DELIVERY / 'manifest.json')
    if document['backbone_sha256'] != delivery['frozen_g2_checkpoint_sha256']:
        raise ValueError('The attached actor needs the identical frozen G2 backbone')
    entry = document['arms'][arm]
    plugin = resolve_file(entry['plugin'])
    checkpoint = resolve_file(entry['checkpoint'])
    for dependency in entry.get('dependencies', []):
        resolve_file(dependency)
    identity = f'c4_edge_external_{sha(plugin)}'
    spec = importlib.util.spec_from_file_location(identity, plugin)
    module = importlib.util.module_from_spec(spec)
    sys.modules[identity] = module
    spec.loader.exec_module(module)
    actor = G2('expert', check_causal=check_causal)
    actor.arm = arm
    predict = module.load_policy(checkpoint, device=actor.device)
    if not callable(predict):
        raise TypeError('load_policy(checkpoint, device) must return a callable')
    actor.head = OnePlan(predict)
    return actor
