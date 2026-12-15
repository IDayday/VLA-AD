"""Apply the learned recovery reference and the original fixed 64-candidate action readout."""

import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import torch


TASK = Path(__file__).resolve().parents[2]


def load_program(name, record):
    path = TASK / record['path']
    if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
        raise ValueError('Changed causal deployment dependency')
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_policy(checkpoint_path, device=None):
    config = json.loads(Path(checkpoint_path).read_bytes())
    base = load_program('edge_recover_anchor_base', config['generator']).load_policy()
    readout = load_program('edge_recover_anchor_rule', config['readout']).apply
    plugin = load_program('edge_recover_anchor_target', config['reference']['program'])
    rule = config['rule']
    weights = TASK / config['reference']['weights']['path']
    if hashlib.sha256(weights.read_bytes()).hexdigest() != config['reference']['weights']['sha256']:
        raise ValueError('Changed recovery policy')
    reference = plugin.load_policy(weights, device=torch.device('cpu'))

    @torch.inference_mode()
    def run(z, query, aux):
        observed = base.observations(z, query, aux)
        candidates, score = base.proposals(*observed)
        plan = reference(*observed)
        return torch.from_numpy(readout(torch.cat((candidates, plan[:, None]), dim=1).numpy(), score.sigmoid().numpy(), rule))

    return run
