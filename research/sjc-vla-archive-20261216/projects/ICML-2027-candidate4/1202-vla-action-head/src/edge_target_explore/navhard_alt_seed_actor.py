"""Load a frozen single alternate proposal seed with its own scores and DrivoR reference."""

import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import torch


TASK = Path(__file__).resolve().parents[2]


def checked(asset):
    file = TASK / asset['path']
    with file.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != asset['sha256']:
            raise ValueError('Frozen alternate single-proposal weight changed')
    return file


def module(name, file):
    spec = spec_from_file_location(name, file)
    obj = module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


class Actor:
    def __init__(self, policy):
        config = json.loads(Path(policy).read_bytes())
        if config['rule'] != {'column':'joint','epsilon':.008,'alpha':1/3} or config['candidate_seed']!=271074:
            raise ValueError('Only the existing native-qualified seed 271074 readout is registered')
        base=module('alternate_drivor_direct_source',checked(config['base_head']))
        self.core=base.core
        self.model=base.load_policy()
        self.apply=module('alternate_original_seed_readout',checked(config['readout'])).apply
        self.rule=config['rule']
        state=torch.load(checked(config['source_scorer_and_proposals']),map_location='cpu',weights_only=True)
        self.proposal=self.core.ProposalHead(state['motion_templates'])
        self.proposal.load_state_dict(state,strict=True)
        self.proposal.eval().requires_grad_(False)

    @torch.inference_mode()
    def __call__(self,z,query,aux):
        x=self.model.observations(z,query,aux)
        candidates,scores=self.proposal(*x)
        samples=torch.stack([head(*x) for head in self.model.direct],dim=1)
        reference=self.core.decode(self.core.encode(samples).mean(1))
        return torch.from_numpy(self.apply(torch.cat((candidates,reference[:,None]),dim=1).numpy(),scores.sigmoid().numpy(),self.rule))


def load_policy(checkpoint_path,device=None):
    return Actor(checkpoint_path)
