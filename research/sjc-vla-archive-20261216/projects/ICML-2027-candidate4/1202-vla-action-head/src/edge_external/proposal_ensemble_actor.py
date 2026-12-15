"""Fuse complete behavior-anchored outputs from six independently trained G2 proposal heads."""

import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import numpy as np
import torch

TASK = Path(__file__).resolve().parents[2]
SEEDS = (271011,271012,271071,271072,271073,271074)
RULE = {'column':'joint','epsilon':.008,'alpha':1/3,'reference':'bc-mean'}
MODES = ('proposal-ensemble-se2-mean','proposal-ensemble-medoid','proposal-ensemble-hard-medoid')


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def load_module(label,path):
    spec = spec_from_file_location(label,path)
    value = module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def within_head(poses,score,reference):
    rows = np.arange(len(poses))
    score_mean = score.mean(-1)
    best = score_mean.argmax(1)
    loss = (score[rows,best][:,None]-score).max(-1)
    offset = poses-reference[:,None]
    yaw = offset[...,2]
    distance = np.linalg.norm(offset[...,:2],axis=-1).mean(-1)+1.5*np.abs(np.arctan2(np.sin(yaw),np.cos(yaw))).mean(-1)
    slot = np.where(loss <= RULE['epsilon']+1e-8, distance+1e-7*(1-score_mean),np.inf).argmin(1)
    return poses[rows,slot]


def medoid(plans):
    delta = plans[:,:,None]-plans[:,None,:]
    yaw = delta[...,2]
    length = np.linalg.norm(delta[...,:2],axis=-1)+1.5*np.abs(np.arctan2(np.sin(yaw),np.cos(yaw)))
    chosen = length.mean(-1).sum(-1).argmin(1)
    return plans[np.arange(len(plans)),chosen],chosen


def se2_mean(plans, representative):
    xy = plans[...,:2].mean(axis=1)
    s = np.sin(plans[...,2]).mean(axis=1)
    c = np.cos(plans[...,2]).mean(axis=1)
    heading = np.where(np.hypot(s,c)>1e-8,np.arctan2(s,c),representative[...,2])
    return np.concatenate((xy,heading[...,None]),axis=-1).astype(np.float32)


class Ensemble:
    def __init__(self, freeze):
        document = json.loads(Path(freeze).read_text())
        if tuple(document['seeds'])!=SEEDS or document['rule']!=RULE:
            raise ValueError('Changed registered generator seeds or common behavior readout')
        for path,value in document['dependencies'].items():
            if digest(TASK/path)!=value:
                raise ValueError(f'Changed frozen ensemble dependency {path}')
        old = document['reference']
        implementation = load_module('g2_ensemble_reference', TASK/old['plugin'])
        self.original = implementation.load_policy(TASK/old['checkpoint'])
        self.core = self.original.core
        self.generators = {SEEDS[0]:self.original.model.proposals}
        for seed in SEEDS[1:]:
            record = document['generators'][str(seed)]
            generation = torch.load(TASK/record['generator']['path'],weights_only=True,map_location='cpu')
            scorer = generation if record['generator']==record['scorer'] else torch.load(
                TASK/record['scorer']['path'],weights_only=True,map_location='cpu')
            if set(generation)!=set(scorer) or any(not torch.equal(value,scorer[k]) for k,value in generation.items() if not k.startswith('value.')):
                raise ValueError(f'The recorded scorer does not belong to the {seed} generator')
            head = self.core.ProposalHead(scorer['motion_templates'])
            head.load_state_dict(scorer,strict=True)
            self.generators[seed]=head.eval().requires_grad_(False)

    def group(self, inputs, reference, rule):
        values, hard = [],[]
        for head in self.generators.values():
            poses,scores = head(*inputs)
            prob = scores.sigmoid().numpy()
            moves = poses.numpy()
            raw = within_head(moves,prob,reference)
            hard.append(raw)
            values.append(self.original.apply(np.concatenate((moves,reference[:,None]),axis=1),prob,rule))
        return np.stack(values,axis=1),np.stack(hard,axis=1)

    @torch.inference_mode()
    def automatic(self,z,query,aux):
        inputs = self.original.model.observations(z,query,aux)
        refs = torch.stack([head(*inputs) for head in self.original.references],dim=1)
        direct = self.core.decode(self.core.encode(refs).mean(1)).numpy()
        straight, hard = self.group(inputs,direct,RULE)
        center,index = medoid(straight)
        hard_center, hard_index = medoid(hard)
        return {'baseline':straight[:,0],MODES[0]:se2_mean(straight,center),MODES[1]:center, MODES[2]:hard_center}, straight, index, hard_index


def load_policy(checkpoint_path,device=None):
    config = json.loads(Path(checkpoint_path).read_text())
    if config['mode'] not in MODES or digest(TASK/config['freeze']) != config['freeze_sha256']:
        raise ValueError('Unknown or changed frozen ensemble policy')
    model = Ensemble(TASK/config['freeze'])

    def predict(z,q,aux):
        return torch.from_numpy(model.automatic(z,q,aux)[0][config['mode']])

    return predict
