"""Choose one of three actually evaluated complete commands on current causal information."""

from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


TASK=Path(__file__).resolve().parents[2]
BANK=('joint-e40-a00','six-hard-mean','v1-e25-a17')
CAMERAS=(2,7,10)
GEOMETRY=120
EXTRA=96
WIDTH=64
SEED=271829


def checked(item):
    p=TASK/item['path']
    with p.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=item['sha256']:
            raise ValueError('The same causal selector asset is required')
    return p


def load_module(name,path):
    spec=spec_from_file_location(name,path)
    m=module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def paths(committee,z,q,aux):
    r0={'column':'joint','epsilon':.004,'alpha':0.}
    r2={'column':'v1','epsilon':.0025,'alpha':1/6}
    each=committee(z,q,aux,{BANK[0]:r0,BANK[2]:r2},bc_control=True)
    return np.stack([each[k] for k in BANK],axis=1)


def combine_hard(manifest):
    p=manifest[:,:2]
    xy=p[...,:2].mean(axis=1)
    s=np.sin(p[...,2]).mean(axis=1)
    c=np.cos(p[...,2]).mean(axis=1)
    return np.concatenate((xy,np.where(np.hypot(s,c)>1e-8,np.arctan2(s,c),p[:,0,:,2])[...,None]),axis=-1)


@lru_cache(maxsize=4)
def projection(rows,cols,seed):
    rng=np.random.default_rng(seed)
    return torch.from_numpy((rng.standard_normal((rows,cols))/np.sqrt(rows)).astype(np.float32))


def extras(z,poses,aux):
    # Each of the three frozen current frontal images collects its own signed six spatial tokens.
    waypoints=torch.from_numpy(np.asarray(poses,dtype=np.float32))
    x,y,yaw=waypoints.unbind(-1)
    history=aux.float().clamp(-40,40)/10
    encoded=torch.stack((x/20,y/8,torch.sin(yaw),torch.cos(yaw)),dim=-1).flatten(1)
    geometry=torch.cat((encoded,history),dim=1)
    first=geometry.clamp(-5,5)
    available_geometry=torch.tanh(first@projection(GEOMETRY,EXTRA,SEED))
    frontal=z.view(-1,22,6,2048)[:,CAMERAS].float().mean(2)
    frontal=nn.functional.layer_norm(frontal,(2048,))
    available_vision=(frontal@projection(2048,32,SEED+1)).flatten(1)
    return first,available_geometry,available_vision


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.readout=nn.Sequential(nn.Linear(GEOMETRY+EXTRA,WIDTH),nn.LayerNorm(WIDTH),nn.GELU(),
                                   nn.Linear(WIDTH,2*len(BANK)))

    def forward(self,geometry,side):
        return self.readout(torch.cat((geometry,side),dim=1)).view(-1,2,len(BANK))


def choose(predict,rule):
    mode=rule['labels']
    baseline=rule['baseline']
    if mode=='hard':
        pred=predict.sigmoid().numpy()
    else:
        pred=predict.numpy()
    v1,idm=pred[:,0],pred[:,1]
    allowed=v1>=rule['expected_v1_floor']
    benefit=idm-idm[:,[baseline]]
    good=allowed & (benefit>=rule['estimated_idm_margin'])
    good[:,baseline]=True
    target=np.where(good,idm,-np.inf).argmax(1)
    return target


def load_policy(config_path,device=None):
    d=json.loads(Path(config_path).read_bytes())
    architecture=load_module('same_frozen_committee_for_selector',checked(d['committee_program']))
    committee=architecture.DrivoRCommittee(d['committee'])
    actors=[]
    for w in d['heads']:
        value=Head()
        value.load_state_dict(torch.load(checked(w),map_location='cpu',weights_only=True))
        actors.append(value.eval().requires_grad_(False))
    if len(actors)!=3:
        raise ValueError('Need the three training seeds registered for this complete readout')
    offset=torch.tensor(d['features']['mean'])
    scale=torch.tensor(d['features']['std'])

    @torch.inference_mode()
    def run(z,q,aux):
        commands=paths(committee,z,q,aux)
        geometry,proxy,visual=extras(z,commands,aux)
        side=proxy if d['features']['mode']=='geometry' else visual
        x=torch.cat((geometry,side),dim=1)
        normalized=(x-offset)/scale
        g,s=normalized.split((GEOMETRY,EXTRA),dim=1)
        estimate=torch.stack([p(g,s) for p in actors]).mean(0)
        pick=choose(estimate,d['rule'])
        return torch.from_numpy(commands[np.arange(len(commands)),pick])

    return run
