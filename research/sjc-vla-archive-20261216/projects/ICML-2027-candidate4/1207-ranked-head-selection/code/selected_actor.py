"""Exact ranked-pair readout with explicitly chosen original candidate and reference heads."""
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import torch

HOME=Path(__file__).resolve().parents[1]
PROJECT=HOME.parent
ORIGINAL=PROJECT/'1202-vla-action-head'
BASE=ORIGINAL/'runtime/edge-target-explore/human-same-anchor-ab/numeric-assets.json'
sys.path.insert(0,str(ORIGINAL/'delivery/edge-g2-ab-human'))
from run_shared import SharedForward, Readout

FIXED=(271011,271012)
CANDIDATES=(271071,271072,271073,271074)
REFERENCES=(270991,270992,270993)
RULES={'A':Readout(('v1',),.001,0).native(),'B':Readout(('v1','v2'),.008,1/3).native()}


def signature(path):
    path=Path(path)
    with path.open('rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
    return {'path':str(path),'sha256':sha}


def read(path):
    return json.loads(Path(path).read_bytes())


def selection():
    return {f'c{c}-r{r}':{'seeds':[*FIXED,c],'reference':r} for c,r in itertools.product(CANDIDATES,REFERENCES)}


def removals(gold):
    source=gold['seeds']
    return {f'p{n}-'+'.'.join(map(str,part)):{'seeds':list(part),'reference':gold['reference']}
            for n in (2,1) for part in itertools.combinations(source,n)}


class Actor:
    def __init__(self, configurations, device='cpu'):
        self.device=torch.device(device)
        witness=SharedForward(signature(BASE))
        self.net,self.geo=witness.ensemble,witness.geometry
        chosen=sorted({seed for cfg in configurations.values() for seed in cfg['seeds']})
        reference_sets=[cfg['reference'] if isinstance(cfg['reference'],list) else [cfg['reference']]
                        for cfg in configurations.values()]
        anchors=sorted({seed for block in reference_sets for seed in block})
        self.generators={key:self.net.generators[key].to(self.device) for key in chosen}
        self.refs={key:self.net.original.references[REFERENCES.index(key)].to(self.device) for key in anchors}
        self.configurations=configurations

    @torch.inference_mode()
    def bank(self,z,query,aux,roles):
        observations=self.net.original.model.observations(z.to(self.device),query.to(self.device),aux.to(self.device))
        refs={seed:head(*observations).cpu() for seed,head in self.refs.items()}
        generators={}
        for seed,head in self.generators.items():
            poses,logits=head(*observations)
            generators[seed]=poses.cpu().numpy(),logits.sigmoid().cpu().numpy()
        out=[]
        for role in roles:
            independent={}
            for config in self.configurations.values():
                ref=config['reference']
                refs_used=tuple(ref) if isinstance(ref,list) else (ref,)
                if refs_used not in independent:
                    encoded=self.net.core.encode(torch.stack([refs[index] for index in refs_used],dim=1))
                    point=self.net.core.decode(encoded.mean(1)).numpy()
                    independent[refs_used]={key:self.net.original.apply(np.concatenate((poses,point[:,None]),axis=1),prob,RULES[role])
                                            for key,(poses,prob) in generators.items()}
                commands=np.stack([independent[refs_used][seed] for seed in config['seeds']],axis=1)
                anchor,_=self.geo.medoid(commands)
                out.append(self.geo.se2_mean(commands,anchor))
        return np.stack(out,axis=1)


def load_policy(checkpoint_path, device=None):
    config=read(checkpoint_path)
    actor=Actor({'fixed':config},'cpu')
    def infer(z,query,aux):
        return torch.from_numpy(actor.bank(z,query,aux,(config['role'],))[:,0])
    return infer
