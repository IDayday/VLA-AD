"""Evaluate independently trained value modules on one frozen generator's candidate bank."""
import itertools
from pathlib import Path
import sys

import numpy as np
import torch

HOME = Path(__file__).resolve().parents[1]
PRIOR = HOME.parent / '1207-ranked-head-selection'
sys.path.insert(0, str(PRIOR / 'code'))
from selected_actor import BASE, ORIGINAL, REFERENCES, RULES, SharedForward, read, signature

SCORERS = (271011, 271012, 271072)
REFERENCE = 270993


def config(generator, scorers):
    return {'generator':generator, 'scorers':list(scorers), 'reference':REFERENCE}


def candidates():
    return {f'g{seed}':config(seed,SCORERS) for seed in SCORERS}


def removals(generator):
    return {f'p{n}-'+'.'.join(map(str,group)):config(generator,group)
            for n in (2,1) for group in itertools.combinations(SCORERS,n)}


class SharedScorers:
    def __init__(self, configs, device='cpu'):
        self.device = torch.device(device)
        model = SharedForward(signature(BASE))
        self.net, self.geo = model.ensemble, model.geometry
        self.configs = configs
        if not configs or any(c['reference']!=REFERENCE or c['generator'] not in SCORERS
                              or not c['scorers'] or not set(c['scorers']).issubset(SCORERS) for c in configs.values()):
            raise ValueError('Unexpected geometry, scorers or reference')
        gen_seeds=sorted({c['generator'] for c in configs.values()})
        score_seeds=sorted({s for c in configs.values() for s in c['scorers']})
        self.generators={seed:self.net.generators[seed].to(self.device) for seed in gen_seeds}
        self.values={seed:self.net.generators[seed].value.to(self.device) for seed in score_seeds}
        self.reference=self.net.original.references[REFERENCES.index(REFERENCE)].to(self.device)
        self.captured = None
        for generator in self.generators.values():
            generator.value.register_forward_pre_hook(self.capture)

    def capture(self, _, args):
        self.captured, = args

    def observe(self,z,query,aux):
        return tuple(t.to(self.device) for t in self.net.original.model.observations(z,query,aux))

    def generate(self,seed,observations):
        self.captured=None
        poses,own=self.generators[seed](*observations)
        features=self.captured
        self.captured=None
        if features is None or features.shape[:2]!=poses.shape[:2]:
            raise ValueError('The original value-layer input changed')
        return poses,features,own

    @torch.inference_mode()
    def bank(self,z,query,aux,roles):
        inputs=self.observe(z,query,aux)
        ref=self.net.core.decode(self.net.core.encode(self.reference(*inputs)).unsqueeze(1).mean(1)).cpu().numpy()
        trajectories={}
        for seed in self.generators:
            scores={s for c in self.configs.values() if c['generator']==seed for s in c['scorers']}
            poses,features,own=self.generate(seed,inputs)
            bank=np.concatenate((poses.cpu().numpy(),ref[:,None]),axis=1)
            for scorer in sorted(scores):
                logits=own if seed==scorer else self.values[scorer](features).float()
                prob=logits.sigmoid().cpu().numpy()
                for role in roles:
                    trajectories[role,seed,scorer]=self.net.original.apply(bank,prob,RULES[role])
            self.captured=None
        final=[]
        for role in roles:
            for c in self.configs.values():
                picked=np.stack([trajectories[role,c['generator'],s] for s in c['scorers']],axis=1)
                anchor,_=self.geo.medoid(picked)
                final.append(self.geo.se2_mean(picked,anchor))
        return np.stack(final,axis=1)


def load_policy(checkpoint_path, device=None):
    row=read(checkpoint_path)
    method=SharedScorers({'policy':row})

    def infer(z,query,aux):
        return torch.from_numpy(method.bank(z,query,aux,(row['role'],))[:,0])

    return infer
