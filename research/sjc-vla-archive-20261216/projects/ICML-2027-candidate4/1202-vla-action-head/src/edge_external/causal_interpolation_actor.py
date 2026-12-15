"""Extract the original fixed eligibility and blend one complete feasible plan."""

import json
from pathlib import Path
import sys

import numpy as np
import torch

TASK=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(TASK/'src/edge_target_explore'))
from anchor_actor import Actor as FixedBC
from bc_modes_actor import distance

BC=TASK/'runtime/edge-evening/policies/anchor-bc-mean-joint-a33/policy.json'
MAX_ALPHA=2/3
ORIGINAL_ALPHA=1/3
EPSILON=.008


def blend(hard,reference,alpha):
    a=np.asarray(alpha,dtype=np.float32)
    a=np.broadcast_to(a,hard.shape[:-2])
    w=np.stack((1-a,a),axis=-1)
    w=w/w.sum(-1,keepdims=True)
    pair=np.stack((hard,reference),axis=-3)
    xy=(pair[...,:2]*w[...,None,None]).sum(-3)
    sn=(np.sin(pair[...,2])*w[...,None]).sum(-2)
    cs=(np.cos(pair[...,2])*w[...,None]).sum(-2)
    return np.concatenate((xy,np.arctan2(sn,cs)[...,None]),axis=-1).astype(np.float32)


class Components(FixedBC):
    def __init__(self,checkpoint=BC):
        super().__init__(checkpoint)
        if self.rule['column']!='joint' or self.rule['epsilon']!=EPSILON or self.rule['alpha']!=ORIGINAL_ALPHA:
            raise ValueError('Changed frozen initial three-BC deployment actor')

    @torch.inference_mode()
    def endpoints(self,z,query,aux):
        x=self.model.observations(z,query,aux)
        proposals,logits=self.model.proposals(*x)
        separate=torch.stack([model(*x) for model in self.references],dim=1)
        mean=self.core.decode(self.core.encode(separate).mean(1)).numpy()
        p,c,s=proposals.numpy(),logits.sigmoid().numpy(),separate.numpy()
        rows=np.arange(len(p))
        utility=c.mean(-1)
        winner=utility.argmax(1)
        eligible=(c[rows,winner][:,None]-c).max(-1)<=EPSILON+1e-8
        cost=distance(p,mean[:,None])+1e-7*(1-utility)
        selected=np.where(eligible,cost,np.inf).argmin(1)
        fixed=p[rows,selected]
        pairs=np.stack([distance(s[:,i],s[:,j]) for i,j in ((0,1),(0,2),(1,2))],axis=1)
        data=np.column_stack((x[2].numpy(),fixed.reshape(len(p),-1),mean.reshape(len(p),-1),
              pairs,c[rows,winner],c[rows,selected],eligible.sum(1),
              distance(fixed,mean),distance(p[rows,winner],fixed))).astype(np.float32)
        return fixed,mean,data

    @torch.inference_mode()
    def __call__(self,z,query,aux):
        hard,direct,_=self.endpoints(z,query,aux)
        return torch.from_numpy(blend(hard,direct,ORIGINAL_ALPHA))


class BoundedAlpha(torch.nn.Module):
    def __init__(self,width):
        super().__init__()
        self.network=torch.nn.Sequential(torch.nn.Linear(width,32),torch.nn.GELU(),torch.nn.Linear(32,1))
        torch.nn.init.zeros_(self.network[-1].weight)
        torch.nn.init.zeros_(self.network[-1].bias)

    def forward(self, features):
        return MAX_ALPHA*self.network(features).sigmoid().squeeze(1)


class Adaptive(Components):
    def __init__(self,path):
        config=json.loads(Path(path).read_bytes())
        super().__init__(TASK/config['base']['path'])
        from hashlib import file_digest
        weights=TASK/config['weights']['path']
        for point,expected in ((weights,config['weights']['sha256']),
                               (TASK/config['base']['path'],config['base']['sha256'])):
            with point.open('rb') as handle:
                if file_digest(handle,'sha256').hexdigest()!=expected:
                    raise ValueError(f'Changed frozen scalar interpolation checkpoint {point}')
        data=torch.load(weights,map_location='cpu',weights_only=True)
        self.center=data['feature_center']
        self.scale=data['feature_scale']
        self.predict_alpha=BoundedAlpha(len(self.center)).eval()
        self.predict_alpha.load_state_dict(data['model'],strict=True)

    @torch.inference_mode()
    def __call__(self,z,query,aux):
        hard,direct,features=self.endpoints(z,query,aux)
        normalized=(torch.from_numpy(features)-self.center)/self.scale
        coefficient=self.predict_alpha(normalized).numpy()
        return torch.from_numpy(blend(hard,direct,coefficient))


def load_policy(checkpoint_path,device=None):
    return Adaptive(checkpoint_path)
