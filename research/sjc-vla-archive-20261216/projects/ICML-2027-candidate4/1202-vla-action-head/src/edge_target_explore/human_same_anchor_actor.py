"""Use B's exact three recorded-BC references for each v1-specialized six-head action."""

import json
from pathlib import Path

import numpy as np
import torch

from human_anchor_assets import load_ensemble
from navhard_selector_actor import checked

EPS={"e10":.001,"e25":.0025,"e40":.004}
ALPHA={"a00":0.,"a08":1/12,"a17":1/6,"a33":1/3}
RULES={f"{e}-{a}":{"column":"v1","epsilon":epsilon,"alpha":alpha} for e,epsilon in EPS.items() for a,alpha in ALPHA.items()}
INITIAL=tuple(k for k in RULES if not k.endswith("a33"))
ADDITIONAL=tuple(k for k in RULES if k.endswith("a33"))


class HumanAnchor:
    def __init__(self,signed):
        self.weights,self.backend=load_ensemble(signed["numeric_only"])
        self.apply=self.weights.original.apply

    @torch.inference_mode()
    def __call__(self,z,query,aux,keys=INITIAL,audit=False):
        net=self.weights
        inp=net.original.model.observations(z,query,aux)
        three=torch.stack([bc(*inp) for bc in net.original.references],dim=1)
        reference=net.core.decode(net.core.encode(three).mean(1)).numpy()
        outputs={k:[] for k in keys}
        audit_counts=[]
        rows=np.arange(len(z))
        for proposal in net.generators.values():
            raw,logit=proposal(*inp)
            pose,score=raw.numpy(),logit.sigmoid().numpy()
            union=np.concatenate((pose,reference[:,None]),axis=1)
            for name in keys:
                outputs[name].append(self.apply(union,score,RULES[name]))
            if audit:
                v1=score[...,0]
                best=v1.argmax(1)
                loss=v1[rows,best][:,None]-v1
                difference=pose-reference[:,None]
                yaw=np.abs(np.arctan2(np.sin(difference[...,2]),np.cos(difference[...,2]))).mean(-1)
                dist=np.linalg.norm(difference[...,:2],axis=-1).mean(-1)+1.5*yaw+1e-7*(1-v1)
                audit_counts.append({
                    e:np.where(loss<=eps+1e-8,dist,np.inf).argmin(1)!=best for e,eps in EPS.items()
                })
        plans={}
        for name,candidate in outputs.items():
            six=np.stack(candidate,axis=1)
            representative,_=self.backend.medoid(six)
            plans[name]=self.backend.se2_mean(six,representative)
        return plans,{k:np.stack([r[k] for r in audit_counts],axis=1) for k in EPS} if audit else {}


def load_policy(config_path,device=None):
    load=json.loads(Path(config_path).read_bytes())
    name=load["actor"]
    if load["rule"]!=RULES[name]:
        raise ValueError("The same human-recorded reference policy requires its exact v1 rule")
    actor=HumanAnchor(json.loads(checked(load["frozen"]).read_text()))
    def run(z,q,aux):
        return torch.from_numpy(actor(z,q,aux,(name,))[0][name])
    return run
