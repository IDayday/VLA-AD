"""Use identical six-head geometry and the preregistered two score-layer substitutions."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from navhard_anchor_factorial_actor import Factorial, blend
from navhard_selector_actor import checked

SEEDS=(271011,271012,271071,271072,271073,271074)
GRID={"00":(False,False),"10":(True,False),"01":(False,True),"11":(True,True)}
RULES={"bc08":{"epsilon":.008,"drivor_weight":0.},
       "half04":{"epsilon":.004,"drivor_weight":.5}}
NAMES=tuple(f"{law}-{variant}" for law in RULES for variant in GRID)


class ScorerFactorial:
    def __init__(self,signed):
        box=Factorial(signed["original_assets"])
        self.backend=box.backend
        self.net=box.network
        self.substitute={}
        self.nonvalue_counts={}
        for seed in SEEDS[:2]:
            proposal=self.net.generators[seed]
            alternate=torch.load(checked(signed["original_soft_scores"][str(seed)]),weights_only=True,map_location="cpu")
            current=proposal.state_dict()
            if set(current)!=set(alternate):
                raise ValueError("The same generator must supply the two frozen scoring functions")
            physical=[k for k in current if not k.startswith("value.")]
            if any(not torch.equal(current[k],alternate[k]) for k in physical):
                raise ValueError("The original scoring checkpoint also changed a physical proposal parameter")
            score={k.removeprefix("value."):value for k,value in alternate.items() if k.startswith("value.")}
            module=deepcopy(proposal.value)
            module.load_state_dict(score,strict=True)
            self.substitute[seed]=module.eval().requires_grad_(False)
            self.nonvalue_counts[seed]=len(physical)

    def both(self,seed,head,inputs):
        if seed not in self.substitute:
            raw,conf=head(*inputs)
            return raw.numpy(),(conf.sigmoid().numpy(),)*2
        value_input=[]
        def observe(_layer,values):
            value_input.append(values[0])
        hook=head.value.register_forward_pre_hook(observe)
        try:
            pose,default=head(*inputs)
        finally:
            hook.remove()
        if len(value_input)!=1:
            raise ValueError("Expected exactly one original score-only projection")
        soft=self.substitute[seed](value_input[0])
        return pose.numpy(),(default.sigmoid().numpy(),soft.sigmoid().numpy())

    @torch.inference_mode()
    def __call__(self,z,q,aux,names=NAMES):
        net=self.net
        x=net.original.model.observations(z,q,aux)
        bc=net.core.decode(net.core.encode(torch.stack([head(*x) for head in net.original.references],dim=1)).mean(1)).numpy()
        direct=net.core.decode(net.core.encode(torch.stack([head(*x) for head in net.original.model.direct],dim=1)).mean(1)).numpy()
        references={name:blend(bc,direct,rule["drivor_weight"]) for name,rule in RULES.items()}
        slots={name:[] for name in names}
        commands={name:[] for name in names}
        rows=np.arange(len(z))
        for index,(seed,head) in enumerate(net.generators.items()):
            poses,probabilities=self.both(seed,head,x)
            geometry={}
            for law,reference in references.items():
                delta=poses-reference[:,None]
                yaw=np.abs(np.arctan2(np.sin(delta[...,2]),np.cos(delta[...,2]))).mean(-1)
                geometry[law]=np.linalg.norm(delta[...,:2],axis=-1).mean(-1)+1.5*yaw
            for name in names:
                law,config=name.split("-")
                use=int(index<2 and GRID[config][index])
                vote=probabilities[use]
                utility=vote.mean(-1)
                winner=utility.argmax(1)
                loss=(vote[rows,winner][:,None]-vote).max(-1)
                cost=geometry[law]+1e-7*(1-utility)
                selected=np.where(loss<=RULES[law]["epsilon"]+1e-8,cost,np.inf).argmin(1)
                slots[name].append(selected)
                commands[name].append(poses[rows,selected])
        final={}
        for name,v in commands.items():
            bank=np.stack(v,axis=1)
            center,_=self.backend.medoid(bank)
            final[name]=self.backend.se2_mean(bank,center)
        return final,{name:np.stack(v,axis=1) for name,v in slots.items()}


def load_policy(config_path,device=None):
    config=json.loads(Path(config_path).read_text())
    name=config["name"]
    if name not in NAMES:
        raise ValueError("Unknown two-scorer substitution")
    shared=ScorerFactorial(json.loads(checked(config["frozen"]).read_text()))
    def actor(z,q,aux):
        return torch.from_numpy(shared(z,q,aux,(name,))[0][name])
    return actor
