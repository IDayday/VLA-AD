"""Score fixed six-head candidates once and choose via globally mixed behavior references."""

import json
from pathlib import Path

import numpy as np
import torch

from navhard_selector_actor import checked,load_module

LEVELS=(0.,.25,.5,.75,1.)
EPS={"e40":.004,"e80":.008}
RULES={f"{key}-d{int(w*100):03}":{"epsilon":e,"drivor_reference_weight":w,"alpha":0.}
       for key,e in EPS.items() for w in LEVELS}


def blend(bc,direct,w):
    if w==0:
        return bc
    if w==1:
        return direct
    xy=(1-w)*bc[...,:2]+w*direct[...,:2]
    a,b=bc[...,2],direct[...,2]
    s=(1-w)*np.sin(a)+w*np.sin(b)
    c=(1-w)*np.cos(a)+w*np.cos(b)
    backup=a if w<=.5 else b
    yaw=np.where(np.hypot(s,c)>1e-8,np.arctan2(s,c),backup)
    return np.concatenate((xy,yaw[...,None]),axis=-1).astype(np.float32)


class Factorial:
    def __init__(self,assets):
        loc=checked(assets["ensemble_config"])
        src=checked(assets["ensemble_actor"])
        definition=json.loads(loc.read_bytes())
        freeze=checked({"path":definition["freeze"],"sha256":definition["freeze_sha256"]})
        self.backend=load_module("same_six_frozen_reference_factorial",src)
        self.network=self.backend.Ensemble(freeze)

    @torch.inference_mode()
    def __call__(self,z,q,aux,choices=RULES):
        net=self.network
        x=net.original.model.observations(z,q,aux)
        bc=net.core.decode(net.core.encode(torch.stack([head(*x) for head in net.original.references],dim=1)).mean(1)).numpy()
        direct=net.core.decode(net.core.encode(torch.stack([head(*x) for head in net.original.model.direct],dim=1)).mean(1)).numpy()
        weights={r["drivor_reference_weight"] for r in choices.values()}
        references={w:blend(bc,direct,w) for w in weights}
        outputs={k:[] for k in choices}
        rows=np.arange(len(z))
        for head in net.generators.values():
            plan,score=head(*x)
            p=plan.numpy()
            s=score.sigmoid().numpy()
            utility=s.mean(-1)
            head_winner=utility.argmax(1)
            loss=(s[rows,head_winner][:,None]-s).max(-1)
            allowed={r["epsilon"]:loss<=r["epsilon"]+1e-8 for r in choices.values()}
            cost={}
            for w,ref in references.items():
                delta=p-ref[:,None]
                yaw=np.abs(np.arctan2(np.sin(delta[...,2]),np.cos(delta[...,2]))).mean(-1)
                cost[w]=np.linalg.norm(delta[...,:2],axis=-1).mean(-1)+1.5*yaw+1e-7*(1-utility)
            for name,rule in choices.items():
                slot=np.where(allowed[rule["epsilon"]],cost[rule["drivor_reference_weight"]],np.inf).argmin(1)
                outputs[name].append(p[rows,slot])
        result={}
        for name,paths in outputs.items():
            heads=np.stack(paths,axis=1)
            center,_=self.backend.medoid(heads)
            result[name]=self.backend.se2_mean(heads,center)
        return result


def load_policy(config_path,device=None):
    config=json.loads(Path(config_path).read_bytes())
    name=config["mode"]
    if config["rule"]!=RULES[name]:
        raise ValueError("Changed preregistered hard command parameters")
    actor=Factorial(config["same_six_sources"])
    def predict(z,q,aux):
        return torch.from_numpy(actor(z,q,aux,{name:RULES[name]})[name])
    return predict
