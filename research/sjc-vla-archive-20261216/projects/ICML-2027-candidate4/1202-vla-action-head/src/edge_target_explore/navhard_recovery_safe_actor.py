"""Replace only the original fourth recovery choice with a same-observation hard output."""

import json
from pathlib import Path

import numpy as np
import torch

from navhard_selector_actor import checked
from offset_recovery_fourth_actor import FourBank, RecoveryPolicy, choices, features

MODES=("fixed-six-BC-if-recovery","recovery-anchor-hard")


class RecoveryHardBank(FourBank):
    @torch.inference_mode()
    def all(self,z,q,aux,want_anchored):
        source=self.same_six
        e=source.core
        observed=e.original.model.observations(z,q,aux)
        direct=e.core.decode(e.core.encode(torch.stack([head(*observed) for head in e.original.model.direct],dim=1)).mean(1)).numpy()
        bc=e.core.decode(e.core.encode(torch.stack([head(*observed) for head in e.original.references],dim=1)).mean(1)).numpy()
        recorded=self.recovery(z,q,aux).numpy()
        candidates=[[],[],[]]
        alternative=[]
        for head in e.generators.values():
            poses,score=head(*observed)
            raw=poses.numpy()
            votes=score.sigmoid().numpy()
            pool=np.concatenate((raw,direct[:,None]),axis=1)
            candidates[0].append(source.apply(pool,votes,{"column":"joint","epsilon":.004,"alpha":0.}))
            candidates[1].append(source.backend.within_head(raw,votes,bc))
            candidates[2].append(source.apply(pool,votes,{"column":"v1","epsilon":.0025,"alpha":1/6}))
            if want_anchored:
                alternative.append(source.backend.within_head(raw,votes,recorded))

        def mean(trajectories):
            paths=np.stack(trajectories,axis=1)
            chosen,_=source.backend.medoid(paths)
            return source.backend.se2_mean(paths,chosen)
        commands=np.stack([*(mean(x) for x in candidates),recorded],axis=1)
        anchored=mean(alternative) if want_anchored else None
        return commands,anchored


class RecoverySafe:
    def __init__(self,config_path):
        definition=json.loads(Path(config_path).read_bytes())
        signed=checked(definition["original_recorder"])
        config=json.loads(signed.read_bytes())
        self.bank=RecoveryHardBank(config)
        self.selector=RecoveryPolicy(signed,bank=self.bank)
        self.active=definition["mode"]
        if self.active not in MODES:
            raise ValueError("This ablation only changes the original recovery choice")

    @torch.inference_mode()
    def __call__(self,z,q,aux):
        full,anchored=self.bank.all(z,q,aux,self.active==MODES[1])
        selected=choices(self.selector.evidence(features(z,full,aux)),self.selector.rule)
        rows=np.arange(len(selected))
        if self.active==MODES[0]:
            plan=full[rows,np.where(selected==3,1,selected)]
        else:
            plan=np.where((selected==3)[:,None,None],anchored,full[rows,selected])
        return torch.from_numpy(plan)


def load_policy(path,device=None):
    return RecoverySafe(path)
