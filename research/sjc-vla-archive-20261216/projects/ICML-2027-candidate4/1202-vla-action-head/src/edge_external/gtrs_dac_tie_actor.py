"""Use one distilled continuous DAC head inside the original BC-supported tie set."""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

TASK = Path(__file__).resolve().parents[2]
NAME = 'bc-mean-joint-gtrs-dac-tiebreak'
BASE = 'bc-mean-joint-a33'
RULE = {'deployed_joint_epsilon':.008, 'unchanged_bc_pull':1/3,
        'from_original_max_score_abs_diff':.002, 'from_original_max_proposal_xy_m':.5,
        'from_original_max_proposal_yaw_rad':.10, 'minimum_student_pair_margin':.10}


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    imported=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(imported)
    return imported


class Reader:
    def __init__(self, checkpoint_path):
        config=json.loads(Path(checkpoint_path).read_text())
        if config['rule']!=RULE:
            raise ValueError('The conservatively frozen source rule changed')
        for path, expected in config['identity'].items():
            if sha(TASK/path)!=expected:
                raise ValueError(f'Changed frozen deployment input {path}')
        actor = config['base']
        original = module('gtrs_dac_original_bc',TASK/actor['program'])
        self.original = original.load_policy(TASK/actor['configuration'])
        if (len(self.original.references)!=3 or self.original.rule!={'column':'joint','epsilon':.008,'alpha':1/3,'reference':'bc-mean'}):
            raise ValueError('Need exact old three-BC actor')
        states = torch.load(TASK/config['student'],weights_only=True,map_location='cpu')
        self.net = torch.nn.Sequential(torch.nn.Linear(224,32),torch.nn.GELU(),torch.nn.Linear(32,1))
        self.net.load_state_dict(states['weights'],strict=True)
        self.net.eval().requires_grad_(False)
        self.mean,self.std=states['mean'],states['std']

    @torch.inference_mode()
    def details(self,z,q,aux):
        original=self.original
        core=original.core
        inputs=original.model.observations(z,q,aux)
        hidden=[]

        def keep(_layer,args):
            hidden.append(args[0].detach())

        handle=original.model.proposals.value.register_forward_pre_hook(keep)
        try:
            proposals,logits=original.model.proposals(*inputs)
        finally:
            handle.remove()
        if len(hidden)!=1 or hidden[0].shape[-1]!=224:
            raise ValueError('The physical proposal no longer exposes the exact fitted critic input')
        criterion=self.net((hidden[0]-self.mean)/self.std).squeeze(-1).numpy()
        score=logits.sigmoid().numpy()
        proposals=proposals.numpy()
        bcs=torch.stack([head(*inputs) for head in original.references],dim=1)
        ref=core.decode(core.encode(bcs).mean(1)).numpy()
        full=np.concatenate((proposals,ref[:,None]),axis=1)
        baseline=original.apply(full,score,original.rule)
        mean=score.mean(-1)
        row=np.arange(len(proposals))
        winner=mean.argmax(1)
        difference=(score[row,winner][:,None]-score).max(-1)
        support=difference<=RULE['deployed_joint_epsilon']+1e-8
        offset=proposals-ref[:,None]
        angles=offset[...,2]
        close=np.linalg.norm(offset[...,:2],axis=-1).mean(-1)+1.5*np.abs(np.arctan2(np.sin(angles),np.cos(angles))).mean(-1)
        initial=np.where(support,close+1e-7*(1-mean),np.inf).argmin(1)
        near=proposals-proposals[row,initial][:,None]
        heading=np.abs(np.arctan2(np.sin(near[...,2]),np.cos(near[...,2]))).max(-1)
        plan_dist=np.linalg.norm(near[...,:2],axis=-1).max(-1)
        score_dist=np.abs(score-score[row,initial][:,None]).max(-1)
        eligible=(support & (heading<=RULE['from_original_max_proposal_yaw_rad'])
                  & (plan_dist<=RULE['from_original_max_proposal_xy_m'])
                  & (score_dist<=RULE['from_original_max_score_abs_diff']))
        trial=np.where(eligible,criterion,-np.inf).argmax(1)
        new=np.where(criterion[row,trial]-criterion[row,initial]>=RULE['minimum_student_pair_margin'],trial,initial)
        result=baseline.copy()
        changes=new!=initial
        pair=np.stack((proposals[row,new],ref),axis=1)
        fraction=np.full(len(proposals),RULE['unchanged_bc_pull'],dtype=np.float32)
        weight=np.column_stack((1-fraction,fraction))
        weight=weight/weight.sum(1,keepdims=True)
        xy=(pair[...,:2]*weight[:,:,None,None]).sum(1)
        sine=(np.sin(pair[...,2])*weight[:,:,None]).sum(1)
        cosine=(np.cos(pair[...,2])*weight[:,:,None]).sum(1)
        moves=np.concatenate((xy,np.arctan2(sine,cosine)[:,:,None]),axis=-1).astype(np.float32)
        if not np.array_equal(moves[~changes],baseline[~changes]):
            raise ValueError('Nominal same-slot route changed the original interpolation')
        result[changes]=moves[changes]
        return {'poses':result,'baseline':baseline,'old_slot':initial,'new_slot':new,
                'allowed':eligible.sum(1),'margin':criterion[row,new]-criterion[row,initial]}

    def __call__(self,z,q,aux):
        return torch.from_numpy(self.details(z,q,aux)['poses'])


def load_policy(checkpoint_path,device=None):
    return Reader(checkpoint_path)
