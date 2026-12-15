"""Frozen discrete near-optimal choice and differentiable existing pose interpolation."""

from pathlib import Path
import sys

import numpy as np
import torch

TASK=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(TASK/'src/edge_target_explore'),str(TASK/'src')]
from anchor_actor import Actor
from readout import apply
from direct_actor import trajectory_loss

BC=TASK/'runtime/edge-evening/policies/anchor-bc-mean-joint-a33/policy.json'
ALPHA=1/3
EPSILON=.008
RULE={'column':'joint','epsilon':EPSILON,'alpha':ALPHA}
ARMS=('teacher-reference','teacher-executed','recorded-reference','recorded-executed')


def legal(scores):
    utility=scores.mean(-1)
    best=utility.argmax(1)
    loss=(scores[np.arange(len(scores)),best][:,None]-scores).max(-1)
    return loss<=EPSILON+1e-8,1e-7*(1-utility)


def choose(poses, eligible, tie_cost, reference):
    delta=poses-reference[:,None]
    yaw=np.abs(np.arctan2(np.sin(delta[...,2]),np.cos(delta[...,2]))).mean(-1)
    cost=np.linalg.norm(delta[...,:2],axis=-1).mean(-1)+1.5*yaw+tie_cost
    return np.where(eligible,cost,np.inf).argmin(1)


def blend(selected,reference):
    a=reference.new_tensor(ALPHA)
    pair=torch.stack((selected,reference),dim=1)
    w=torch.stack((1-a,a))
    w=w/w.sum()
    xy=(pair[...,:2]*w[None,:,None,None]).sum(1)
    sn=(pair[...,2].sin()*w[None,:,None]).sum(1)
    cs=(pair[...,2].cos()*w[None,:,None]).sum(1)
    return torch.cat((xy,torch.atan2(sn,cs)[...,None]),dim=-1)


def averaged(core,references):
    return core.decode(core.encode(torch.stack(references,dim=1)).mean(1))


def output(poses,eligible,tie_cost,references,core):
    reference=averaged(core,references)
    # Resolve exactly the existing discrete slot, using real current predictions.
    choice=choose(poses,eligible,tie_cost,reference.detach().cpu().numpy())
    picked=torch.from_numpy(poses[np.arange(len(poses)),choice]).to(reference.device)
    issued=blend(picked,reference)
    return reference,issued,choice


def audit(poses,scores,reference,issued,slots):
    official=apply(np.concatenate((poses,reference[:,None]),axis=1),scores,RULE)
    hard=apply(np.concatenate((poses,reference[:,None]),axis=1),scores,{**RULE,'alpha':0.})
    if not np.array_equal(poses[np.arange(len(poses)),slots],hard):
        raise ValueError('Training computed different hard slots than the exact original B rule')
    delta=issued-official
    delta[...,2]=np.arctan2(np.sin(delta[...,2]),np.cos(delta[...,2]))
    error=float(np.max(np.abs(delta)))
    if error>8e-6:
        raise ValueError(f'Torch and actual online SE(2) blend differ by {error}')
    return error
