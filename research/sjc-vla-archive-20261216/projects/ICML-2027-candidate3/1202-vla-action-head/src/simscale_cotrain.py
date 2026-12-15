"""Matched SimScale co-training controls on the independent physical-action dictionary."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from clean_head import CleanConfig,CleanHead
from clean_train import Inputs,evaluate
from pack_labels import atomic_json
from train_head import atomic_checkpoint,seeded

ROOT=Path(__file__).resolve().parents[1]
FEATS=ROOT/'cache/simscale-prefix-v1'
SYN=ROOT/'cache/simscale-native-v1'
GEOMETRY=ROOT/'cache/clean-execution/geometry.npz'
RECIPES=('extra_real','synthetic_imitation','synthetic_native','synthetic_both')
SEEDS=(1202,1203,1204,1205)
GRID=[(k,s) for k in RECIPES for s in SEEDS]


class Synthetic:
    def __init__(self,device,smoke):
        if smoke:
            with np.load(SYN/'blocks/block-0000.npz') as z:
                eligible=z['ix']
                ids=z['ids']
                values=z['values']
        else:
            receipt=json.loads((SYN/'PASS.json').read_bytes())
            if receipt['rows']!=16384 or receipt['max_abs_error']>1.e-9:raise ValueError('Synthetic labels are incomplete')
            with np.load(SYN/'labels.npz') as z:
                if not np.array_equal(z['uid'],np.load(FEATS/'tokens.npy')):raise ValueError('Unaligned synthetic observations')
                eligible=z['ix']
                ids=z['ids']
                values=z['values']
        # The public recovery trajectories use a human-retrieval dictionary with
        # broader lineage. This baseline only learns from PDM-generated samples.
        part=np.load(FEATS/'parts.npy')[eligible]
        teacher=np.load(FEATS/'teachers.npy')[eligible]
        mask=(part=='fit')&(teacher=='pdm')
        ix=eligible[mask]
        if not len(ix) or (not smoke and len(ix)!=9216):raise ValueError('Unexpected synthetic source split')
        self.ids=torch.as_tensor(ids[mask].astype(np.int64),device=device)
        self.values=torch.as_tensor(values[mask],dtype=torch.float32,device=device)
        for k in ('prefix','aux','labels'):
            data=np.load(FEATS/(k+'.npy'),mmap_mode='r')[ix]
            setattr(self,k,torch.as_tensor(data,device=device))
    def __len__(self):return len(self.ids)


def extra_synthetic(model,data,ix,recipe):
    ids=data.ids[ix]
    _,prior,coarse,fine,anchors,_=model.decode(data.prefix[ix],data.aux[ix],ids,model.cfg.budget)
    if not torch.equal(anchors,torch.arange(ids.shape[1],device=ids.device).expand_as(ids)):
        raise ValueError('Dense synthetic supervision must cover the original candidate order')
    dist=(model.poses[None,:,:,:2]-data.labels[ix,None,:,:2]).square().sum(-1).clamp_min(1.e-9).sqrt().mean(-1)
    il=-(F.softmax(-dist/.6,dim=1)*F.log_softmax(prior,dim=1)).sum(1).mean()
    targets=data.values[ix]
    coarse_v2=torch.cat((coarse[:,:,:8],coarse[:,:,9:10]),dim=-1)
    fine_v2=torch.cat((fine[:,:,:8],fine[:,:,9:10]),dim=-1)
    feedback=F.binary_cross_entropy_with_logits(coarse_v2,targets)+F.binary_cross_entropy_with_logits(fine_v2,targets)
    if recipe=='synthetic_imitation':return .5*il
    if recipe=='synthetic_native':return feedback
    return .5*il+feedback


def fit(a):
    recipe,seed=GRID[a.rank]
    out=a.out/(recipe+f'-s{seed}')
    out.mkdir(parents=True,exist_ok=True)
    dev=torch.device('cuda:0')
    seeded(seed)
    bank=ROOT/'cache/clean_bank'
    limit=64 if a.smoke else None
    real=Inputs(ROOT/'cache/corpus-v1/TRAIN',bank,a.real_panel,dev,limit,expected='TRAIN')
    tune=Inputs(ROOT/'cache/corpus-v1/TUNE',bank,'TUNE-dev',dev,16 if a.smoke else None,expected='TUNE')
    synthetic=Synthetic(dev,a.smoke)
    if set(real.logs)&set(tune.logs):raise ValueError('Drive overlap')
    cfg=CleanConfig(geometry='executed',readout='dense',probe_selection='topk',width=a.width,budget=64)
    model=CleanHead(cfg,GEOMETRY,dev)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=.04)
    n=math.ceil(len(real)/a.batch_real)
    steps=n*a.epochs
    warm=max(1,min(200,steps//16))
    def lr(s):
        return (s+1)/warm if s<warm else .08+.92*.5*(1+math.cos(math.pi*(s-warm)/max(1,steps-warm)))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr)
    identity={'recipe':recipe,'seed':seed,'real_panel':a.real_panel,'real':len(real),'synthetic_available':len(synthetic),
              'epochs':a.epochs,'batch_real':a.batch_real,'batch_extra':a.batch_extra,'config':asdict(cfg),'smoke':a.smoke}
    start=time.monotonic()
    resume=out/'resume.pt'
    first=0
    history=[]
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=False)
        if state['identity']!=identity:raise ValueError('Training configuration changed')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['schedule'])
        history=state['history'];first=state['epoch']
    for e in range(first+1,a.epochs+1):
        seeded(seed+881*e)
        model.train()
        indices=torch.randperm(len(real),device=dev)
        base_total=extra_total=0.
        for ix in indices.split(a.batch_real):
            dataset=real if recipe=='extra_real' else synthetic
            j=torch.randint(len(dataset),(a.batch_extra,),device=dev)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                base_loss=model.losses(real.prefix[ix],real.aux[ix],real.labels[ix],real.ids[ix],real.values[ix])
                if recipe=='extra_real':
                    extra=model.losses(real.prefix[j],real.aux[j],real.labels[j],real.ids[j],real.values[j])
                else:extra=extra_synthetic(model,synthetic,j,recipe)
                loss=base_loss+(a.batch_extra/a.batch_real)*extra
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            optimizer.step();scheduler.step()
            base_total+=base_loss.detach()
            extra_total+=extra.detach()
        info={'epoch':e,'real_loss':float(base_total/n),'extra_loss':float(extra_total/n),'seconds':time.monotonic()-start}
        if not all(math.isfinite(v) for v in info.values()):raise FloatingPointError('Invalid co-training loss')
        history.append(info)
        atomic_json(out/'history.json',{'epochs':history})
        print(recipe,seed,info,flush=True)
        if e%4==0 or e==a.epochs:
            atomic_checkpoint(resume,{'identity':identity,'model':model.state_dict(),'optimizer':optimizer.state_dict(),
                                     'schedule':scheduler.state_dict(),'history':history,'epoch':e})
    target=out/'fixed.pt'
    atomic_checkpoint(target,{'model':model.state_dict(),'config':asdict(cfg),'seed':seed,'epoch':a.epochs,'identity':identity})
    result=[]
    for menu in ('menu','all'):
        path=out/(menu+'.npz')
        evaluate(model,tune,64,menu,out=path)
        result.append({'name':f'{recipe}-s{seed}--{menu}','path':str(path),'interval':.5,'checkpoint':str(target),'seed':seed})
    atomic_json(out/'PASS.json',{'status':'PASS','identity':identity,'policies':result,'seconds':time.monotonic()-start})


def launch(a):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(devices)!=16 or len(set(devices))!=16:raise ValueError('Expected sixteen devices')
    workers=[]
    for rank,device in enumerate(devices):
        log=(a.out/f'rank-{rank:02d}.log').open('a')
        cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(rank)]
        workers.append((subprocess.Popen(cmd,env={**os.environ,'CUDA_VISIBLE_DEVICES':device},stdout=log,stderr=subprocess.STDOUT),log))
    failures=[]
    for rank,(proc,log) in enumerate(workers):
        if proc.wait():failures.append(rank)
        log.close()
    if failures:raise RuntimeError(f'Failed co-training ranks {failures}')
    rows=[p for recipe,seed in GRID for p in json.loads((a.out/(recipe+f'-s{seed}')/'PASS.json').read_bytes())['policies']]
    atomic_json(a.out/'policies.json',{'policies':rows})
    atomic_json(a.out/'PASS.json',{'status':'PASS','runs':16,'policies':len(rows),'dev_rows':1577})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--rank',type=int)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--real-panel',choices=('TRAIN-20k','TRAIN-full'),default='TRAIN-20k')
    p.add_argument('--epochs',type=int,default=24)
    p.add_argument('--width',type=int,default=192)
    p.add_argument('--batch-real',type=int,default=96)
    p.add_argument('--batch-extra',type=int,default=32)
    a=p.parse_args()
    a.out=a.out.resolve()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.rank is None:launch(a)
    else:fit(a)
