"""Fit continuous-action value, matched counterfactual joint and joint-risk controls."""
import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from pack_labels import atomic_json
from paired_motion_head import PairedMotionHead,physical_bank
from residual_panel import BASE,ROOT,read,sha
from train_head import seeded,atomic_checkpoint

RECIPES=('cut','bern','endpoint','shuffle')
SEEDS=(1202,1203,1204,1205)
EXPERIMENT=[(method,seed) for method in RECIPES for seed in SEEDS]


def to(a,device):
    return torch.as_tensor(a,device=device)


@dataclass
class Data:
    prefix:torch.Tensor
    aux:torch.Tensor
    bank:torch.Tensor
    look:torch.Tensor
    fit:np.ndarray
    evaluation:np.ndarray
    native:torch.Tensor
    gate:torch.Tensor
    expert:torch.Tensor
    cols:list
    permutation:torch.Tensor

    def features(self,rows):
        return self.prefix[rows],self.aux[rows],self.bank[self.look[rows]]


def dataset(folder,device,smoke):
    rc=read(folder/'PASS.json')
    if rc['status']!='PASS' or sha(folder/'supervision.npz')!=rc['sha256']:
        raise ValueError('Unverified local physical fields')
    with np.load(folder/'supervision.npz') as z:
        rows=z['rows'];ids=z['action'];roles=z['role'];cols=z['outcome_columns'].tolist()
        fit=np.flatnonzero(roles=='fit');evaluation=np.flatnonzero(roles!='fit')
        if smoke:fit=evaluation=np.arange(len(rows))
        if not smoke and (len(fit),len(evaluation))!=(6144,2048):raise ValueError('Wrong split size')
        native=z['native'][fit];gate=z['gate'][:,:,0][fit].astype(np.float32)
        expert=z['expert_distance'][fit]
    features,look=physical_bank(ids)
    corpus=ROOT/'cache/corpus-v1/TRAIN'
    prefix=np.load(corpus/'prefix.npy',mmap_mode='r')[rows]
    aux=np.load(corpus/'aux.npy',mmap_mode='r')[rows]
    speed=aux[fit,16]
    group=np.digitize(speed,[0,3,7,12])*10+np.digitize(gate.mean(-1),[.25,.5,.75])
    rng=np.random.default_rng(20261202)
    permutation=np.arange(len(fit))
    for level in np.unique(group):
        at=rng.permutation(np.flatnonzero(group==level))
        permutation[at]=np.roll(at,1)
    return Data(to(prefix,device),to(aux,device),to(features,device),to(look,device),fit,evaluation,
                to(native,device),to(gate,device),to(expert,device),cols,to(permutation,device))


@torch.inference_mode()
def predictions(model,data,device,indices,reference=84,batch=64):
    model.eval();chunks={}
    for start in range(0,len(indices),batch):
        rows=to(indices[start:start+batch],device)
        b=torch.full((len(rows),),reference,device=device,dtype=torch.long)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred=model.encode(*data.features(rows));parts=model.risk(pred,b)
        scores=pred['raw'].sigmoid()[:,:,data.cols]
        table={'q':scores.mean(-1),'q1':scores[:,:,0],'q2':scores[:,:,1],'expert':pred['expert'],
               'best':pred['best'],'marginal':pred['gate'],**parts['risk']}
        for name,x in table.items():chunks.setdefault(name,[]).append(x.cpu().numpy())
    return {k:np.concatenate(items) for k,items in chunks.items()}


def fit(a,rank):
    recipe,seed=EXPERIMENT[rank]
    device=torch.device('cuda:0')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    folder=BASE/('learning-fixture' if a.smoke else 'learning')
    data=dataset(folder,device,a.smoke)
    name=f'{recipe}-s{seed}'
    output=a.out/name;output.mkdir(parents=True,exist_ok=True)
    source=read(folder/'PASS.json')
    stamp={'recipe':recipe,'seed':seed,'source':source['sha256'],'epochs':a.epochs,'batch':a.batch,'width':96,
           'worlds':12,'fit_rows':len(data.fit),'observations_scored':len(data.evaluation),
           'code':sha(Path(__file__)),'head':sha(ROOT/'src/paired_motion_head.py')}
    if (output/'PASS.json').is_file():
        if read(output/'PASS.json')['identity']!=stamp:raise ValueError('Prior fit has different identity')
        return
    seeded(seed)
    model=PairedMotionHead().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=4e-4,weight_decay=.03)
    steps_per_epoch=int(np.ceil(len(data.fit)/a.batch))
    total=steps_per_epoch*a.epochs
    steps_warm=max(1,min(150,total//12))
    def ratio(k):
        if k<steps_warm:return (k+1)/steps_warm
        return .1+.9*(1+np.cos(np.pi*(k-steps_warm)/max(1,total-steps_warm)))/2
    lr=torch.optim.lr_scheduler.LambdaLR(optimizer,ratio)
    history=[];start=0
    progress=output/'resume.pt'
    if progress.is_file():
        saved=torch.load(progress,map_location='cpu',weights_only=False)
        if saved['identity']!=stamp:raise ValueError('Fit identity changed')
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);lr.load_state_dict(saved['lr'])
        history=saved['history'];start=saved['epoch']
    train_rows=to(data.fit,device)
    for epoch in range(start,a.epochs):
        seeded(seed+7919*epoch)
        model.train()
        order=torch.randperm(len(data.fit),device=device)
        loss_sum=torch.zeros((),device=device)
        tick=time.monotonic()
        for group in order.split(a.batch):
            ref=torch.randint(169,(len(group),),device=device)
            ref=torch.where(torch.rand(len(group),device=device)<.5,84,ref)
            g=data.gate[group]
            fitgate=data.gate[data.permutation[group]] if recipe=='shuffle' else g
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=model.encode(*data.features(train_rows[group]))
                risk=model.risk(pred,ref)
            loss=model.losses(pred,risk,ref,data.native[group],g,fitgate,data.expert[group],data.cols,recipe)
            optimizer.zero_grad(set_to_none=True)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            optimizer.step();lr.step()
            loss_sum+=loss.detach()*len(group)
        value=float(loss_sum/len(data.fit))
        if not np.isfinite(value):raise FloatingPointError('Nonfinite pair likelihood')
        history.append({'epoch':epoch+1,'loss':value,'seconds':time.monotonic()-tick})
        print(name,history[-1],flush=True)
        if (epoch+1)%8==0:
            atomic_checkpoint(progress,{'identity':stamp,'model':model.state_dict(),'optimizer':optimizer.state_dict(),
                      'lr':lr.state_dict(),'history':history,'epoch':epoch+1})
    weight=output/'head.pt';atomic_checkpoint(weight,{'identity':stamp,'model':model.state_dict()})
    keys=[]
    # Further references are different causal locations within this same finite grid.
    for ref in ([84] if a.smoke else [84,45,88,118]):
        values=predictions(model,data,device,data.evaluation,ref)
        if any(not np.isfinite(x).all() for x in values.values()):raise ValueError('Invalid forecast')
        path=output/f'reference-{ref}.npz';tmp=path.with_suffix('.pending.npz')
        np.savez_compressed(tmp,indices=data.evaluation,**values);tmp.replace(path)
        keys.append({'reference':ref,'file':path.name,'sha256':sha(path)})
    atomic_json(output/'PASS.json',{'status':'PASS','identity':stamp,'checkpoints':sha(weight),'forecasts':keys,'history':history})


def launch(a):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(set(devices))!=16 or len(devices)!=16:raise ValueError('Expected the authorized 16-card assignment')
    jobs=[]
    for rank,device in enumerate(devices):
        log=(a.out/f'rank-{rank:02d}.log').open('a')
        cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(rank)]
        jobs.append((subprocess.Popen(cmd,env={**os.environ,'CUDA_VISIBLE_DEVICES':device},stdout=log,stderr=subprocess.STDOUT),log))
    rc=[]
    for child,log in jobs:
        rc.append(child.wait());log.close()
    if any(rc):raise RuntimeError(f'One or more fits failed {rc}')
    members=[]
    for recipe,seed in EXPERIMENT:
        r=a.out/f'{recipe}-s{seed}'/'PASS.json'
        if read(r)['status']!='PASS':raise ValueError('Incomplete fit')
        members.append({'recipe':recipe,'seed':seed,'sha256':sha(r)})
    atomic_json(a.out/'PASS.json',{'status':'PASS','members':members,'scope':'each fit uses only the 6144 training outcomes or engineering fixture',
                'epochs':a.epochs,'smoke':a.smoke})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--rank',type=int)
    p.add_argument('--smoke',action='store_true');p.add_argument('--epochs',type=int,default=32);p.add_argument('--batch',type=int,default=96)
    a=p.parse_args();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    if a.rank is None:launch(a)
    else:fit(a,a.rank)
