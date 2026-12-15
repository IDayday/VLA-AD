"""Fit four matched recipes. Export each seed's validation and held-out predictions for a separate selection process."""
import argparse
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

from opportunity_head import OpportunityHead,READOUTS,native_targets
from pack_labels import atomic_json
from train_head import atomic_checkpoint,seeded

ROOT=Path(__file__).resolve().parents[1]
RECIPES=('direct','direct_focused','all','all_focused')
SEEDS=(1202,1203,1204,1205)
ARMS=[(r,s) for r in RECIPES for s in SEEDS]
GEO=ROOT/'cache/clean-execution/geometry.npz'
DATA=ROOT/'cache/opportunity/native-pilot'


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


class Cohort:
    def __init__(self,directory,scope,device,smoke=False):
        source=ROOT/'cache/corpus-v1/TRAIN'
        banks=ROOT/'cache/clean_bank'
        group,part,sess,tokens=None,None,None,None
        self.data={}
        versions=('v1.1','v2.2')
        arrays=[]
        for v in versions:
            receipt=json.loads((directory/v/'PASS.json').read_text())
            path=directory/v/'labels.npz'
            if receipt['status']!='PASS' or receipt['sha256']!=sha(path):
                raise ValueError(f'Invalid native outcome source {path}')
            with np.load(path) as z:
                mask=z['part']==scope
                current=z['token'][mask]
                if tokens is not None and not np.array_equal(tokens,current):
                    raise ValueError('Native scorer tokens differ')
                group=z['bank_row'][mask]
                sess=z['session'][mask]
                tokens=current
                arrays.append({k:z[k][mask] for k in ('D','gate','raw_gate','reference','rest','native')})
        for k in ('D','gate','raw_gate','rest','native'):
            self.data[k]=torch.as_tensor(np.stack([b[k] for b in arrays],-1),dtype=torch.float32,device=device)
        self.data['R']=torch.as_tensor(np.stack([b['reference'][:,2] for b in arrays],-1),dtype=torch.float32,device=device)
        actual=native_targets(*[self.data[k] for k in ('D','raw_gate','gate','R','rest')])
        if (actual-self.data['native']).abs().max().item()>3.e-6:
            raise ValueError('The shared fitting target is not the observed native score')
        cid=np.load(banks/'v1.1-TRAIN-20k/candidate_ids.npy',mmap_mode='r')[group]
        if not np.array_equal(np.load(banks/'v1.1-TRAIN-20k/token.npy')[group],tokens):
            raise ValueError('Native actions are not bound to the observations')
        order=np.load(source/'tokens.npy')
        ix=np.searchsorted(order,tokens)
        if not np.array_equal(order[ix],tokens):raise ValueError('Missing current VLM observation')
        for name in ('prefix','aux','labels'):
            x=np.load(source/(name+'.npy'),mmap_mode='r')[ix]
            setattr(self,name,torch.from_numpy(x).to(device))
        self.ids=torch.from_numpy(cid.astype(np.int64)).to(device)
        self.tokens=tokens
        self.sessions=sess
        self.scope=scope
        expected={'fit':6144,'val':768,'hold':1280}
        if len(tokens)!=(1 if smoke else expected[scope]):raise ValueError('Population not complete')
        self.device=device

    def __len__(self):
        return len(self.tokens)

    def outcomes(self,ix):
        return {k:v[ix] for k,v in self.data.items()}


@torch.inference_mode()
def export(model,cohort,recipe,out):
    model.eval()
    all_heads=recipe.startswith('all')
    readouts=READOUTS if all_heads else ('direct',)
    batches=[]
    priors=[]
    extra=[]
    for start in range(0,len(cohort),32):
        sl=slice(start,start+32)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            outputs=model.outputs(cohort.prefix[sl],cohort.aux[sl],cohort.ids[sl],all_heads)
            decisions=model.decisions(outputs)
            vals=torch.stack([decisions[k] for k in readouts],dim=1)
            lp=outputs['prior'].log_softmax(-1).gather(1,cohort.ids[sl])
            if all_heads:
                extra_readouts=('free','joint','hist','independent','plugin')
                grid=[]
                for scale,u in ((.65,5.),(1.6,5.),(.65,10.),(1.6,2.)):
                    d=model.decisions(outputs,scale,u)
                    grid.append(torch.stack([d[k] for k in extra_readouts],dim=1))
                extra.append(torch.stack(grid,dim=1).float().cpu().numpy())
        batches.append(vals.float().cpu().numpy())
        priors.append(lp.float().cpu().numpy())
    values=np.concatenate(batches)
    if not np.isfinite(values).all() or values.min()<-1.e-5 or values.max()>1.00001:
        raise ValueError('Invalid predicted utility')
    target={k:v.cpu().numpy() for k,v in cohort.data.items()}
    target['actual']=target.pop('native')
    target['G']=target.pop('gate')
    path=out/(cohort.scope+'.npz')
    pending=path.with_suffix('.pending.npz')
    np.savez_compressed(pending,token=cohort.tokens,session=cohort.sessions,ids=cohort.ids.cpu().numpy(),
                        readout=np.asarray(readouts),values=values,logprior=np.concatenate(priors),**target)
    pending.replace(path)
    if extra:
        extra_path=out/(cohort.scope+'-transfer.npz')
        temp=extra_path.with_suffix('.pending.npz')
        np.savez_compressed(temp,token=cohort.tokens,readout=np.asarray(extra_readouts),
                            query=np.array([[.65,5.],[1.6,5.],[.65,10.],[1.6,2.]]),values=np.concatenate(extra))
        temp.replace(extra_path)
    return {'rows':len(cohort),'file_sha256':sha(path),'readouts':list(readouts)}


def fit(a,rank):
    recipe,seed=ARMS[rank]
    d=a.out/(recipe+f'-s{seed}')
    d.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda:0')
    started=time.monotonic()
    train=Cohort(a.data,'fit',device,a.smoke)
    val=Cohort(a.data,'val',device,a.smoke)
    if set(train.sessions)&set(val.sessions):raise ValueError('Source recording overlaps')
    seeded(seed)
    model=OpportunityHead(GEO,device,width=a.width)
    optimizer=torch.optim.AdamW(model.parameters(),lr=4.e-4,weight_decay=.04)
    batches=math.ceil(len(train)/a.batch)
    total=a.epochs*batches
    warm=min(180,max(1,total//15))
    def ratio(step):
        if step<warm:return (step+1)/warm
        return .08+.92*.5*(1+math.cos(math.pi*(step-warm)/max(1,total-warm)))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,ratio)
    identity={'seed':seed,'recipe':recipe,'width':a.width,'batch':a.batch,'epochs':a.epochs,'train_rows':len(train),
              'sources':{v:sha(a.data/v/'PASS.json') for v in ('v1.1','v2.2')},
              'method':sha(Path(__file__).with_name('opportunity_head.py')),'code':sha(Path(__file__)),
              'geometry':sha(GEO),'parameters':sum(p.numel() for p in model.parameters())}
    path=d/'resume.pt'
    epoch0=0
    history=[]
    if path.exists():
        state=torch.load(path,map_location='cpu',weights_only=False)
        if state['identity']!=identity:raise ValueError('Interrupted run uses a different recipe')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['schedule'])
        epoch0=state['epoch']
        history=state['history']
    for epoch in range(epoch0+1,a.epochs+1):
        seeded(seed+6151*epoch)
        model.train()
        order=torch.randperm(len(train),device=device)
        total_loss=torch.zeros((),device=device)
        for ix in order.split(a.batch):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=model.fit_loss(train.prefix[ix],train.aux[ix],train.ids[ix],train.labels[ix],train.outcomes(ix),recipe)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            optimizer.step()
            scheduler.step()
            total_loss+=loss.detach()
        item={'epoch':epoch,'loss':float(total_loss.item()/batches),'seconds':time.monotonic()-started}
        if not math.isfinite(item['loss']):raise FloatingPointError('Non-finite training loss')
        history.append(item)
        atomic_json(d/'history.json',{'epochs':history})
        print(recipe,seed,item,flush=True)
        if epoch%4==0 or epoch==a.epochs:
            atomic_checkpoint(path,{'model':model.state_dict(),'optimizer':optimizer.state_dict(),'schedule':scheduler.state_dict(),
                                    'epoch':epoch,'history':history,'identity':identity})
    atomic_checkpoint(d/'fixed.pt',{'model':model.state_dict(),'identity':identity})
    validation=export(model,val,recipe,d)
    fit_sessions=set(train.sessions)
    val_sessions=set(val.sessions)
    del train,val
    held=Cohort(a.data,'hold',device,a.smoke)
    if (fit_sessions|val_sessions)&set(held.sessions):raise ValueError('Invalid held-out recording')
    held_receipt=export(model,held,recipe,d)
    atomic_json(d/'PASS.json',{'status':'PASS','fit':identity,'val':validation,'hold':held_receipt,
                 'selection':'fixed last epoch; no held-out utility read for fitting or choice','seconds':time.monotonic()-started,
                 'peak_bytes':torch.cuda.max_memory_allocated()})


def launch(a):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(set(devices))!=len(ARMS) or len(devices)!=len(ARMS):
        raise ValueError('Each matched seed and recipe requires a separate device')
    children=[]
    for rank,dev in enumerate(devices):
        log=(a.out/f'worker-{rank:02d}.log').open('a')
        cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(rank)]
        children.append((subprocess.Popen(cmd,env={**os.environ,'CUDA_VISIBLE_DEVICES':dev},stdout=log,stderr=subprocess.STDOUT),log))
    failed=[]
    for rank,(proc,log) in enumerate(children):
        if proc.wait():failed.append(rank)
        log.close()
    if failed:raise RuntimeError(f'Opportunity trial ranks failed {failed}')
    receipts=[json.loads((a.out/(r+f'-s{s}')/'PASS.json').read_text()) for r,s in ARMS]
    atomic_json(a.out/'PASS.json',{'status':'PASS','runs':len(receipts),'rows_per_run':receipts[0]['fit']['train_rows'],
                'validation_and_heldout_exported':True})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=DATA)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=24)
    parser.add_argument('--batch',type=int,default=96)
    parser.add_argument('--width',type=int,default=128)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--rank',type=int)
    a=parser.parse_args()
    a.out=a.out.resolve()
    a.data=a.data.resolve()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.rank is None:launch(a)
    else:fit(a,a.rank)
