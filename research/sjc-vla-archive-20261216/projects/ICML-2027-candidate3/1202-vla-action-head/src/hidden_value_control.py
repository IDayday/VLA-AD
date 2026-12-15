"""Matched total-reward and factorized-reward regressors under teacher or student predecessor labels."""
import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from hidden_plan_train import Head,load_aux,legacy_actions,SEEDS
from pack_labels import atomic_json
from policy_credit_train import Observed,Truth
from policy_credit_panel import BASE
from residual_panel import ROOT,read,sha
from train_head import atomic_checkpoint,seeded

MODES=('teacher','self-direct','self-factor','frozen-soft')
GRID=[(m,s) for s in SEEDS for m in MODES]
class ValueHead(Head):
    def __init__(self):
        super().__init__()
        self.score[-1]=nn.Linear(128,3)
        nn.init.zeros_(self.score[-1].weight)
        with torch.no_grad():self.score[-1].bias.copy_(torch.tensor([1.5,0.,1.5]))


@torch.inference_mode()
def predict(net,obs,aux,index):
    net.eval();ls=[]
    for start in range(0,len(index),64):
        ix=index[start:start+64]
        with torch.autocast('cuda',dtype=torch.bfloat16):scores=net(obs.feature[ix],obs.motion[obs.ids[ix]],aux[ix])
        ls.append(scores.sigmoid())
    v=torch.cat(ls)
    return torch.stack((v[:,:,2],.875*v[:,:,0]+.125*v[:,:,1]),-1)


def fit(a):
    mode,seed=GRID[a.rank];device=torch.device('cuda:0')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    obs=Observed(BASE/('fixture' if a.fixture else 'TRAIN'),device);a0=load_aux(obs,'TRAIN',device)
    t=Truth(BASE/('learning-fixture' if a.fixture else 'learning'),obs,device,a.fixture)
    fit=torch.as_tensor(t.fit,device=device);q=obs.base[fit];online=legacy_actions(q,t.pair,t.ec)
    branch=0 if mode.endswith('direct') else 1
    out=a.out/f'{mode}-s{seed}';out.mkdir(parents=True,exist_ok=True)
    ident={'mode':mode,'seed':seed,'rows':len(fit),'edges':len(t.pair),'native':t.proof,'current':obs.proof,
             'batch':a.batch,'epochs':a.epochs,'implementation':sha(Path(__file__))}
    if (out/'PASS.json').exists():
        if read(out/'PASS.json')['identity']!=ident:raise ValueError('Incompatible direct-reward regressor')
        return
    seeded(seed);net=ValueHead().to(device);opt=torch.optim.AdamW(net.parameters(),lr=4e-4,weight_decay=.03)
    total=math.ceil(len(t.pair)/a.batch)*a.epochs;warm=max(1,min(160,total//14))
    lr=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:(k+1)/warm if k<warm else .12+.88*(1+math.cos(math.pi*(k-warm)/max(1,total-warm)))/2)
    hist=[];refresh=[];first=0;resume=out/'resume.pt'
    if resume.is_file():
        v=torch.load(resume,map_location='cpu',weights_only=False)
        if v['identity']!=ident:raise ValueError('Changed direct baseline on resume')
        net.load_state_dict(v['model']);opt.load_state_dict(v['optimizer']);lr.load_state_dict(v['lr'])
        hist=v['history'];refresh=v['refresh'];first=v['epoch']
    for epoch in range(first,a.epochs):
        if mode.startswith('self'):before=(q+predict(net,obs,a0,fit)[:,:,branch]).argmax(1)
        else:before=online
        refresh.append(float((before[t.pair[:,0]]!=online[t.pair[:,0]]).float().mean()))
        seeded(seed+7919*epoch);net.train();tally=torch.zeros((),device=device)
        for ix in torch.randperm(len(t.pair),device=device).split(a.batch):
            left,right=t.pair[ix].T;rows=fit[right]
            if mode=='frozen-soft':
                e=((q[left]/.025).softmax(1)[:,None,:]@t.ec[ix].float())[:,0]
            else:e=t.ec[ix,before[left],:].float()
            u=t.y[right,:,1];joint=t.g[right]*e
            label=torch.stack((u,joint,.875*u+.125*joint),-1)
            with torch.autocast('cuda',dtype=torch.bfloat16):z=net(obs.feature[rows],obs.motion[obs.ids[rows]],a0[rows])
            loss=F.binary_cross_entropy_with_logits(z,label)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step();lr.step();tally+=loss.detach()*len(ix)
        cost=float(tally/len(t.pair))
        if not math.isfinite(cost):raise FloatingPointError('Invalid total-value regression')
        hist.append(cost);print(mode,seed,epoch+1,cost,flush=True)
        if (epoch+1)%8==0:atomic_checkpoint(resume,{'identity':ident,'epoch':epoch+1,'model':net.state_dict(),'optimizer':opt.state_dict(),
                       'lr':lr.state_dict(),'history':hist,'refresh':refresh})
    ck=out/'head.pt';atomic_checkpoint(ck,{'model':net.state_dict(),'identity':ident})
    e=torch.as_tensor(t.evaluation,device=device)
    p=out/'evaluation.npz';np.savez_compressed(p,token=obs.tokens[t.evaluation],index=t.evaluation,values=predict(net,obs,a0,e).cpu().numpy())
    atomic_json(out/'PASS.json',{'status':'PASS','identity':ident,'weights_sha':sha(ck),'pred_sha':sha(p),'history':hist,'prior_disagreement':refresh})


def launch(a):
    slots=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(slots)!=16 or len(set(slots))!=16:raise ValueError('16 actual ranks required')
    jobs=[]
    for r,d in enumerate(slots):
        log=(a.out/f'worker-{r:02d}.log').open('a');jobs.append((subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(r)],
                   env={**os.environ,'CUDA_VISIBLE_DEVICES':d},stdout=log,stderr=subprocess.STDOUT),log))
    codes=[]
    for p,l in jobs:codes.append(p.wait());l.close()
    if any(codes):raise RuntimeError(f'Missing total-value fits {codes}')
    atomic_json(a.out/'PASS.json',{'status':'PASS','ranks':16,'fits':{f'{m}-s{s}':sha(a.out/f'{m}-s{s}'/'PASS.json') for m,s in GRID}})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fixture',action='store_true');p.add_argument('--rank',type=int)
    p.add_argument('--epochs',type=int,default=32);p.add_argument('--batch',type=int,default=96);p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True);launch(a) if a.rank is None else fit(a)
