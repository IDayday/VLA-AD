"""Train equal-capacity VLA residual heads on nested native-label exposure and fixed objectives."""
import argparse
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch.nn import functional as F

from pack_labels import atomic_json
from policy_credit_panel import BASE as OLD
from policy_credit_train import CreditHead,Observed,Truth,responses,temporal_credit
from residual_panel import ROOT,read,sha
from scale_native_panel import BASE as EXTRA,PANEL
from train_head import atomic_checkpoint,seeded

RECIPES=('noec','joint','v1','v2')
SEEDS=(1202,1203,1204,1205)
GRID=[(k,s) for s in SEEDS for k in RECIPES]


class Population:
    def __init__(self,scale,fixture,device):
        sources=[OLD]+([EXTRA] if scale=='full' else [])
        observations=[];targets=[]
        for source in sources:
            folder=source/('fixture' if fixture else 'TRAIN')
            obs=Observed(folder,device)
            target=Truth(source/('learning-fixture' if fixture else 'learning'),obs,device,fixture)
            observations.append(obs);targets.append(target)
        self.motion=observations[0].motion
        self.evaluation=targets[0].evaluation
        self.tokens=np.concatenate([v.tokens for v in observations])
        self.proofs=[(o.proof,t.proof) for o,t in zip(observations,targets,strict=True)]
        for name in ('feature','base','ids'):
            arrays=[getattr(o,name) for o in observations]
            setattr(self,name,arrays[0] if len(arrays)==1 else torch.cat(arrays))
        for name in ('y','factors','g','has','ec'):
            arrays=[getattr(t,name) for t in targets]
            setattr(self,name,arrays[0] if len(arrays)==1 else torch.cat(arrays))
        ids=[];edges=[];i=j=0
        for o,t in zip(observations,targets,strict=True):
            ids.extend((t.fit+i).tolist());edges.append(t.pair+j);i+=len(o.tokens);j+=len(t.fit)
        self.fit=torch.as_tensor(ids,device=device)
        self.pair=torch.cat(edges)
        if len(set(self.tokens))!=len(self.tokens) or (not fixture and len(self.fit)!=(16384 if scale=='small' else read(PANEL)['total_fit'])):
            raise ValueError('Training scales overlap or held slots were used')

    def readout(self,net,ix):return net(self.feature[ix],self.motion[self.ids[ix]])


def fit(a):
    objective,seed=GRID[a.rank];device=torch.device('cuda:0')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    data=Population(a.scale,a.fixture,device)
    out=a.out/f'{objective}-s{seed}';out.mkdir(parents=True,exist_ok=True)
    exposure=len(data.fit) if a.fixture else read(PANEL)['total_fit']
    ident={'recipe':objective,'seed':seed,'scale':a.scale,'source':data.proofs,'epochs':a.epochs,'batch':a.batch,
       'unique_fit':len(data.fit),'examples_per_epoch':exposure,'graph_edges':len(data.pair),'code':sha(Path(__file__))}
    # JSON serializes the paired receipts as sequences.
    ident['source']=[list(x) for x in ident['source']]
    if (out/'PASS.json').exists():
        if read(out/'PASS.json')['identity']!=ident:raise ValueError('Existing run uses different labels')
        return
    seeded(seed);net=CreditHead().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=4e-4,weight_decay=.03)
    total=a.epochs*math.ceil(exposure/a.batch);warm=max(1,min(160,total//14))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:(k+1)/warm if k<warm else
                             .12+.88*(1+math.cos(math.pi*(k-warm)/max(total-warm,1)))/2)
    wr={'v1':0.,'v2':1.,'noec':.6,'joint':.6}[objective];paired=objective in ('joint','v2')
    ratio=len(data.pair)/len(data.fit);first=0;history=[];resume=out/'resume.pt'
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=False)
        if state['identity']!=ident:raise ValueError('Changed fit on resume')
        net.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);sched.load_state_dict(state['scheduler'])
        first=state['epoch'];history=state['history']
    for epoch in range(first,a.epochs):
        seeded(seed+epoch*7919);net.train();tau=.05-.025*epoch/max(a.epochs-1,1)
        order=torch.cat([torch.randperm(len(data.fit),device=device) for _ in range(math.ceil(exposure/len(data.fit)))])[:exposure]
        loss_sum=torch.zeros((),device=device)
        for ix in order.split(a.batch):
            n=len(ix);edges=torch.randint(len(data.pair),(n,),device=device);pair=data.pair[edges]
            row=data.fit[ix];left=data.fit[pair[:,0]];right=data.fit[pair[:,1]]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                delta,aux=data.readout(net,torch.cat([row,left,right]))
            d,dl,dr=delta.split(n);q=data.base[row]
            logp=((q+d)/tau).log_softmax(-1);p=logp.exp()
            v=data.y[ix];utility=(1-wr)*v[:,:,0]+wr*v[:,:,1]
            if paired:utility=utility-(wr*.125)*data.has[ix,None]*v[:,:,1]
            u=(p*utility).sum(-1).mean()
            if paired:
                pl=((data.base[left]+dl)/tau).softmax(-1);pr=((data.base[right]+dr)/tau).softmax(-1)
                u=u+wr*.125*ratio*temporal_credit('joint',data.ec[edges],data.g[pair[:,1]],pl,pr,None,None,None).mean()
            kl=(p*(logp-(q/tau).log_softmax(-1))).sum(-1).mean()
            loss=-u+.008*kl+.12*F.binary_cross_entropy_with_logits(aux[:n],torch.cat([data.factors[ix],v],-1))
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step();sched.step()
            loss_sum+=loss.detach()*n
        avg=float(loss_sum/exposure)
        if not math.isfinite(avg):raise FloatingPointError('Nonfinite objective')
        history.append(avg);print(a.scale,objective,seed,epoch+1,avg,flush=True)
        if (epoch+1)%8==0:
            atomic_checkpoint(resume,{'identity':ident,'model':net.state_dict(),'optimizer':opt.state_dict(),
                                     'scheduler':sched.state_dict(),'epoch':epoch+1,'history':history})
    ck=out/'head.pt';atomic_checkpoint(ck,{'identity':ident,'model':net.state_dict()})
    f=out/'evaluation.npz'
    np.savez_compressed(f,index=data.evaluation,token=data.tokens[data.evaluation],delta=responses(net,data,data.evaluation,device))
    atomic_json(out/'PASS.json',{'status':'PASS','identity':ident,'history':history,'weights_sha':sha(ck),'pred_sha':sha(f)})


def launch(a):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(set(devices))!=16 or len(devices)!=16:raise ValueError('Full physical node required')
    jobs=[]
    for i,d in enumerate(devices):
        log=(a.out/f'rank-{i:02d}.log').open('a')
        jobs.append((subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(i)],
                       env={**os.environ,'CUDA_VISIBLE_DEVICES':d},stdout=log,stderr=subprocess.STDOUT),log))
    codes=[]
    for job,log in jobs:codes.append(job.wait());log.close()
    if any(codes):raise RuntimeError(f'Native exposure training failed {codes}')
    atomic_json(a.out/'PASS.json',{'status':'PASS','scope':a.scale,'ranks':16,
                    'fits':{f'{k}-s{s}':sha(a.out/f'{k}-s{s}'/'PASS.json') for k,s in GRID}})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scale',required=True,choices=('small','full'));p.add_argument('--fixture',action='store_true')
    p.add_argument('--epochs',type=int,default=32);p.add_argument('--batch',type=int,default=96)
    p.add_argument('--rank',type=int);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    fit(a) if a.rank is not None else launch(a)
