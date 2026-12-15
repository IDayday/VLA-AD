"""Train the four equal-capacity auxiliary camera heads on identical on-policy native actions."""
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
from policy_credit_panel import BASE
from policy_credit_train import Observed,Truth
from residual_panel import ROOT,read,sha
from side_readout import CameraBank,MODES,SEEDS,SideHead
from train_head import atomic_checkpoint,seeded

GRID=[(m,s) for s in SEEDS for m in MODES]


@torch.inference_mode()
def estimate(net,obs,cam,index,device):
    net.eval();result=[]
    for j in range(0,len(index),64):
        r=torch.as_tensor(index[j:j+64],device=device)
        with torch.autocast('cuda',dtype=torch.bfloat16):d,_=net(obs.feature[r],obs.motion[obs.ids[r]],cam.array[r])
        result.append(d.cpu().numpy())
    return np.concatenate(result)


def fit(a):
    mode,seed=GRID[a.rank];device=torch.device('cuda:0')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    obs=Observed(BASE/('fixture' if a.fixture else 'TRAIN'),device);target=Truth(BASE/('learning-fixture' if a.fixture else 'learning'),obs,device,a.fixture)
    cam=CameraBank('TRAIN',obs.tokens,device,mode);ii=torch.as_tensor(target.fit,device=device)
    dest=a.out/f'{mode}-s{seed}';dest.mkdir(parents=True,exist_ok=True)
    ident={'mode':mode,'seed':seed,'camera':cam.proof,'frozen':obs.proof,'native':target.proof,'nfit':len(ii),'epochs':a.epochs,'batch':a.batch,
           'code':sha(Path(__file__)),'head':sha(Path(__file__).with_name('side_readout.py'))}
    if (dest/'PASS.json').exists():
        if read(dest/'PASS.json')['identity']!=ident:raise ValueError('Corrupt prior fit')
        return
    seeded(seed);net=SideHead().to(device);opt=torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.03)
    total=math.ceil(len(ii)/a.batch)*a.epochs;warm=max(1,min(160,total//14))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:(k+1)/warm if k<warm else .12+.88*(1+math.cos(math.pi*(k-warm)/max(1,total-warm)))/2)
    history=[];resume=dest/'resume.pt';first=0
    if resume.is_file():
        state=torch.load(resume,map_location='cpu',weights_only=False)
        if state['identity']!=ident:raise ValueError('Changed camera contract on resume')
        net.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);sched.load_state_dict(state['schedule'])
        history=state['history'];first=state['epoch']
    for epoch in range(first,a.epochs):
        tau=.05-.025*epoch/max(1,a.epochs-1);seeded(seed+epoch*7919);net.train();tot=torch.zeros((),device=device)
        for loc in torch.randperm(len(ii),device=device).split(a.batch):
            rows=ii[loc];base=obs.base[rows];y=target.y[loc]
            with torch.autocast('cuda',dtype=torch.bfloat16):change,aux=net(obs.feature[rows],obs.motion[obs.ids[rows]],cam.array[rows])
            l=((base+change)/tau).log_softmax(-1);prob=l.exp()
            goal=(prob*y.mean(-1)).sum(-1).mean()
            kl=(prob*(l-(base/tau).log_softmax(-1))).sum(-1).mean()
            loss=-goal+.008*kl+.12*F.binary_cross_entropy_with_logits(aux,torch.cat([target.factors[loc],y],-1))
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step();sched.step();tot+=loss.detach()*len(loc)
        avg=float(tot/len(ii))
        if not math.isfinite(avg):raise FloatingPointError('Invalid camera fit')
        history.append(avg);print(mode,seed,epoch+1,avg,flush=True)
        if (epoch+1)%8==0:atomic_checkpoint(resume,{'epoch':epoch+1,'model':net.state_dict(),'optimizer':opt.state_dict(),'schedule':sched.state_dict(),
                                                   'identity':ident,'history':history})
    weights=dest/'head.pt';atomic_checkpoint(weights,{'identity':ident,'model':net.state_dict()})
    d=estimate(net,obs,cam,target.evaluation,device);out=dest/'evaluation.npz'
    np.savez_compressed(out,token=obs.tokens[target.evaluation],index=target.evaluation,delta=d)
    atomic_json(dest/'PASS.json',{'status':'PASS','identity':ident,'weights_sha':sha(weights),'pred_sha':sha(out),'history':history})


def launch(a):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(set(devices))!=16 or len(devices)!=16:raise ValueError('16 physical GPUs required')
    children=[]
    for rank,dev in enumerate(devices):
        log=(a.out/f'worker-{rank:02d}.log').open('a')
        children.append((subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(rank)],
                         env={**os.environ,'CUDA_VISIBLE_DEVICES':dev},stdout=log,stderr=subprocess.STDOUT),log))
    codes=[]
    for child,log in children:codes.append(child.wait());log.close()
    if any(codes):raise RuntimeError(f'Camera fits failed {codes}')
    atomic_json(a.out/'PASS.json',{'status':'PASS','ranks':16,'sources':{f'{m}-s{s}':sha(a.out/f'{m}-s{s}'/'PASS.json') for m,s in GRID}})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rank',type=int);p.add_argument('--fixture',action='store_true');p.add_argument('--out',required=True,type=Path)
    p.add_argument('--epochs',type=int,default=32);p.add_argument('--batch',type=int,default=96);a=p.parse_args();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    fit(a) if a.rank is not None else launch(a)
