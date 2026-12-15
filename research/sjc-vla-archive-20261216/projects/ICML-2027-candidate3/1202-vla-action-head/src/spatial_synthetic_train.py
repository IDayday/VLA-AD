"""Train the same VLA action readout with matched real or published PDM supervision."""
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
from policy_credit_panel import BASE as REAL
from policy_credit_train import CreditHead,Observed,Truth,responses,temporal_credit
from residual_panel import ROOT,read,sha
from spatial_synthetic_panel import BASE as SYN
from train_head import atomic_checkpoint,seeded

ARMS=('none','extra_real','synthetic_imitation','synthetic_native','synthetic_both')
SEEDS=(1202,1203,1204)
GRID=[(a,s) for s in SEEDS for a in ARMS]+[('synthetic_both',1205)]


class Synthetic:
    def __init__(self,scale,motion,device,fixture):
        dirs=[SYN/'packed-fixture'] if fixture else [SYN/f'packed-{i:02d}' for i in range(1 if scale=='small' else 5)]
        receipts=[read(d/'PASS.json') for d in dirs]
        n=sum(s['rows'] for s in receipts)
        self.motion=motion;self.feature=torch.empty((n,64,588),device=device,dtype=torch.float16)
        base=[];ids=[];role=[];uids=[];outcomes=[];cost=[];offset=0
        for directory,s in zip(dirs,receipts,strict=True):
            if s['status']!='PASS' or sha(directory/'data.npz')!=s['metadata']:raise ValueError('Unverified simulator data')
            source=np.load(directory/'features.npy',mmap_mode='c')
            if list(source.shape)!=s['shape']:raise ValueError('Missing simulator observations')
            with np.load(directory/'data.npz') as z:
                roles=z['role'];keep=np.ones(len(roles),dtype=bool) if fixture else roles=='fit'
                outcomes.append(z['metrics'][keep]);cost.append(z['teacher_cost'][keep]);role.extend(roles)
                base.extend(z['base']);ids.extend(z['ids']);uids.extend(z['uid'])
            self.feature[offset:offset+len(source)]=torch.as_tensor(source,device=device);offset+=len(source)
        self.fit=np.arange(n) if fixture else np.flatnonzero(np.asarray(role)=='fit')
        self.evaluation=np.arange(n) if fixture else np.flatnonzero(np.asarray(role)!='fit')
        if len(set(uids))!=n or (not fixture and len(self.fit)!=(9216 if scale=='small' else 49152)):raise ValueError('Unexpected PDM roster')
        self.fit_t=torch.as_tensor(self.fit,device=device);self.tokens=np.asarray(uids)
        self.metrics=torch.as_tensor(np.concatenate(outcomes),device=device)
        self.cost=torch.as_tensor(np.concatenate(cost),device=device)
        self.base=torch.as_tensor(np.asarray(base),device=device)
        self.ids=torch.as_tensor(np.asarray(ids,dtype=np.int64),device=device)
        self.proofs=[sha(d/'PASS.json') for d in dirs]

    def readout(self,net,ix):return net(self.feature[ix],self.motion[self.ids[ix]])


def distribution(b,d,tau):
    logp=((b+d)/tau).log_softmax(-1)
    p=logp.exp()
    penalty=(p*(logp-(b/tau).log_softmax(-1))).sum(-1)
    return logp,p,penalty


def train(a):
    arm,seed=GRID[a.rank];device=torch.device('cuda:0')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    obs=Observed(REAL/('fixture' if a.fixture else 'TRAIN'),device)
    truth=Truth(REAL/('learning-fixture' if a.fixture else 'learning'),obs,device,a.fixture)
    syn=Synthetic(a.scale,obs.motion,device,a.fixture)
    fit=torch.as_tensor(truth.fit,device=device);ratio=len(truth.pair)/len(fit)
    directory=a.out/f'{arm}-s{seed}';directory.mkdir(parents=True,exist_ok=True)
    ident={'seed':seed,'arm':arm,'credit':a.credit,'scale':a.scale,'source':sha(Path(__file__)),
           'spatial_inputs':obs.proof,'real_native':truth.proof,'synthetic':syn.proofs,'epochs':a.epochs,
           'batch_real':a.batch,'batch_extra':a.extra,'nreal':len(fit),'nsynthetic':len(syn.fit)}
    if (directory/'PASS.json').exists():
        if read(directory/'PASS.json')['identity']!=ident:raise ValueError('Changed training protocol')
        return
    seeded(seed);net=CreditHead().to(device)
    optimizer=torch.optim.AdamW(net.parameters(),lr=4e-4,weight_decay=.03)
    steps=math.ceil(len(fit)/a.batch);total=steps*a.epochs;warm=max(1,min(160,total//14))
    schedule=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda k:(k+1)/warm if k<warm else
                                  .12+.88*(1+math.cos(math.pi*(k-warm)/max(1,total-warm)))/2)
    resume=directory/'resume.pt';history=[];first=0
    if resume.is_file():
        x=torch.load(resume,map_location='cpu',weights_only=False)
        if x['identity']!=ident:raise ValueError('Invalid checkpoint')
        net.load_state_dict(x['model']);optimizer.load_state_dict(x['optimizer']);schedule.load_state_dict(x['schedule'])
        first=x['epoch'];history=x['history']
    for e in range(first,a.epochs):
        seeded(seed+e*7919);net.train();loss_sum=torch.zeros((),device=device)
        tau=.05-.025*e/max(a.epochs-1,1)
        for ix in torch.randperm(len(fit),device=device).split(a.batch):
            n=len(ix);nx=max(1,round(n*a.extra/a.batch));picks=torch.randint(len(truth.pair),(n,),device=device)
            edge=truth.pair[picks];left=fit[edge[:,0]];right=fit[edge[:,1]]
            with torch.autocast('cuda',dtype=torch.bfloat16):d,aux=obs.readout(net,torch.cat([fit[ix],left,right]))
            d0,dl,dr=d.split(n)
            _,p,pen=distribution(obs.base[fit[ix]],d0,tau)
            target=truth.y[ix];value=.4*target[:,:,0]+.6*target[:,:,1]
            if a.credit=='joint':value=value-.075*truth.has[ix,None]*target[:,:,1]
            objective=(p*value).sum(-1).mean()
            if a.credit=='joint':
                pl=(obs.base[left]+dl).div(tau).softmax(-1);pr=(obs.base[right]+dr).div(tau).softmax(-1)
                ec=temporal_credit('joint',truth.ec[picks],truth.g[edge[:,1]],pl,pr,None,None,None)
                objective=objective+.075*ratio*ec.mean()
            primary=-objective+.008*pen.mean()+.12*F.binary_cross_entropy_with_logits(aux[:n],torch.cat([truth.factors[ix],target],-1))
            # The auxiliary exposure uses the same nine observable simulator targets from either source.
            if arm in ('extra_real','none'):
                j=torch.randint(len(fit),(nx,),device=device);jr=fit[j]
                with torch.autocast('cuda',dtype=torch.bfloat16):dd,ad=obs.readout(net,jr)
                lb,pp,pk=distribution(obs.base[jr],dd,tau)
                y=torch.cat([truth.factors[j],truth.y[j,:,1:2]],-1)
            else:
                j=torch.randint(len(syn.fit_t),(nx,),device=device);js=syn.fit_t[j]
                with torch.autocast('cuda',dtype=torch.bfloat16):dd,ad=syn.readout(net,js)
                lb,pp,pk=distribution(syn.base[js],dd,tau)
                y=syn.metrics[j]
            add=.008*pk.mean()
            if arm in ('extra_real','synthetic_native','synthetic_both'):
                nine=torch.cat([ad[:,:,:8],ad[:,:,9:10]],-1)
                add=add-(pp*y[:,:,-1]).sum(-1).mean()+.12*F.binary_cross_entropy_with_logits(nine,y)
            if arm in ('synthetic_imitation','synthetic_both'):
                teacher=(-syn.cost[j]/.75).softmax(-1)
                add=add-.04*(teacher*lb).sum(-1).mean()
            if arm=='none':add=0.*add
            loss=primary+(a.extra/a.batch)*add
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            optimizer.step();schedule.step();loss_sum+=loss.detach()*n
        val=float(loss_sum/len(fit))
        if not math.isfinite(val):raise FloatingPointError('Invalid VLA readout objective')
        history.append(val);print(a.scale,a.credit,arm,seed,e+1,val,flush=True)
        if (e+1)%8==0:
            atomic_checkpoint(resume,{'identity':ident,'model':net.state_dict(),'optimizer':optimizer.state_dict(),
                                      'schedule':schedule.state_dict(),'epoch':e+1,'history':history})
    ck=directory/'head.pt';atomic_checkpoint(ck,{'identity':ident,'model':net.state_dict()})
    estimates={}
    for name,data,look in [('real',obs,truth.evaluation),('synthetic',syn,syn.evaluation)]:
        path=directory/(name+'.npz')
        np.savez_compressed(path,index=look,token=data.tokens[look],delta=responses(net,data,look,device))
        estimates[name]=sha(path)
    atomic_json(directory/'PASS.json',{'status':'PASS','identity':ident,'weights_sha':sha(ck),'predictions':estimates,'history':history})


def run(a):
    if a.rank is not None:return train(a)
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(set(devices))!=16 or len(devices)!=16:raise ValueError('Require a real 16-rank assignment')
    jobs=[]
    for rank,slot in enumerate(devices):
        log=(a.out/f'rank-{rank:02d}.log').open('a')
        jobs.append((subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(rank)],
                            env={**os.environ,'CUDA_VISIBLE_DEVICES':slot},stdout=log,stderr=subprocess.STDOUT),log))
    codes=[]
    for proc,log in jobs:codes.append(proc.wait());log.close()
    if any(codes):raise RuntimeError(f'Failed parameter-matched fits {codes}')
    seals={f'{k}-s{s}':sha(a.out/f'{k}-s{s}'/'PASS.json') for k,s in GRID}
    atomic_json(a.out/'PASS.json',{'status':'PASS','scale':a.scale,'credit':a.credit,'fits':seals,'physical_ranks':16})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scale',choices=('small','full'),required=True)
    p.add_argument('--credit',choices=('noec','joint'),required=True);p.add_argument('--fixture',action='store_true')
    p.add_argument('--out',type=Path,required=True);p.add_argument('--epochs',type=int,default=32)
    p.add_argument('--batch',type=int,default=96);p.add_argument('--extra',type=int,default=64);p.add_argument('--rank',type=int)
    a=p.parse_args();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True);run(a)
