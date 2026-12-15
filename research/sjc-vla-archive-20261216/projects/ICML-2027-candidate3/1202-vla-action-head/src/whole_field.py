"""Fit a conditional mixture of complete compliance patterns and compare its paired decisions."""
import argparse
import itertools
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from pack_labels import atomic_json
from paired_motion_head import PairedMotionHead
from paired_motion_train import SEEDS,dataset,predictions,to
from residual_panel import ROOT,BASE,read,sha
from train_head import atomic_checkpoint,seeded

EPS=.04
RECIPES=('ordered12','product12','ordered4','product4')
EXPERIMENT=list(itertools.product(RECIPES,SEEDS))


def field_log_prob(values,weights,labels,kind,eps=EPS):
    """Return the exact log probability of each complete vector, in FP32 or FP64."""
    if kind=='product':
        obs=eps+(1-2*eps)*values
        logprob=(labels[:,:,None]*obs.log()+(1-labels[:,:,None])*torch.log1p(-obs)).sum(1)
    else:
        s,permutation=values.sort(dim=1)
        ordered=labels[:,:,None].expand_as(s).gather(1,permutation)
        zero=torch.zeros_like(s[:,:1]);one=torch.ones_like(zero)
        widths=torch.diff(torch.cat((zero,s,one),1),dim=1)
        inc=(1-2*ordered)*math.log((1-eps)/eps)
        first=(ordered*math.log1p(-eps)+(1-ordered)*math.log(eps)).sum(1,keepdim=True)
        log_emission=first+torch.cat((zero,inc.cumsum(1)),1)
        log_mass=widths.clamp_min(1e-20).log().masked_fill(widths<=0,-torch.inf)
        logprob=torch.logsumexp(log_mass+log_emission,dim=1)
    return torch.logsumexp(weights.clamp_min(1e-20).log()+logprob,dim=-1)


def check():
    dtype=torch.float64
    s=torch.tensor([[[.1,.9],[.5,.3],[.3,.65]]],dtype=dtype)
    w=torch.tensor([[.35,.65]],dtype=dtype)
    patterns=torch.tensor(list(itertools.product((0.,1.),repeat=3)),dtype=dtype)
    expanded=s.expand(8,-1,-1).clone().requires_grad_()
    lp=field_log_prob(expanded,w.expand(8,-1),patterns,'ordered')
    assert torch.allclose(lp.exp().sum(),torch.ones((),dtype=dtype),atol=1e-12,rtol=0)
    probabilities=[]
    for truth in patterns:
        prob=0.
        for k in range(2):
            edges=torch.cat((torch.zeros(1,dtype=dtype),s[0,:,k].sort().values,torch.ones(1,dtype=dtype)))
            for lo,hi in zip(edges[:-1],edges[1:],strict=True):
                bits=(s[0,:,k]>=(lo+hi)*.5).to(dtype)
                condition=torch.where(bits==truth,1-EPS,EPS).to(dtype).prod()
                prob+=w[0,k]*(hi-lo)*condition
        probabilities.append(prob)
    torch.testing.assert_close(lp.exp(),torch.stack(probabilities),atol=2e-7,rtol=0)
    lp.sum().backward()
    assert torch.isfinite(expanded.grad).all()
    for k in ('ordered','product'):
        pred=field_log_prob(s.expand(8,-1,-1),w.expand(8,-1),patterns,k).exp()
        hand=pred[(patterns[:,0]==1)&(patterns[:,1]==0)].sum()
        a,b=s[:,1],s[:,0]
        common=(a*b if k=='product' else torch.minimum(a,b))
        analytic=((EPS*(1-EPS)+(1-2*EPS)*((1-EPS)*b-EPS*a)-(1-2*EPS)**2*common)*w).sum()
        torch.testing.assert_close(analytic,hand,atol=1e-10,rtol=0)
    print('8 patterns, 2 mixtures, normalization, marginal pair probabilities and finite derivatives verified')


def train(a,rank):
    recipe,seed=EXPERIMENT[rank];kind='ordered' if recipe.startswith('ordered') else 'product'
    worlds=int(recipe[len(kind):])
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device('cuda:0')
    source=BASE/('learning-fixture' if a.smoke else 'learning')
    data=dataset(source,device,a.smoke)
    out=a.out/f'{recipe}-s{seed}';out.mkdir(parents=True,exist_ok=True)
    ident={'kind':kind,'worlds':worlds,'epsilon':EPS,'training_mismatch_only':True,'seed':seed,'epochs':a.epochs,
           'implementation':sha(Path(__file__)),'backbone':sha(ROOT/'src/paired_motion_head.py'),
           'source':read(source/'PASS.json')['sha256'],'batch':a.batch}
    if (out/'PASS.json').exists():
        if read(out/'PASS.json')['identity']!=ident:raise ValueError('Whole-field model fingerprint changed')
        return
    seeded(seed)
    model=PairedMotionHead(worlds=worlds).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=4e-4,weight_decay=.03)
    total=int(np.ceil(len(data.fit)/a.batch))*a.epochs;warm=max(1,min(150,total//12))
    rate=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda k:(k+1)/warm if k<warm else .1+.9*(1+math.cos(math.pi*(k-warm)/max(1,total-warm)))/2)
    fit_rows=to(data.fit,device);history=[];resume=out/'resume.pt';start=0
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=False)
        if state['identity']!=ident:raise ValueError('Cannot resume different fit')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);rate.load_state_dict(state['lr'])
        history=state['history'];start=state['epoch']
    mode='bern' if kind=='product' else 'cut'
    for epoch in range(start,a.epochs):
        seeded(seed+7919*epoch);model.train();epoch_losses=torch.zeros(2,device=device)
        for group in torch.randperm(len(fit_rows),device=device).split(a.batch):
            b=torch.randint(169,(len(group),),device=device)
            b=torch.where(torch.rand(len(group),device=device)<.5,84,b)
            g=data.gate[group]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=model.encode(*data.features(fit_rows[group]));risk=model.risk(pred,b)
            loss0=model.losses(pred,risk,b,data.native[group],g,g,data.expert[group],data.cols,mode)
            joint_loss=-field_log_prob(pred['s'],pred['w'],g,kind).mean()/g.shape[1]
            loss=loss0+joint_loss
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.);optimizer.step();rate.step()
            epoch_losses+=torch.stack((loss0.detach(),joint_loss.detach()))*len(group)
        losses=(epoch_losses/len(fit_rows)).tolist()
        if not np.isfinite(losses).all():raise FloatingPointError('Invalid field likelihood or value')
        history.append(losses);print(recipe,seed,epoch+1,losses,flush=True)
        if (epoch+1)%8==0:
            atomic_checkpoint(resume,{'identity':ident,'model':model.state_dict(),'optimizer':optimizer.state_dict(),
                                      'lr':rate.state_dict(),'epoch':epoch+1,'history':history})
    path=out/'head.pt';atomic_checkpoint(path,{'identity':ident,'model':model.state_dict()})
    vals=predictions(model,data,device,data.evaluation)
    target=out/'reference-84.npz';tmp=target.with_suffix('.pending.npz')
    np.savez_compressed(tmp,indices=data.evaluation,**vals);tmp.replace(target)
    atomic_json(out/'PASS.json',{'status':'PASS','identity':ident,'checkpoints':sha(path),'history':history,
              'forecasts':[{'reference':84,'file':target.name,'sha256':sha(target)}]})


def main(a):
    if a.check:return check()
    if a.rank is not None:return train(a,a.rank)
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(devices)!=16 or len(set(devices))!=16:raise ValueError('Expected all sixteen assigned accelerators')
    jobs=[]
    for rank,dev in enumerate(devices):
        log=(a.out/f'rank-{rank:02d}.log').open('a')
        cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(rank)]
        jobs.append((subprocess.Popen(cmd,env={**os.environ,'CUDA_VISIBLE_DEVICES':dev},stdout=log,stderr=subprocess.STDOUT),log))
    codes=[]
    for child,log in jobs:
        codes.append(child.wait());log.close()
    if any(codes):raise RuntimeError(f'Field-fit failures {codes}')
    members=[{'recipe':r,'seed':s,'sha256':sha(a.out/f'{r}-s{s}'/'PASS.json')} for r,s in EXPERIMENT]
    atomic_json(a.out/'PASS.json',{'status':'PASS','members':members,'smoke':a.smoke,'epochs':a.epochs})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--rank',type=int)
    p.add_argument('--smoke',action='store_true');p.add_argument('--check',action='store_true')
    p.add_argument('--epochs',type=int,default=32);p.add_argument('--batch',type=int,default=96)
    a=p.parse_args()
    if a.out is not None:a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    main(a)
