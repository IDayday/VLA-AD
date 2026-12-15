"""Reward-weighted behavior cloning control for the public dense NAVTRAIN table."""
import argparse
from dataclasses import asdict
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

from action_head import ActionHead, HeadConfig, utility_labels
from pack_labels import atomic_json
from train_head import Population, ROOT, atomic_checkpoint, evaluate, seeded


class QualityPriorHead(ActionHead):
    def objective(self, prefix, aux, target, labels, strength):
        slots, scene, coarse = self.scene(prefix, aux)
        metrics = labels.transpose(1,2).float()/250.
        values = utility_labels(metrics)
        errors = self.poses[None,:,:,:2] - target[:,None,:,:2]
        deviation = errors.square().sum(-1).clamp_min(1e-9).sqrt().mean(-1)
        # Exponential utility reweighting of the same demonstration neighborhood. The
        # strength-zero arm is the matched standard soft behavior-cloning baseline.
        weights = F.softmax(-deviation/.6 + strength*(values.mean(-1)-1.), dim=1)
        cloning = -(weights*F.log_softmax(coarse[:,:,0].float(),dim=1)).sum(1).mean()
        dense_loss = F.binary_cross_entropy_with_logits(coarse[:,:,1:].float(), values)
        with torch.no_grad():
            shortlist = self.shortlist(self.coarse_value(coarse.detach()),aux,self.cfg.shortlist)
            uniform = torch.randint(self.n_actions,(len(aux),96),device=aux.device)
            close = deviation.topk(32,largest=False,dim=1).indices
            ids = torch.cat([shortlist,uniform,close],dim=1)
        detail = self.fine_scores(slots,scene,aux,ids).float()
        subtargets = metrics.gather(1,ids[:,:,None].expand(-1,-1,8))
        targets = values.gather(1,ids[:,:,None].expand(-1,-1,2))
        return (.5*cloning + dense_loss + F.binary_cross_entropy_with_logits(detail[:,:,:8], subtargets)
                + F.binary_cross_entropy_with_logits(detail[:,:,8:], targets))


def trials():
    return [(g, strength, seed) for g in ('nominal','executed') for strength in (0.,8.,24.,48.) for seed in (1202,1203)]


def fit(args):
    geometry,beta,seed = trials()[args.rank]
    name = f'{geometry}-b{int(beta)}-s{seed}'
    folder = args.out/name
    folder.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda:0');seeded(seed)
    cfg=HeadConfig(geometry=geometry,selection='topk')
    model=QualityPriorHead(cfg,ROOT/'cache/cells256.npz',ROOT/'cache/tracking-native-v22',device)
    train=Population(args.corpus/'TRAIN',device,True,args.limit)
    tune=Population(args.corpus/'TRAIN' if args.smoke else args.dev,device,True,args.limit)
    if args.smoke:
        dev_ix=np.arange(len(tune))
    else:
        tokens=json.loads((ROOT/'evidence/native/tune-panels/dev.json').read_text())['tokens']
        if tune.split!='TUNE' or list(tune.tokens)!=tokens or set(train.logs)&set(tune.logs):
            raise ValueError('Expected only the sealed development panel, disjoint from TRAIN')
        dev_ix=np.arange(len(tune))
    opt=torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=.04)
    per_epoch=math.ceil(len(train)/args.batch);steps=per_epoch*args.epochs
    warm=min(350,max(1,steps//18))
    def ratio(s):
        if s<warm:return (s+1)/warm
        return .08+.92*.5*(1+math.cos(math.pi*(s-warm)/max(1,steps-warm)))
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,ratio)
    start=time.monotonic();history=[];best=-1.;resume=folder/'resume.pt';first=0
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=False)
        if state['strength']!=beta or state['epochs']!=args.epochs or state['rows']!=len(train):raise ValueError('Resume recipe mismatch')
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['schedule'])
        history=state['history'];first=state['epoch'];best=state['best']
    for epoch in range(first+1,args.epochs+1):
        seeded(seed+7919*epoch);model.train();order=torch.randperm(len(train),device=device);total=torch.zeros((),device=device)
        for batch in order.split(args.batch):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=model.objective(train.prefix[batch],train.aux[batch],train.labels[batch],train.metrics[batch],beta)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step();scheduler.step();total+=loss.detach()
        stats=evaluate(model,tune,64,True,indices=dev_ix)
        stats.update(epoch=epoch,loss=total.item()/per_epoch,seconds=time.monotonic()-start)
        if not math.isfinite(stats['loss']):raise FloatingPointError('Training loss is nonfinite')
        history.append(stats);atomic_json(folder/'history.json',{'epochs':history});print(json.dumps(stats),flush=True)
        value=(stats['historical_proxy_v1']+stats['historical_proxy_v2'])/2
        checkpoint={'model':model.state_dict(),'config':asdict(cfg),'strength':beta,'seed':seed,'epoch':epoch,'epochs':args.epochs,'rows':len(train)}
        if value>best:atomic_checkpoint(folder/'best.pt',checkpoint);best=value
        if epoch%4==0 or epoch==args.epochs:
            atomic_checkpoint(resume,checkpoint|{'optimizer':opt.state_dict(),'schedule':scheduler.state_dict(),'history':history,'best':best})
    state=torch.load(folder/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(state['model'])
    predictions=[]
    for prior in (.01,.025,.05,.1):
        path=folder/f'prior-{int(1000*prior)}.npz'
        evaluate(model,tune,64,True,path,64,prior,indices=dev_ix)
        predictions.append({'name':f'{name}-p{int(1000*prior)}','path':str(path),'interval':.1,'epoch':state['epoch'],'prior':prior,'strength':beta,'seed':seed})
    atomic_json(folder/'complete.json',{'status':'PASS','policies':predictions,'train':len(train),'dev':len(dev_ix)})


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--corpus',type=Path,default=ROOT/'cache/corpus-v1')
    p.add_argument('--dev',type=Path,default=ROOT/'cache/multiview-corpus/front-TUNE-dev')
    p.add_argument('--epochs',type=int,default=20);p.add_argument('--batch',type=int,default=128)
    p.add_argument('--rank',type=int);p.add_argument('--smoke',action='store_true');p.add_argument('--limit',type=int)
    a=p.parse_args();a.out=a.out.resolve();a.corpus=a.corpus.resolve();a.out.mkdir(parents=True,exist_ok=True)
    if a.rank is not None:fit(a);return
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(set(devices))!=len(trials()):raise RuntimeError('Wrong number of devices')
    expected=ROOT/'runs/quality-prior-smoke/executed-b24-s1202'
    jobs=[]
    for i,device in enumerate(devices):
        dest=a.out/'target-gate'/str(i)
        dest.mkdir(parents=True,exist_ok=True)
        log=(dest/'worker.log').open('a')
        command=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'--out',str(dest),
                 '--corpus',str(ROOT/'cache/corpus-gate'),
                 '--rank','12','--batch','32','--epochs','2','--smoke','--limit','64']
        jobs.append((dest,subprocess.Popen(command,env={**os.environ,'CUDA_VISIBLE_DEVICES':device},stdout=log,stderr=subprocess.STDOUT),log))
    receipts=[]
    for dest,process,log in jobs:
        code=process.wait();log.close()
        if code:raise RuntimeError(f'Quality-prior actual-card gate failed at {dest}')
        output=dest/'executed-b24-s1202'
        with np.load(expected/'prior-25.npz') as left,np.load(output/'prior-25.npz') as right:
            if not all(np.array_equal(left[k],right[k]) for k in ('token','action_id','poses')):
                raise ValueError(f'DSW and target device differ at {dest}')
        receipts.append(dest.name)
    atomic_json(a.out/'target-gate/PASS.json',{'status':'PASS','devices':receipts,'rows_per_device':64})
    workers=[]
    for i,(d,(g,beta,seed)) in enumerate(zip(devices,trials(),strict=True)):
        log=(a.out/f'rank-{i}.log').open('a')
        argv=[sys.executable,'-u','-B',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(i)]
        workers.append((subprocess.Popen(argv,env={**os.environ,'CUDA_VISIBLE_DEVICES':d},stdout=log,stderr=subprocess.STDOUT),log))
    statuses=[]
    for proc,log in workers:statuses.append(proc.wait());log.close()
    if any(statuses):raise RuntimeError(statuses)
    predictions=[]
    for g,beta,seed in trials():predictions.extend(json.loads((a.out/f'{g}-b{int(beta)}-s{seed}'/'complete.json').read_text())['policies'])
    atomic_json(a.out/'policies.json',{'policies':predictions});atomic_json(a.out/'PASS.json',{'status':'PASS','runs':len(trials()),'policies':len(predictions)})
if __name__=='__main__':main()
