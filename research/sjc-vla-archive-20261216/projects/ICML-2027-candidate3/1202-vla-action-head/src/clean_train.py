"""Independent TRAIN-vocabulary experiment using paired native supervision."""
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
from clean_head import CleanHead,CleanConfig
from train_head import ROOT,atomic_checkpoint,seeded
from pack_labels import atomic_json


class Inputs:
    def __init__(self,corpus,bank,label_set,device,limit=None,expected=None):
        rows=np.load(corpus/'tokens.npy');mapping={t:i for i,t in enumerate(rows)}
        one=bank/f'v1.1-{label_set}';two=bank/f'v2.2-{label_set}'
        info=json.loads((two/'complete.json').read_text());info1=json.loads((one/'complete.json').read_text())
        tokens=np.load(two/'token.npy')[:limit];ids=np.load(two/'candidate_ids.npy')[:limit]
        if (info.get('max_native_error',0)>1e-6 or info1.get('max_native_error',0)>1e-6 or
            not np.array_equal(tokens,np.load(one/'token.npy')[:limit]) or not np.array_equal(ids,np.load(one/'candidate_ids.npy')[:limit])):
            raise ValueError('Native training label alignment failed')
        if expected and info['split']!=expected:raise ValueError('Wrong split')
        ix=np.fromiter((mapping[t] for t in tokens),dtype=np.int64)
        self.tokens=tokens;self.device=device;self.logs=np.load(corpus/'logs.npy')[ix]
        for k in ['prefix','aux','labels']:
            array=np.load(corpus/f'{k}.npy',mmap_mode='r')[ix];setattr(self,k,torch.as_tensor(array,device=device))
        m1=np.load(one/'metrics.npy',mmap_mode='r')[:limit];m2=np.load(two/'metrics.npy',mmap_mode='r')[:limit]
        joined=np.concatenate([m2[:,:,:8],m1[:,:,-1:],m2[:,:,-1:]],axis=2).astype(np.float32)
        self.values=torch.from_numpy(joined).to(device);self.ids=torch.from_numpy(ids.astype(np.int64)).to(device)
    def __len__(self):return len(self.tokens)


@torch.no_grad()
def evaluate(model,population,k,mode='menu',prior=None,batch=48,out=None):
    model.eval();actions=[];summaries=[];is_outside=[]
    for i in range(0,len(population),batch):
        sl=slice(i,i+batch);ids=population.ids[sl] if mode=='menu' else None
        with torch.autocast('cuda',dtype=torch.bfloat16):
            winner,j,anc=model.decide(population.prefix[sl],population.aux[sl],ids,k,prior)
        actions.append(winner)
        if anc is not None:is_outside.append((winner[:,None]!=anc).all(-1).cpu().numpy())
        if mode=='menu':
            y=population.values[sl];b=torch.arange(len(j),device=j.device)
            ceiling=y[:,:,-2:].amax(1);selected=y[b,j,-2:]
            summaries.append(torch.cat([selected,ceiling],dim=-1).cpu().numpy())
    acts=torch.cat(actions);result={'rows':len(acts),'output_pool':mode,'K':k,'outside_fraction':float(np.concatenate(is_outside).mean()) if is_outside else None}
    if summaries:
        raw=np.concatenate(summaries);means=raw.mean(0,dtype=np.float64)
        result.update(v1=float(means[0]),v2_no_ec=float(means[1]),oracle_v1=float(means[2]),oracle_v2_no_ec=float(means[3]))
    if out:
        out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
        np.savez(out,token=population.tokens,poses=model.poses[acts].float().cpu().numpy(),action_id=acts.cpu().numpy())
        atomic_json(out.with_suffix('.json'),result)
    return result


def trials():
    all_runs=[]
    for n in ('4k','20k'):
        for seed in (1202,1203):
            for label,cfg in [('nominal-budget',CleanConfig(geometry='nominal',readout='shortlist')),
                              ('nominal-fill',CleanConfig(geometry='nominal')),('executed-fill',CleanConfig()),
                              ('executed-dense',CleanConfig(readout='dense'))]:
                all_runs.append((f'{label}-{n}-s{seed}',cfg,n,seed))
    for label,cfg in [('nominal-budget',CleanConfig(geometry='nominal',readout='shortlist')),
                      ('nominal-fill',CleanConfig(geometry='nominal')),('executed-fill',CleanConfig()),
                      ('executed-dense',CleanConfig(readout='dense'))]:
        all_runs.append((f'{label}-20k-s1204',cfg,'20k',1204))
    for seed in (1202,1203):
        for label,cfg in [('executed-budget',CleanConfig(readout='shortlist')),('fixed-fill',CleanConfig(geometry='fixed'))]:
            all_runs.append((f'{label}-20k-s{seed}',cfg,'20k',seed))
    return all_runs


def train_one(a):
    name,cfg,n,seed=trials()[a.rank];device=torch.device('cuda:0');seeded(seed)
    out=a.out/name;out.mkdir(parents=True,exist_ok=True)
    bank=ROOT/'cache/clean_bank'
    train=Inputs(ROOT/'cache/corpus-v1/TRAIN',bank,'TRAIN-'+n,device,a.limit,'TRAIN')
    dev=Inputs(ROOT/'cache/corpus-v1/TUNE',bank,'TUNE-dev',device,a.limit,'TUNE')
    if set(train.logs)&set(dev.logs):raise ValueError('Split overlap')
    model=CleanHead(cfg,ROOT/'cache/clean-execution/geometry.npz',device)
    opt=torch.optim.AdamW(model.parameters(),lr=4e-4,weight_decay=.04)
    n_batch=math.ceil(len(train)/a.batch);steps=n_batch*a.epochs
    def ratio(s):
        warm=min(120,max(1,steps//15));return (s+1)/warm if s<warm else .08+.92*.5*(1+math.cos(math.pi*(s-warm)/max(steps-warm,1)))
    sch=torch.optim.lr_scheduler.LambdaLR(opt,ratio)
    history=[];start_epoch=0;resume=out/'resume.pt'
    if resume.exists():
        old=torch.load(resume,map_location='cpu',weights_only=False)
        if old['config']!=asdict(cfg) or old['train_count']!=len(train) or old['epochs']!=a.epochs:raise ValueError('Resume identity changed')
        model.load_state_dict(old['model']);opt.load_state_dict(old['opt']);sch.load_state_dict(old['schedule']);start_epoch=old['epoch'];history=old['history']
    start=time.monotonic();best=max([(h['v1']+h['v2_no_ec'])/2 for h in history],default=-1.)
    for epoch in range(start_epoch+1,a.epochs+1):
        seeded(seed+7919*epoch);model.train();perm=torch.randperm(len(train),device=device);total=torch.zeros((),device=device)
        for step,rows in enumerate(perm.split(a.batch)):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):loss=model.losses(train.prefix[rows],train.aux[rows],train.labels[rows],train.ids[rows],train.values[rows])
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step();sch.step();total+=loss.detach()
            if step==0 and epoch==1:print('first loss',loss.item(),flush=True)
        stats=evaluate(model,dev,cfg.budget);stats.update(epoch=epoch,training_loss=total.item()/n_batch,seconds=time.monotonic()-start)
        if not math.isfinite(stats['training_loss']):raise FloatingPointError('Nonfinite training loss')
        history.append(stats);atomic_json(out/'history.json',{'epochs':history})
        print(json.dumps(stats),flush=True)
        ck={'model':model.state_dict(),'config':asdict(cfg),'epoch':epoch,'seed':seed,'train_count':len(train),'epochs':a.epochs}
        quality=(stats['v1']+stats['v2_no_ec'])/2.
        if quality>best:atomic_checkpoint(out/'best.pt',ck);best=quality
        if epoch%4==0 or epoch==a.epochs:atomic_checkpoint(resume,ck|{'opt':opt.state_dict(),'schedule':sch.state_dict(),'history':history})
    ck=torch.load(out/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(ck['model'])
    for mode in ('menu','all'):
        for k in ([8] if cfg.readout=='dense' else [4,8,16,32]):
            evaluate(model,dev,k,mode,out=out/f'dev-{mode}-k{k}.npz')
    atomic_json(out/'complete.json',{'status':'PASS','epoch':ck['epoch'],'name':name,'seed':seed,'train':len(train),'tune':len(dev),
                'seconds':time.monotonic()-start,'max_device_bytes':torch.cuda.max_memory_allocated(),
                'weight_sha256':hashlib.sha256((out/'best.pt').read_bytes()).hexdigest()})


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--rank',type=int)
    p.add_argument('--epochs',type=int,default=24);p.add_argument('--batch',type=int,default=64);p.add_argument('--limit',type=int)
    a=p.parse_args();a.out=a.out.resolve()
    if a.rank is not None:train_one(a);return
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(set(devices))!=16:raise RuntimeError('Require full authorized node')
    pending=list(enumerate(trials()))
    free=list(devices); jobs={}; errors=[]
    while pending or jobs:
        while free and pending:
            i,(name,_,_,_)=pending.pop(0);device=free.pop(0)
            out=a.out/name;out.mkdir(parents=True,exist_ok=True);env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=device
            log=(out/'launch.log').open('a');cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),'--out',str(a.out),'--rank',str(i),'--epochs',str(a.epochs),'--batch',str(a.batch)]
            jobs[name]=(subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT),log,device)
        for name,(proc,log,device) in list(jobs.items()):
            status=proc.poll()
            if status is not None:
                if status:errors.append(name)
                log.close();free.append(device);jobs.pop(name)
        if jobs:time.sleep(2)
    if errors:raise RuntimeError(f'Failed training runs {errors}')
    policies=[]
    for name,_,_,_ in trials():
        for f in sorted((a.out/name).glob('dev-*.npz')):policies.append({'name':name+'--'+f.stem,'path':str(f),'interval':.5})
    atomic_json(a.out/'policies.json',{'policies':policies});atomic_json(a.out/'PASS.json',{'status':'PASS','runs':len(trials()),'predictions':len(policies)})
if __name__=='__main__':main()
