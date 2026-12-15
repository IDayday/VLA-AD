"""Run the original first-wave action-head matrix with paired VLM sensor features."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from backbone_data import DEV,FRONT,MULTI,ROOT
from campaign import configs
from pack_labels import atomic_json

SEEDS=(1202,1203,1204)
ARMS=('front','multi')
FAMILIES=('nominal-topk','executed-topk','nominal-nominal','executed-executed')
ORIGINAL=ROOT/'runs/head-factorial-v1'
CELLS=ROOT/'cache/cells256.npz'
TABLE=ROOT/'cache/tracking-native-v22'
FIXTURE=ROOT/'runs/backbone-dsw'


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def existing_training(arm,train_root):
    if arm=='front':
        return ORIGINAL
    return train_root/'models'


def populations(arm):
    return (FRONT/'TRAIN',MULTI/'front-TUNE-dev') if arm=='front' else (MULTI/'TRAIN',MULTI/'TUNE-dev')


def invoke(command,log,device=None):
    log.parent.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ)
    if device is not None:
        env['CUDA_VISIBLE_DEVICES']=device
    with log.open('a') as f:
        return subprocess.Popen([str(x) for x in command],env=env,stdout=f,stderr=subprocess.STDOUT)


def wait_all(jobs):
    result={name:process.wait() for name,process in jobs}
    if any(result.values()):
        raise RuntimeError(f'Failed backbone workers {result}')


def script(name):
    return [sys.executable,'-B','-u',ROOT/'src'/name]


def train_command(train,tune,out,config,seed,epochs,batch,smoke=False):
    out.mkdir(parents=True,exist_ok=True)
    spec=out/'model-config.json'
    atomic_json(spec,config)
    return [*script('train_head.py'),'train','--config',spec,'--seed',seed,'--out',out,
            '--train',train,'--tune',tune,'--epochs',epochs,'--batch',batch,*(('--smoke',) if smoke else ())]


def smoke_worker(out,arm):
    settings=configs()[3][1]
    data=FIXTURE/'data'/arm
    train,tune=data/'TRAIN',data/'TUNE'
    command=train_command(train,tune,out,settings,1202,1,2,True)
    child=invoke(command,out/'train.log')
    wait_all([(arm,child)])
    infer=[*script('train_head.py'),'infer','--data',tune,'--weights',out/'epoch-001.pt',
           '--out',out/'prediction.npz','--audit','--k',16]
    wait_all([(arm,invoke(infer,out/'infer.log'))])
    history=load(out/'history.json')['epochs'][0]
    if any(not math.isfinite(history[k]) for k in ('train_loss','historical_proxy_v1','historical_proxy_v2')):
        raise ValueError('Nonfinite miniature train or development result')
    atomic_json(out/'PASS.json',{'status':'PASS','arm':arm,'history':history,'prediction_sha256':sha(out/'prediction.npz')})


def gate(out,devices):
    jobs=[]
    for i,device in enumerate(devices):
        d=out/'target-gate'/f'rank-{i:02d}'
        argv=[*script('backbone_a.py'),'smoke-worker','--out',d,'--arm','multi']
        jobs.append((device,invoke(argv,d/'launch.log',device)))
    wait_all(jobs)
    reference=load(FIXTURE/'a/multi/PASS.json')['history']
    exact=np.load(FIXTURE/'a/multi/prediction.npz')
    receipts=[]
    for i in range(16):
        d=out/'target-gate'/f'rank-{i:02d}'
        current=load(d/'PASS.json')['history']
        error=max(abs(reference[k]-current[k]) for k in ('train_loss','historical_proxy_v1','historical_proxy_v2'))
        with np.load(d/'prediction.npz') as p:
            same=all(np.array_equal(exact[k],p[k]) for k in ('token','poses','action_id'))
        if not same or error>1e-4:
            raise ValueError(f'Training DSW / DLC probe mismatch on rank {i}: {error}, exact={same}')
        receipts.append({'rank':i,'prediction_bit_exact':same,'loss_and_proxy_atol':error})
    exact.close()
    atomic_json(out/'target-gate/PASS.json',{'status':'PASS','ranks':receipts,'reference':str(FIXTURE/'a/multi/PASS.json')})


def select(out):
    groups=defaultdict(list)
    for name,_,_ in configs():
        groups[name.rsplit('-s',1)[0]].append(name)
    plan={}
    for family,names in groups.items():
        arms={}
        for arm in ARMS:
            root=existing_training(arm,out)
            for name in names:
                hist={item['epoch']:item for item in load(root/name/'history.json')['epochs']
                      if (root/name/f"epoch-{item['epoch']:03d}.pt").is_file()}
                if not hist:
                    raise ValueError(f'Missing frozen checkpoint epochs for {arm} {name}')
                arms[arm,name]=hist
        common=set.intersection(*(set(hist) for hist in arms.values()))
        scores={e:float(np.mean([(h[e]['historical_proxy_v1']+h[e]['historical_proxy_v2'])*.5
                                  for h in arms.values()])) for e in sorted(common)}
        if not scores:
            raise ValueError(f'No joint saved epoch for {family}')
        plan[family]={'selected':max(scores,key=scores.get),'scores':scores,'arms':list(ARMS),'names':names}
    atomic_json(out/'epochs.json',{'development_sha256':sha(DEV),'families':plan,
        'rule':'equal mean v1/v2 development proxy across backbones and matched seeds, earliest tie'})


def selected_checkpoint(out,arm,name):
    family=name.rsplit('-s',1)[0]
    n=load(out/'epochs.json')['families'][family]['selected']
    return existing_training(arm,out)/name/f'epoch-{n:03d}.pt',n


def export(model,data,out,kind,base,epoch,k,readout,arm,name):
    import torch
    from train_head import native_input

    ids=[]
    outside=[]
    for i in range(0,len(data),32):
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            selected,anchors=readout(data.prefix[i:i+32],data.aux[i:i+32])
        ids.append(selected)
        if anchors is not None:
            outside.append((selected[:,None]!=anchors).all(1).cpu().numpy())
    chosen=torch.cat(ids)
    path=out/f'{kind}-k{k}.npz'
    np.savez(path,token=data.tokens,poses=native_input(model,chosen),action_id=chosen.cpu().numpy())
    return {'name':f'{arm}--{name}--{kind}-k{k}','path':str(path),'interval':.1,
            'epoch':epoch,'K':k,'prior':.025,'checkpoint':str(base),
            'outside_fraction':float(np.concatenate(outside).mean()) if outside else None}


def export_worker(out,rank,residual):
    import torch
    from develop import load_head,calibrate
    from residual_transport import ResidualTransport
    from train_head import Population,atomic_checkpoint

    name,_,seed=configs()[rank]
    device=torch.device('cuda:0')
    for arm in ARMS:
        base,epoch=selected_checkpoint(out,arm,name)
        train,tune=populations(arm)
        dev=Population(tune,device)
        if dev.tokens.tolist()!=load(DEV)['tokens']:
            raise ValueError('Official development order changed')
        d=out/'actions'/arm/name
        d.mkdir(parents=True,exist_ok=True)
        model=load_head(base,device)
        result=[export(model,dev,d,'direct',base,epoch,k,
                       lambda p,a:model.decide(p,a,k=k,prior_weight=.025),arm,name) for k in (16,64)]
        if residual and name.startswith('executed-executed-'):
            head=ResidualTransport(model,TABLE,device,'executed')
            training=Population(train,device,True)
            calibrate(head,training,seed,400,48)
            atomic_checkpoint(d/'residual.pt',{'gate':head.gate.state_dict(),'log_range':head.log_range.cpu().detach(),
                'log_bandwidth':head.log_bandwidth.cpu().detach(),'space':'executed','neighbors':head.neighbors})
            del training
            result.extend(export(model,dev,d,'residual',base,epoch,k,
                lambda p,a:head.decide(p,a,k=k,prior_weight=.025),arm,name) for k in (16,64))
            del head
        atomic_json(d/'policies.json',{'policies':result})
        del model,dev
        torch.cuda.empty_cache()


def ensemble_worker(out,rank,residual):
    import torch
    from deploy_policy import FrozenPolicy
    from train_head import Population

    arm=ARMS[rank//len(FAMILIES)]
    family=FAMILIES[rank%len(FAMILIES)]
    name=family+'-ensemble'
    d=out/'actions'/arm/name
    d.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda:0')
    data=Population(populations(arm)[1],device)
    members=[]
    for seed in SEEDS:
        member=f'{family}-s{seed}'
        base,epoch=selected_checkpoint(out,arm,member)
        item={'weights':str(base),'sha256':sha(base)}
        if residual and family=='executed-executed':
            readout=out/'actions'/arm/member/'residual.pt'
            item.update(readout=str(readout),readout_sha256=sha(readout))
        members.append(item)
    variants=['public','transport'] if residual and family=='executed-executed' else ['public']
    result=[]
    for variant in variants:
        for k in (16,64):
            spec={'kind':variant,'budget':k,'prior':.025,'members':members,'cells':str(CELLS),'table':str(TABLE)}
            model=FrozenPolicy(spec,device)
            kind='residual' if variant=='transport' else 'direct'
            atomic_json(d/f'{kind}-k{k}-spec.json',spec)
            result.append(export(model.heads[0],data,d,kind,base,epoch,k,model.decide,arm,name))
            result[-1]['members']=[v['weights'] for v in members]
            del model
    atomic_json(d/'policies.json',{'policies':result})


def full(out,ready,residual):
    if load(ready)['status']!='PASS':
        raise ValueError('Missing independently checked three-camera inputs')
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(devices)!=16 or len(set(devices))!=16:
        raise ValueError('One paired rank on each of the sixteen allocated devices')
    gate(out,devices)
    train,tune=populations('multi')
    jobs=[]
    for device,(name,config,seed) in zip(devices,configs(),strict=True):
        d=out/'models'/name
        original=load(ORIGINAL/name/'config.json')
        if original['epochs']!=16 or original['batch']!=64 or original['seed']!=seed:
            raise ValueError(f'Original training identity differs for {name}')
        jobs.append((name,invoke(train_command(train,tune,d,config,seed,16,64),d/'train.log',device)))
    wait_all(jobs)
    select(out)
    for mode,n in (('export',16),('ensemble',2*len(FAMILIES))):
        jobs=[]
        for rank in range(n):
            argv=[*script('backbone_a.py'),mode,'--out',out,'--rank',rank]
            if residual:
                argv.append('--residual')
            jobs.append((rank,invoke(argv,out/'worker-logs'/f'{mode}-{rank:02d}.log',devices[rank])))
        wait_all(jobs)
    rows=[item for path in sorted((out/'actions').glob('*/*/policies.json')) for item in load(path)['policies']]
    if len(rows)!=len({row['name'] for row in rows}) or len(rows)!=(96 if residual else 80):
        raise ValueError(f'Unexpected development predictions {len(rows)}')
    atomic_json(out/'policies.json',{'policies':rows})
    atomic_json(out/'PASS.json',{'status':'PASS','policies':len(rows),'tokens':1577,'weights':'paired-common-epoch'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('smoke-worker','full','export','ensemble'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arm',choices=ARMS)
    p.add_argument('--rank',type=int)
    p.add_argument('--ready',type=Path)
    p.add_argument('--residual',action='store_true')
    a=p.parse_args()
    if a.mode=='smoke-worker':
        smoke_worker(a.out.resolve(),a.arm)
    elif a.mode=='full':
        full(a.out.resolve(),a.ready,a.residual)
    elif a.mode=='export':
        export_worker(a.out.resolve(),a.rank,a.residual)
    else:
        ensemble_worker(a.out.resolve(),a.rank,a.residual)
