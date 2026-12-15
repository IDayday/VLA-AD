"""Fit matched 1,024-command clean heads to three backbone feature layouts."""

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from backbone_a import DEV,FIXTURE,ROOT,invoke,load,script,sha,wait_all
from backbone_data import MULTI
from clean_head import CleanConfig,CleanHead
from clean_train import Inputs,evaluate
from pack_labels import atomic_json
from train_head import atomic_checkpoint,seeded

ARMS=('front','multi','qwen')
SEEDS=(1202,1203,1204)
WIDTHS={'front':1536,'multi':1536,'qwen':2560}
BANK=ROOT/'cache/clean_bank'
PAIR=ROOT/'cache/qdrive_prefix-corpus'
GEOMETRY=ROOT/'cache/clean-execution/geometry.npz'
TRAIN_SIZE={'TRAIN-4k':4000,'TRAIN-20k':20000,'TRAIN-full':85813}
VARIANTS={
    'executed-dense':CleanConfig(geometry='executed',readout='dense',probe_selection='topk',budget=8),
    'executed-residual':CleanConfig(geometry='executed',readout='transport',probe_selection='cover',budget=8),
    'nominal-topk':CleanConfig(geometry='nominal',readout='shortlist',probe_selection='topk',budget=8),
}


class BackboneCleanHead(CleanHead):
    def __init__(self,cfg,native_width,device):
        super().__init__(cfg,GEOMETRY,device)
        # The normalization has no learned input-width parameters. Only the
        # supervised projection changes its weight shape across backbones.
        self.project=nn.Sequential(nn.LayerNorm(native_width,elementwise_affine=False),
                                   nn.Linear(native_width,cfg.width),nn.LayerNorm(cfg.width)).to(device)


def series():
    return [(arm,variant,seed) for variant in VARIANTS for arm in ARMS for seed in SEEDS]


def name(variant,seed):
    return f'{variant}-s{seed}'


def data_paths(a,arm):
    if a.smoke:
        if arm=='qwen':
            return (ROOT/'cache/qdrive_prefix-pair-fixture/qwen/TRAIN-20k',
                    FIXTURE/'qwen-pair/qwen/TUNE-dev')
        return FIXTURE/'data'/arm/'TRAIN',FIXTURE/'data'/arm/'TUNE'
    if arm=='qwen':
        return a.qwen_train or PAIR/'qwen'/a.train_panel,a.qwen_tune or PAIR/'qwen/TUNE-dev'
    if arm=='front':
        return a.front_train or ROOT/'cache/corpus-v1/TRAIN',MULTI/'front-TUNE-dev'
    return a.multi_train or MULTI/'TRAIN',MULTI/'TUNE-dev'


def dataset(a,arm,scope):
    path=data_paths(a,arm)[0 if scope=='TRAIN' else 1]
    panel=a.train_panel if scope=='TRAIN' else 'TUNE-dev'
    inputs=Inputs(path,BANK,panel,torch.device('cuda:0'),2 if a.smoke else None,scope)
    expected=2 if a.smoke else (TRAIN_SIZE[panel] if scope=='TRAIN' else 1577)
    if len(inputs)!=expected or inputs.prefix.shape!=(expected,67,WIDTHS[arm]) or inputs.ids.shape!=(expected,64):
        raise ValueError(f'Unaligned native observations or clean labels {arm}/{panel}')
    return inputs


def gate_identity(a,arm):
    train,dev=data_paths(a,arm)
    return {'train':str(train),'dev':str(dev),
            'train_receipt_sha256':sha(train/'complete.json'),'dev_receipt_sha256':sha(dev/'complete.json')}


def fit(a,arm,variant,seed,dest):
    device=torch.device('cuda:0')
    train=dataset(a,arm,'TRAIN')
    dev=dataset(a,arm,'TUNE')
    if set(train.logs)&set(dev.logs):
        raise ValueError('Log recorded in training and development')
    seeded(seed)
    cfg=VARIANTS[variant]
    model=BackboneCleanHead(cfg,WIDTHS[arm],device)
    if len(model.poses)!=1024:
        raise ValueError('Wrong independent TRAIN vocabulary')
    op=torch.optim.AdamW(model.parameters(),lr=4e-4,weight_decay=.04)
    epochs,batch=(1,2) if a.smoke else (a.epochs,a.batch)
    steps=math.ceil(len(train)/batch)*epochs
    warm=min(120,max(1,steps//15))
    def rate(i):
        return (i+1)/warm if i<warm else .08+.92*.5*(1+math.cos(math.pi*(i-warm)/max(steps-warm,1)))
    sch=torch.optim.lr_scheduler.LambdaLR(op,rate)
    dest.mkdir(parents=True,exist_ok=True)
    resume=dest/'resume.pt'
    contract={'seed':seed,'config':asdict(cfg),'arm':arm,'width':WIDTHS[arm],'train_panel':a.train_panel,
              'epochs':epochs,'batch':batch,'inputs':gate_identity(a,arm),
              'geometry_sha256':sha(GEOMETRY),'torch':str(torch.__version__)}
    history=[]
    start_epoch=0
    if resume.exists():
        saved=torch.load(resume,map_location='cpu',weights_only=False)
        if saved['contract']!=contract:
            raise ValueError('Clean resume identity changed')
        model.load_state_dict(saved['model'])
        op.load_state_dict(saved['optimizer'])
        sch.load_state_dict(saved['scheduler'])
        history=saved['history']
        start_epoch=saved['epoch']
    began=time.monotonic()
    for epoch in range(start_epoch+1,epochs+1):
        seeded(seed+7919*epoch)
        model.train()
        total=torch.zeros((),device=device)
        for i,rows in enumerate(torch.randperm(len(train),device=device).split(batch)):
            op.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=model.losses(train.prefix[rows],train.aux[rows],train.labels[rows],train.ids[rows],train.values[rows])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            op.step()
            sch.step()
            total+=loss.detach()
            if i==0 or (i+1)%200==0:
                print(json.dumps({'epoch':epoch,'step':i+1,'loss':float(total)/(i+1)}),flush=True)
        value=evaluate(model,dev,cfg.budget)
        value.update(epoch=epoch,train_loss=float(total)/math.ceil(len(train)/batch))
        if not all(math.isfinite(value[k]) for k in ('v1','v2_no_ec','train_loss')):
            raise FloatingPointError('Nonfinite clean fit')
        history.append(value)
        atomic_json(dest/'history.json',{'epochs':history})
        checkpoint={'model':model.state_dict(),'config':asdict(cfg),'native_width':WIDTHS[arm],'epoch':epoch,
                    'seed':seed,'contract':contract}
        if epoch==1 or epoch%4==0 or epoch==epochs:
            atomic_checkpoint(dest/f'epoch-{epoch:03d}.pt',checkpoint)
            atomic_checkpoint(resume,checkpoint|{'optimizer':op.state_dict(),'scheduler':sch.state_dict(),'history':history})
    result={'status':'PASS','train':len(train),'dev':len(dev),'width':WIDTHS[arm],
            'peak_device_bytes':torch.cuda.max_memory_allocated(),'seconds':time.monotonic()-began}
    if a.smoke:
        evaluate(model,dev,8,out=dest/'prediction.npz')
        result['history']=history[-1]
    atomic_json(dest/'PASS.json',result)


def common_epochs(out):
    best={}
    for variant in VARIANTS:
        arms=[]
        for arm in ARMS:
            for seed in SEEDS:
                folder=out/'models'/arm/name(variant,seed)
                arms.append({item['epoch']:item for item in load(folder/'history.json')['epochs']
                             if (folder/f"epoch-{item['epoch']:03d}.pt").is_file()})
        valid=set.intersection(*(set(state) for state in arms))
        values={epoch:float(np.mean([(h[epoch]['v1']+h[epoch]['v2_no_ec'])*.5 for h in arms])) for epoch in sorted(valid)}
        best[variant]={'epoch':max(values,key=values.get),'proxy_by_epoch':values}
    atomic_json(out/'epochs.json',{'families':best,'development_sha256':sha(DEV),
        'rule':'mean_v1_v2_proxy_across_three_backbones_and_three_matched_seeds_earliest_tie'})


def export(a,arm,variant,seed):
    model_dir=a.out/'models'/arm/name(variant,seed)
    epoch=load(a.out/'epochs.json')['families'][variant]['epoch']
    path=model_dir/f'epoch-{epoch:03d}.pt'
    checkpoint=torch.load(path,map_location='cpu',weights_only=False)
    model=BackboneCleanHead(CleanConfig(**checkpoint['config']),checkpoint['native_width'],'cuda:0')
    model.load_state_dict(checkpoint['model'])
    dev=dataset(a,arm,'TUNE')
    if dev.tokens.tolist()!=load(DEV)['tokens']:
        raise ValueError('Clean development tokens disagree with official scoring panel')
    root=a.out/'actions'/arm/name(variant,seed)
    root.mkdir(parents=True,exist_ok=True)
    result=[]
    for mode in ('menu','all'):
        budgets=(64 if mode=='menu' else 1024,) if variant=='executed-dense' else (8,16)
        for k in budgets:
            label=f'{mode}-k{k}'
            out=root/f'{label}.npz'
            evaluate(model,dev,k,mode,batch=32 if k==1024 else 48,out=out)
            result.append({'name':f'{arm}--{name(variant,seed)}--{label}','path':str(out),'interval':.5,
                           'epoch':epoch,'K':k,'checkpoint':str(path),'vocabulary':1024})
    atomic_json(root/'policies.json',{'policies':result})


def arguments(a):
    result=['--train-panel',a.train_panel,'--epochs',a.epochs,'--batch',a.batch]
    for option in ('qwen_train','qwen_tune','front_train','multi_train'):
        value=getattr(a,option)
        if value is not None:
            result.extend(('--'+option.replace('_','-'),value.resolve()))
    return result


def gate(a,devices):
    jobs=[]
    for rank,card in enumerate(devices):
        d=a.out/'target-gate'/f'rank-{rank:02d}'
        argv=[*script('backbone_b.py'),'smoke','--out',d,'--arm','qwen']
        jobs.append((rank,invoke(argv,d/'launch.log',card)))
    wait_all(jobs)
    base=FIXTURE/'b'/ 'qwen'
    reference=load(base/'PASS.json')['history']
    bits=np.load(base/'prediction.npz')
    receipts=[]
    for rank in range(16):
        dest=a.out/'target-gate'/f'rank-{rank:02d}'
        values=load(dest/'PASS.json')['history']
        diff=max(abs(reference[key]-values[key]) for key in ('train_loss','v1','v2_no_ec'))
        with np.load(dest/'prediction.npz') as predictions:
            exact=all(np.array_equal(bits[key],predictions[key]) for key in ('token','poses','action_id'))
        if diff>1e-4 or not exact:
            raise ValueError(f'Qwen clean first step differs on target rank {rank}: {diff}, exact={exact}')
        receipts.append({'rank':rank,'prediction_bit_exact':exact,'loss_and_proxy_atol':diff})
    bits.close()
    atomic_json(a.out/'target-gate/PASS.json',{'status':'PASS','ranks':receipts,'reference':str(base/'PASS.json')})


def schedule(a,mode,devices):
    pending=list(enumerate(series()))
    free=list(devices)
    active={}
    failures=[]
    while pending or active:
        while pending and free:
            rank,(arm,variant,seed)=pending.pop(0)
            card=free.pop(0)
            log=a.out/'workers'/mode/arm/f'{name(variant,seed)}.log'
            argv=[*script('backbone_b.py'),mode,'--out',a.out,'--rank',rank,*arguments(a)]
            active[rank]=(invoke(argv,log,card),card)
        for rank,(child,card) in list(active.items()):
            done=child.poll()
            if done is None:
                continue
            if done:
                failures.append((rank,done))
            free.append(card)
            del active[rank]
        if active:
            time.sleep(2)
    if failures:
        raise RuntimeError(f'Failed clean {mode} ranks {failures}')


def full(a):
    cards=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(cards)!=16 or len(set(cards))!=16:
        raise ValueError('The clean paired campaign uses exactly 16 allocated devices')
    # Read only identities before claiming accelerator correctness.
    for arm in ARMS:
        for path in data_paths(a,arm):
            if load(path/'complete.json')['status']!='PASS':
                raise ValueError(f'Missing complete feature corpus {path}')
    gate(a,cards)
    schedule(a,'fit',cards)
    common_epochs(a.out)
    schedule(a,'export',cards)
    policies=[p for doc in sorted((a.out/'actions').glob('*/*/policies.json')) for p in load(doc)['policies']]
    if len(policies)!=90 or len({p['name'] for p in policies})!=90:
        raise ValueError('Unexpected clean evaluation coverage')
    atomic_json(a.out/'policies.json',{'policies':policies})
    atomic_json(a.out/'PASS.json',{'status':'PASS','fits':27,'policies':90,'vocabulary':1024,'dev_rows':1577,
        'fit_panel':a.train_panel,'widths':WIDTHS,'epochs':a.epochs,'batch':a.batch})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('smoke','fit','export','full'))
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--arm',choices=ARMS)
    p.add_argument('--variant',choices=tuple(VARIANTS),default='executed-residual')
    p.add_argument('--rank',type=int)
    p.add_argument('--train-panel',choices=tuple(TRAIN_SIZE),default='TRAIN-20k')
    p.add_argument('--epochs',type=int,default=24)
    p.add_argument('--batch',type=int,default=64)
    for key in ('qwen-train','qwen-tune','front-train','multi-train'):
        p.add_argument('--'+key,type=Path)
    a=p.parse_args()
    a.out=a.out.resolve()
    a.smoke=a.mode=='smoke'
    if a.smoke:
        fit(a,a.arm,a.variant,1202,a.out)
    elif a.mode=='full':
        full(a)
    else:
        arm,variant,seed=series()[a.rank]
        if a.mode=='fit':
            fit(a,arm,variant,seed,a.out/'models'/arm/name(variant,seed))
        else:
            export(a,arm,variant,seed)
