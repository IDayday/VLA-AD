"""Train or evaluate a new action head. All supervision stays inside NAVTRAIN."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import resource
import time

import numpy as np
import torch

from action_head import ActionHead, HeadConfig, utility_labels
from pack_labels import atomic_json

ROOT=Path(__file__).resolve().parents[1]


class Population:
    def __init__(self, directory, device, supervised=False, limit=None):
        self.root=Path(directory)
        info=json.loads((self.root/'complete.json').read_text())
        self.split=info['split']
        if info['status']!='PASS' or supervised and self.split not in ('TRAIN','TUNE'):
            raise ValueError('Unexpected population')
        self.tokens=np.load(self.root/'tokens.npy')[:limit]
        self.logs=np.load(self.root/'logs.npy')[:limit]
        self.device=device
        for name in ('prefix','aux',*(('labels','metrics') if supervised else ())):
            arr=np.load(self.root/f'{name}.npy',mmap_mode='c')[:limit]
            if len(arr)!=len(self.tokens):
                raise ValueError('Unaligned row counts')
            setattr(self,name,torch.from_numpy(arr).to(device))

    def __len__(self):
        return len(self.tokens)


def seeded(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def atomic_checkpoint(path,content):
    tmp=path.with_suffix('.pending')
    torch.save(content,tmp)
    tmp.replace(path)


def native_input(model,ids):
    return model.commands[ids].float().cpu().numpy()


@torch.no_grad()
def evaluate(model, population, batch, audit, out=None, k=None, prior_weight=None, blend=.25, indices=None):
    model.eval()
    ids_all=[]
    summaries=[]
    selected=np.arange(len(population)) if indices is None else np.array(indices,dtype=np.int64)
    for start in range(0,len(selected),batch):
        ix=torch.as_tensor(selected[start:start+batch],device=population.device)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            ids,shortlist=model.decide(population.prefix[ix],population.aux[ix],k=k,prior_weight=prior_weight,blend=blend)
        ids_all.append(ids)
        if audit:
            metrics=population.metrics[ix].transpose(1,2)
            rows=torch.arange(len(ids),device=ids.device)
            chosen=metrics[rows,ids].float()/250.
            u=utility_labels(chosen)
            shortlist_labels=metrics.gather(1,shortlist[:,:,None].expand(-1,-1,8)).float()/250.
            cap=utility_labels(shortlist_labels).amax(1)
            ade=(model.poses[ids,:,:2]-population.labels[ix,:,:2]).norm(dim=-1).mean(-1)
            summaries.append(torch.cat([u,cap,chosen,ade[:,None]],dim=1).cpu().numpy())
    ids=torch.cat(ids_all)
    if out:
        out=Path(out)
        out.parent.mkdir(parents=True,exist_ok=True)
        tmp=out.with_suffix('.pending.npz')
        np.savez(tmp,token=population.tokens[selected],poses=native_input(model,ids),action_id=ids.cpu().numpy())
        tmp.replace(out)
    if not audit:
        return {'count':len(ids)}
    scene=np.concatenate(summaries)
    if out:
        np.savez(out.with_suffix('.diagnostic.npz'),token=population.tokens[selected],metrics=scene)
    means=scene.mean(0,dtype=np.float64).tolist()
    return {'count':len(ids),'historical_proxy_v1':means[0],'historical_proxy_v2':means[1],
            'shortlist_best_proxy_v1':means[2],'shortlist_best_proxy_v2':means[3],
            'subscores':means[4:12],'nominal_ADE_m':means[-1]}


def train(args):
    device=torch.device(args.device)
    seeded(args.seed)
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    cfg=HeadConfig(**json.loads(args.config.read_text()))
    train=Population(args.train,device,True,args.limit)
    tune=Population(args.tune,device,True,args.tune_limit)
    if train.split!='TRAIN' or (not args.smoke and tune.split!='TUNE'):
        raise ValueError('Fitting and tuning require development splits')
    if not args.smoke and len(set(train.logs)&set(tune.logs)):
        raise ValueError('Drive overlap')
    if args.smoke:
        dev_ix=np.arange(len(tune))
    else:
        panel_path=ROOT/'evidence/native/tune-panels/dev.json'
        token_index={t:i for i,t in enumerate(tune.tokens)}
        dev_ix=np.array([token_index[t] for t in json.loads(panel_path.read_text())['tokens']])
    feat_hash=json.loads((train.root/'complete.json').read_text())['source_index_sha256']
    identity={'seed':args.seed,'config':asdict(cfg),'train_hash':feat_hash,
              'train_count':len(train),'tune_count':len(tune),'epochs':args.epochs,
              'batch':args.batch,'lr':args.lr,'weight_decay':.04,'smoke':args.smoke,
              'cells_hash':hashlib.sha256(args.cells.read_bytes()).hexdigest(),
              'torch':str(torch.__version__),'device':torch.cuda.get_device_name(device)}
    if (out/'config.json').exists() and json.loads((out/'config.json').read_text())!=identity:
        raise ValueError('Run identity changed')
    atomic_json(out/'config.json',identity)
    model=ActionHead(cfg,args.cells,args.table,device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.04)
    per_epoch=math.ceil(len(train)/args.batch)
    steps=per_epoch*args.epochs
    warm=min(350,max(1,steps//18))
    def lr_ratio(s):
        if s<warm:
            return (s+1)/warm
        return .08+.92*.5*(1+math.cos(math.pi*(s-warm)/max(1,steps-warm)))
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lr_ratio)
    start_epoch=0
    resume=out/'resume.pt'
    if resume.exists():
        checkpoint=torch.load(resume,map_location='cpu',weights_only=False)
        model.load_state_dict(checkpoint['model']);opt.load_state_dict(checkpoint['optimizer']);scheduler.load_state_dict(checkpoint['scheduler'])
        start_epoch=checkpoint['epoch']
    val_history=[]
    history_path=out/'history.json'
    if history_path.exists():
        val_history=json.loads(history_path.read_text())['epochs'][:start_epoch]
    begin=time.monotonic()
    print(json.dumps({'event':'loaded','parameters':sum(p.numel() for p in model.parameters()),**identity}),flush=True)
    for epoch in range(start_epoch+1,args.epochs+1):
        seeded(args.seed+epoch*7919)
        model.train()
        order=torch.randperm(len(train),device=device)
        rolling=torch.zeros((),device=device)
        for j in range(per_epoch):
            ids=order[j*args.batch:(j+1)*args.batch]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss,parts=model.losses(train.prefix[ids],train.aux[ids],train.labels[ids],train.metrics[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step();scheduler.step()
            rolling+=loss.detach()
            if j in (0,5) or (j+1)%200==0:
                value=rolling.item()/(j+1)
                if not math.isfinite(value):
                    raise FloatingPointError('Nonfinite training loss')
                print(json.dumps({'epoch':epoch,'step':j+1,'steps':per_epoch,'loss':value,
                                  'seconds':round(time.monotonic()-begin,2)}),flush=True)
        summary=evaluate(model,tune,args.eval_batch,True,indices=dev_ix)
        summary.update(epoch=epoch,train_loss=rolling.item()/per_epoch,seconds=time.monotonic()-begin)
        val_history.append(summary)
        atomic_json(history_path,{'epochs':val_history})
        checkpoint={'model':model.state_dict(),'config':asdict(cfg),'epoch':epoch,'seed':args.seed}
        if epoch%args.save_every==0 or epoch==args.epochs or epoch==1:
            atomic_checkpoint(out/f'epoch-{epoch:03d}.pt',checkpoint)
        atomic_checkpoint(resume,checkpoint|{'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict()})
        print(json.dumps(summary),flush=True)
    atomic_json(out/'complete.json',{'status':'PASS','epochs':args.epochs,'peak_device_bytes':torch.cuda.max_memory_allocated(),
                'peak_host_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'history':str(history_path),
                'seconds':time.monotonic()-begin})


def infer(args):
    device=torch.device(args.device)
    checkpoint=torch.load(args.weights,map_location='cpu',weights_only=False)
    model=ActionHead(HeadConfig(**checkpoint['config']),args.cells,args.table,device)
    model.load_state_dict(checkpoint['model'])
    population=Population(args.data,device,args.audit)
    indices=None
    if args.tokens:
        if args.tokens.suffix=='.npy':
            requested=np.load(args.tokens).tolist()
        else:
            requested=json.loads(args.tokens.read_text());requested=requested.get('tokens') if isinstance(requested,dict) else requested
        mapping={t:i for i,t in enumerate(population.tokens)}
        indices=[mapping[t] for t in requested]
        if len(set(indices))!=len(indices):raise ValueError('Duplicate selected tokens')
    result=evaluate(model,population,args.eval_batch,args.audit,args.out,args.k,args.prior,args.blend,indices=indices)
    result.update(weights_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),epoch=checkpoint['epoch'],
                  seed=checkpoint['seed'],split=population.split,commands_dt=.1,shortlist=args.k or model.cfg.shortlist,
                  imitation_weight=model.cfg.imitation_weight if args.prior is None else args.prior,blend=args.blend)
    atomic_json(args.out.with_suffix('.json'),result)
    print(json.dumps(result),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest='mode',required=True)
    for name in ('train','infer'):
        p=subs.add_parser(name)
        p.add_argument('--device',default='cuda:0');p.add_argument('--out',type=Path,required=True)
        p.add_argument('--cells',type=Path,default=ROOT/'cache/cells256.npz')
        p.add_argument('--table',type=Path,default=ROOT/'cache/tracking-native-v22')
        p.add_argument('--eval-batch',type=int,default=64)
        if name=='train':
            p.add_argument('--config',type=Path,required=True);p.add_argument('--seed',type=int,default=1202)
            p.add_argument('--train',type=Path,default=ROOT/'cache/corpus-v1/TRAIN');p.add_argument('--tune',type=Path,default=ROOT/'cache/corpus-v1/TUNE')
            p.add_argument('--limit',type=int);p.add_argument('--tune-limit',type=int);p.add_argument('--smoke',action='store_true')
            p.add_argument('--epochs',type=int,default=16);p.add_argument('--batch',type=int,default=64)
            p.add_argument('--lr',type=float,default=4e-4);p.add_argument('--save-every',type=int,default=4)
        else:
            p.add_argument('--data',type=Path,required=True);p.add_argument('--weights',type=Path,required=True)
            p.add_argument('--audit',action='store_true');p.add_argument('--k',type=int);p.add_argument('--prior',type=float)
            p.add_argument('--blend',type=float,default=.25);p.add_argument('--tokens',type=Path)
    args=parser.parse_args()
    if args.mode=='train':train(args)
    else:infer(args)


if __name__=='__main__':main()
