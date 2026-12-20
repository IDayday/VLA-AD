"""Single-device, fixed-step fitting of an independent second-stage scorer."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from heads import check
import records
import expand
import bank
from eval23 import Decision
from learn23 import atomic
from scorer24 import ARMS, READOUTS, Judge, prior, objective, select_scores

ROOT = Path(__file__).resolve().parent.parent/"noisemap23-scorer-results"
PARENTS = {"pilot":"FullParts", "dense":"Dense4096"}


def frozen(parent,device):
    proof = json.loads((ROOT/"runs.json").read_bytes())["fits"][parent]["weights"]["pool"]
    teacher = Decision(Path(os.environ["OLD"])/parent,16,device)
    check(teacher.signature==proof and teacher.recipe=="parts","unrecognized base checkpoint")
    return teacher.net.requires_grad_(False).eval(),proof


class PoolRows(Dataset):
    def __init__(self,frames,ids,logs,p,y,seed=19):
        self.frames,self.ids,self.logs = frames,ids,logs
        self.w = records.weights(logs)
        self.p,self.y,self.seed = p,y,seed
        check(len(ids)==len(logs)==len(set(ids))>0,"row identity")
        check(p.shape[1:] in ((16,8,3),(3,8,8,3)) and p.shape[:-2]+(9,)==y.shape
              and len(ids)==len(p) and np.isfinite(p).all(),"order/layout")
        records.base.validate(y)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self,pair):
        i,r = pair
        row = self.ids[i]
        p,y = self.p[i],self.y[i]
        if p.ndim==4:
            ix = records.slots(row,r,self.seed)
            p,y = p[ix],y[ix]
        return (*self.frames(row),p.astype("f"),y.astype("f"),self.w[i])


def datasets(a):
    old,new,p1 = [Path(os.environ[k]) for k in ("OLD","NEW","P1")]
    _,orig,inner,_ = records.datasets(SimpleNamespace(extra=0,pre_steps=0,mixed=False,seed=19))
    valid = PoolRows(inner.frames,inner.ids,inner.logs,inner.p,inner.y,2317)
    if a.tier=="pilot":
        folder = old/"extra"
        n = expand.STAGE2
        ids,x,p,y,g = expand.extra(folder,new,p1,n)
        inner.frames.verify(ids,x)
        receipt = json.loads((ROOT/"extra-verify-26222.json").read_bytes())
        order = expand.layout(new,p1)[0]
        files = (folder/f"score-{i}.npz" for _,i,_ in expand.chunks(order,n))
        digest = hashlib.sha256(b"".join(bytes.fromhex(expand.sha(f)) for f in files)).hexdigest()
        check(digest==receipt["digest"] and bank.digest(ids)==receipt["order_sha"],"pilot data changed")
    else:
        import fresh
        ids,p,y,g = fresh.load(Path(os.environ["OUT"])/"fresh",new,p1,a.limit)
    check(not set(orig.ids)&set(ids) and not set(g)&set(inner.logs),"fit leakage")
    return PoolRows(inner.frames,ids,g,p,y),valid


def prepare(batch,device):
    return tuple(t.to(device,non_blocking=True) for t in batch)


@torch.no_grad()
def validate(m,teacher,ds,device,batch):
    m.eval()
    totals = {}
    for rotation in range(3):
        batches = DataLoader(ds,batch_size=batch,sampler=[(i,rotation) for i in range(len(ds))])
        for b in batches:
            t,e,p,y,w = prepare(b,device)
            out = m(t,e,p,*prior(teacher,t,e,p))
            scores = {"base":out["base"],**{k:select_scores(out,k) for k in READOUTS}}
            for k,q in scores.items():
                j = q.argmax(1)
                sel = y[torch.arange(len(t),device=device),j]
                f = sel[:,7]
                v = f*(sel[:,8]==j//2)
                for label,metric in (("S",sel[:,0]),("F",f),("W",v),("WS",sel[:,0]*v)):
                    key = k+"_"+label
                    totals[key] = totals.get(key,0.)+(w*metric).sum().item()
    return {k:100*v/(3*len(ds)) for k,v in totals.items()}


def fit(a,pair,teacher,signature,device):
    tr,va = pair
    meta = {k:v for k,v in vars(a).items() if k not in ("dest","resume","workers")}
    meta.update(parent=PARENTS[a.tier],teacher=signature,train=len(tr),valid=len(va),
                logs=len(np.unique(tr.logs)),rows=bank.digest(tr.ids),plans=bank.digest(tr.p),
                outcomes=bank.digest(tr.y),Q_exposures=a.batch*a.steps*16)
    a.dest.mkdir(parents=True,exist_ok=a.resume)
    torch.manual_seed(a.seed)
    judge = Judge(a.arm,width=a.width).to(device)
    opt = torch.optim.AdamW(judge.parameters(),lr=a.lr,weight_decay=.01)
    start,best,history = 0,None,[]
    if a.resume:
        d = torch.load(a.dest/"last.pt",weights_only=True,map_location="cpu")
        check(d["meta"]==meta,"changed inputs")
        judge.load_state_dict(d["model"])
        opt.load_state_dict(d["opt"])
        start,history,best = d["step"],d["history"],d["best"]
    else:
        atomic(a.dest/"run.json",meta)
    batches = records.StepBatches(len(tr),a.steps,a.batch,a.seed,0,1,start)
    it = DataLoader(tr,batch_sampler=batches,num_workers=a.workers,pin_memory=device.type=="cuda")
    sums,count = {},0
    for step,b in enumerate(it,start+1):
        torch.manual_seed(100003*a.seed+step)
        judge.train()
        frac = (step-1)/a.steps
        lr = a.lr*(min(1.,step/(a.steps*.1)) if frac<.1 else .5+.5*math.cos(math.pi*(frac-.1)/.9))
        for group in opt.param_groups:
            group["lr"] = lr
        t,e,p,y,w = prepare(b,device)
        opt.zero_grad(set_to_none=True)
        out = judge(t,e,p,*prior(teacher,t,e,p))
        terms = objective(out,y,w,a.arm)
        loss = sum(terms.values())
        check(torch.isfinite(loss).item(),"nonfinite")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(judge.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        for k,v in terms.items():
            sums[k] = sums.get(k,0.)+v.detach()
        count += 1
        if step%a.interval and step!=a.steps:
            continue
        metrics = validate(judge,teacher,va,device,a.eval_batch)
        primary = metrics["free_S"]
        if best is None or primary>best["S"]:
            best = dict(step=step,S=primary)
            atomic(a.dest/"best.pt",dict(model=judge.state_dict(),meta=meta,step=step))
        history.append(dict(step=step,train={k:v.item()/count for k,v in sums.items()},val=metrics))
        atomic(a.dest/"last.pt",dict(meta=meta,step=step,model=judge.state_dict(),opt=opt.state_dict(),
                                     history=history,best=best))
        atomic(a.dest/"fit.json",dict(meta=meta,history=history,best=best,complete=step==a.steps))
        print(step,history[-1],best,flush=True)
        sums,count = {},0


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("dest",type=Path)
    p.add_argument("--tier",choices=PARENTS,required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--lr",type=float,default=2e-4)
    for k,n in dict(limit=16384,steps=2048,batch=64,interval=512,width=128,seed=19,workers=2,eval_batch=16).items():
        p.add_argument("--"+k.replace("_","-"),type=int,default=n)
    a = p.parse_args(argv)
    check(min(a.lr,a.steps,a.interval,a.batch,a.eval_batch,a.width)>0 and a.seed>=0,"budget")
    return a


if __name__=="__main__":
    a = parse()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net,signature = frozen(PARENTS[a.tier],device)
    fit(a,datasets(a),net,signature,device)
