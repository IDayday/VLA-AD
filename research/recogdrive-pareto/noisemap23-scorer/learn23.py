"""Fixed-update controls for label supply, scene memory and source. CPU or CUDA torchrun."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP

from heads import Scorer, losses, outputs, weights_for_readout, check
from records import datasets, StepBatches, exposure


def atomic(path,doc):
    tmp = path.with_suffix(".partial")
    if path.suffix==".json":
        tmp.write_text(json.dumps(doc,indent=1,allow_nan=False)+"\n")
    else:
        torch.save(doc,tmp)
    tmp.replace(path)


def move(data,device):
    return {k:v.to(device,non_blocking=True) for k,v in data.items()}


def modes(recipe):
    if recipe=="scalar":
        return ("score",)
    if recipe=="both":
        return ("formula","score")
    return ("formula",)


@torch.no_grad()
def validate(model,data,a,device):
    # All held heads use the same two-per-class validation draws and log weights.
    model.eval()
    result = {}
    req = torch.arange(8,device=device).repeat_interleave(2)[None]
    for rotation in range(3):
        sampler = [(i,rotation) for i in range(len(data))]
        loader = DataLoader(data,batch_size=a.eval_batch,sampler=sampler,num_workers=a.workers)
        for batch in loader:
            b = move(batch,device)
            v,q,_ = model(b["tokens"],b["state"],b["plans"])
            v = v.sigmoid()
            rows = torch.arange(len(v),device=device)
            label = b["label"][...,0]
            picked = {"one":b["value"][rows,v.argmax(1)]}
            readouts = outputs(q)
            for r in modes(a.recipe):
                for alpha in (0.,.5,1.):
                    values = weights_for_readout(readouts[r],v,req.expand(len(v),-1),alpha)
                    picked[f"{r}_{alpha}"] = label[rows,values.argmax(1)]
            for name,s in picked.items():
                result[name] = result.get(name,0.)+float((s*b["weight"]).sum())
    return {k:100*v/(3*len(data)) for k,v in result.items()}


def train(a,data,device,rank=0,world=1):
    stage,trainset,valid,sha = data
    cfg = dict(memory=a.memory,width=a.width,layers=a.layers)
    stamp = {k:v for k,v in vars(a).items() if k not in ("dest","extra_dir","resume","workers")}
    stamp.update(world=world,sha=sha,train=len(trainset),valid=len(valid),pre_rows=len(stage) if stage else 0,
                 rows=hashlib.sha256(trainset.ids.tobytes()).hexdigest())
    if rank==0:
        a.dest.mkdir(parents=True,exist_ok=a.resume)
        if not a.resume:
            atomic(a.dest/"run.json",stamp)
        else:
            check(json.loads((a.dest/"run.json").read_bytes())==stamp,"config changed")
        if not a.resume:
            dose = {"main":exposure(trainset,a.steps,a.batch,a.seed)}
            if stage:
                dose["pre"] = exposure(stage,a.pre_steps,a.batch,a.seed)
            atomic(a.dest/"dose.json",dose)
    if world>1:
        dist.barrier()
    torch.manual_seed(a.seed)
    net = Scorer(**cfg).to(device)
    if world>1:
        model = DDP(net,device_ids=[device.index] if device.type=="cuda" else None,
                    find_unused_parameters=True,broadcast_buffers=False)
    else:
        model = net
    pre = a.pre_steps
    end = pre+a.steps
    best,history,start = {},[],0
    opt = None
    resume = None
    if a.resume:
        resume = torch.load(a.dest/"last.pt",map_location="cpu",weights_only=True)
        check(resume["stamp"]==stamp,"resume identity")
        start,best,history = resume["step"],resume["best"],resume["history"]
        net.load_state_dict(resume["weights"])
    for source,offset,nsteps in ((stage,0,pre),(trainset,pre,a.steps)):
        if source is None or start>=offset+nsteps:
            continue
        # Reset optimizer and its schedule at the boundary for all treatments, including repeat.
        sampler = StepBatches(len(source),nsteps,a.batch,a.seed,rank,world,max(start-offset,0))
        loader = DataLoader(source,batch_sampler=sampler,num_workers=a.workers,pin_memory=device.type=="cuda")
        opt = torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.01)
        if start>offset:
            opt.load_state_dict(resume["opt"])
        running,count = {},0
        for j,batch in enumerate(loader,sampler.start):
            step = offset+j+1
            model.train()
            # Separate dropout stream per worker, reproducible after restart.
            torch.manual_seed(a.seed+100003*rank+step)
            frac = (j+1)/nsteps
            warm = min(.1, max(0.,1.-1/nsteps))
            ratio = (frac/warm if warm>0 and frac<=warm else
                     .5+.5*math.cos(math.pi*max(0,j/nsteps-warm)/(1-warm)))
            for group in opt.param_groups:
                group["lr"] = a.lr*ratio
            b = move(batch,device)
            # Repeat pretraining uses identical Q-only updates as narrow/wide pretraining.
            if step<=pre:
                b.pop("value",None)
            opt.zero_grad(set_to_none=True)
            amp = (torch.autocast("cuda",dtype=torch.bfloat16)
                   if device.type=="cuda" and torch.cuda.is_bf16_supported() else nullcontext())
            with amp:
                pieces = losses(model,b,a.recipe)
                loss = sum(pieces.values())
            check(torch.isfinite(loss).item(),"nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            for key,val in pieces.items():
                running[key] = running.get(key,0.)+val.detach()
            count += 1
            if (j+1)%a.interval and j+1!=nsteps:
                continue
            report = torch.stack([s/count for s in running.values()])
            if world>1:
                dist.all_reduce(report)
                report /= world
                dist.barrier()
            if rank==0:
                row = dict(step=step,train=dict(zip(running,report.cpu().tolist())))
                if step>pre:
                    val = validate(net,valid,a,device)
                    row["val"] = val
                    # Fixed primary pool readout. No external tuning of the mixing strength.
                    readout = modes(a.recipe)[0]
                    for kind,metric in (("one","one"),("pool",readout+"_0.0")):
                        if kind not in best or val[metric]>best[kind]["S"]:
                            best[kind] = dict(step=step,S=val[metric])
                            atomic(a.dest/(kind+".pt"),dict(config=cfg,weights=net.state_dict(),
                                   kind=kind,readout=readout,stamp=stamp,step=step))
                history.append(row)
                atomic(a.dest/"last.pt",dict(step=step,weights=net.state_dict(),opt=opt.state_dict(),
                                             best=best,history=history,stamp=stamp))
                atomic(a.dest/"fit.json",dict(config=stamp,best=best,history=history,complete=step==end))
                print(step,row,best,flush=True)
            if world>1:
                dist.barrier()
            running,count = {},0


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dest",type=Path)
    ap.add_argument("--extra-dir",type=Path)
    ap.add_argument("--extra",type=int,default=0)
    ap.add_argument("--memory",choices=["state","mean","full"],default="full")
    ap.add_argument("--recipe",choices=["scalar","ga","parts","both","chain"],default="parts")
    ap.add_argument("--source",choices=["none","repeat","narrow","wide"],default="none")
    ap.add_argument("--mixed",action="store_true")
    ap.add_argument("--resume",action="store_true")
    for name,value in (("seed",19),("width",256),("layers",4),("batch",64),("eval-batch",16),
                       ("workers",2),("steps",2048),("pre-steps",0),("interval",512),("bank-k",16)):
        ap.add_argument("--"+name,type=int,default=value)
    ap.add_argument("--lr",type=float,default=2e-4)
    a = ap.parse_args(argv)
    check(a.steps>0 and a.pre_steps>=0 and min(a.interval,a.bank_k,a.batch,a.eval_batch)>0,"budget")
    check((a.source=="none")==(a.pre_steps==0),"specify source and pre-steps together")
    check(not a.extra or a.extra_dir is not None,"need extra directory")
    check(a.source!="repeat" or a.bank_k==16,"repeat needs K=16")
    return a


if __name__=="__main__":
    a = parse()
    world,rank,local = [int(os.environ.get(k,d)) for k,d in
                        (("WORLD_SIZE",1),("RANK",0),("LOCAL_RANK",0))]
    dev = torch.device("cuda",local) if torch.cuda.is_available() else torch.device("cpu")
    if dev.type=="cuda":
        torch.cuda.set_device(dev)
    if world>1:
        from datetime import timedelta
        dist.init_process_group("nccl" if dev.type=="cuda" else "gloo",timeout=timedelta(minutes=90))
    try:
        train(a,datasets(a),dev,rank,world)
    finally:
        if world>1:
            dist.destroy_process_group()
