"""Train matched conditional return and paired-advantage heads on measured candidate outcomes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from menu import TASK,NAMES,Menu,encode,sha

ROOT=TASK/"runtime/edge-evening"
ANCHOR=NAMES.index("drivor-mean")
SEEDS=tuple(range(271091,271099))
KINDS=("absolute","paired")
THRESHOLDS=(0.0,.005,.015)


def read(p):return json.loads(p.read_bytes())
def store(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(".partial");tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n");tmp.replace(p)


def load_menu(split,labels=False,small=False):
    home=ROOT/("smoke-menu" if small else "menu")/split
    meta=read(home/"complete.json")
    if list(NAMES)!=meta["arms"] or meta["commands_sha256"]!=sha(home/"commands.npz") or meta["context_sha256"]!=sha(home/"context.npy"):
        raise ValueError("Changed frozen physical menu")
    with np.load(home/"commands.npz") as d:tok=d["tokens"].astype(str);poses=torch.from_numpy(d["poses"])
    ctx=torch.from_numpy(np.load(home/"context.npy"))
    values=[]
    if labels:
        for v in ("v1","v2"):
            proof=read(home/(v+"-verified.json"));folder=home/("native-"+v);bound=read(folder/"complete.json")
            if proof["native_sha256"]!=sha(folder/"complete.json") or bound["input_sha256"]!=meta["commands_sha256"] or not np.array_equal(np.load(folder/"tokens.npy"),tok):
                raise ValueError("Native observation or candidate order changed")
            name="score" if v=="v1" else "score_no_ec"
            values.append(np.load(folder/"metrics.npy")[:,:,bound["metric_names"].index(name)].astype(np.float32))
    return tok,poses,ctx,(torch.from_numpy(np.stack(values,-1)) if labels else None)


def recordings(tokens):
    folder=TASK/"runtime/corpus-raw/TRAIN"
    labels=dict(zip(np.load(folder/"token.npy").astype(str),np.load(folder/"session.npy").astype(str),strict=True))
    return np.asarray([labels[k] for k in tokens])


def geometric_features(poses):
    enc=encode(poses).flatten(-2)
    delta=enc-enc[:,ANCHOR:ANCHOR+1]
    xy=poses[:,:,:,:2]
    # Distances to each fixed reference command provide ensemble disagreement, including exact duplicates.
    diff=xy[:,:,None]-xy[:,None,:]
    dis=torch.linalg.vector_norm(diff,dim=-1)
    return torch.cat((enc,delta,dis.mean(-1),dis[:,:,:,-1]),-1)


class Value(nn.Module):
    def __init__(self,dim,local_dim,kind):
        super().__init__()
        scales=([-1,-.7,-.5,-.3,-.15,-.07,-.03,-.01,0,.01,.03,.07,.15,.3,.5,.7,1] if kind=="paired" else
                [0,.05,.10,.2,.3,.4,.5,.6,.7,.8,.85,.9,.94,.96,.98,.99,1])
        self.register_buffer("atoms",torch.tensor(scales,dtype=torch.float32))
        for k,n in (("context",dim),("local",local_dim)):
            self.register_buffer(k+"_mean",torch.zeros(n));self.register_buffer(k+"_std",torch.ones(n))
        self.state=nn.Sequential(nn.Linear(dim,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.10),nn.Linear(128,96))
        self.command=nn.Sequential(nn.Linear(local_dim,96),nn.LayerNorm(96),nn.GELU(),nn.Linear(96,96))
        self.joint=nn.Sequential(nn.LayerNorm(288),nn.Linear(288,160),nn.GELU(),nn.Dropout(.10),nn.Linear(160,34))

    def prepare(self,c,x):
        for k,t in (("context",c),("local",x.flatten(0,1))):
            getattr(self,k+"_mean").copy_(t.mean(0));getattr(self,k+"_std").copy_(t.std(0,unbiased=False).clamp_min(.015))

    def forward(self,c,x):
        h=self.state(((c-self.context_mean)/self.context_std).clamp(-8,8))[:,None,:]
        a=self.command(((x-self.local_mean)/self.local_std).clamp(-8,8));h=h.expand_as(a)
        return self.joint(torch.cat((a,h,a*h),-1)).reshape(*x.shape[:2],2,len(self.atoms))

    def expectation(self,c,x):
        return (self(c,x).softmax(-1)*self.atoms).sum(-1)


def projection_ce(logits,y,atoms):
    right=torch.bucketize(y.contiguous(),atoms).clamp(1,len(atoms)-1);left=right-1
    frac=((y-atoms[left])/(atoms[right]-atoms[left])).clamp(0,1)
    logs=logits.log_softmax(-1)
    a=logs.gather(-1,left.unsqueeze(-1)).squeeze(-1);b=logs.gather(-1,right.unsqueeze(-1)).squeeze(-1)
    return -((1-frac)*a+frac*b)


def folder(small):
    return ROOT/("advantage-smoke" if small else "advantage")


def fit(kind,seed,small):
    t,p,c,y=load_menu("fit",True,small);grp=recordings(t)
    torch.manual_seed(seed);torch.set_num_threads(1)
    device="cpu" if small else "cuda"
    if not small and torch.cuda.device_count()!=1:raise ValueError("One PPU for each independent fitted model")
    x=geometric_features(p).to(device);c=c.to(device);y=y.to(device);p=None
    model=Value(c.shape[-1],x.shape[-1],kind).to(device);model.prepare(c,x)
    uniq,group=np.unique(grp,return_inverse=True)
    if not small and (len(t),len(uniq))!=(12288,85):raise ValueError("Expected the registered source groups")
    weights=np.random.default_rng(seed).exponential(1,len(uniq)).clip(.15,3.)
    w=torch.from_numpy(np.asarray(weights[group]/weights[group].mean(),np.float32)).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.012)
    epochs=2 if small else 32;bs=4 if small else 192
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*((len(c)+bs-1)//bs),eta_min=.00006)
    target=y-y[:,ANCHOR:ANCHOR+1] if kind=="paired" else y
    stored=[];losses=[]
    for ep in range(epochs):
        order=np.random.default_rng(np.random.SeedSequence([seed,ep])).permutation(len(c))
        model.train()
        for i in range(0,len(order),bs):
            ix=torch.as_tensor(order[i:i+bs],device=device);res=model(c[ix],x[ix]);truth=target[ix]
            ce=projection_ce(res,truth,model.atoms).mean((1,2))
            est=(res.softmax(-1)*model.atoms).sum(-1)
            err=F.smooth_l1_loss(est,truth,reduction="none",beta=.05).mean((1,2))
            loss=((ce+2*err)*w[ix]).mean()
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2,error_if_nonfinite=True);opt.step();schedule.step()
        losses.append(float(loss.detach().cpu()))
        if ep>=epochs-min(4,epochs):stored.append({k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
    merged={k:torch.stack([s[k] for s in stored]).mean(0) for k in stored[0]}
    path=folder(small)/f"{kind}-{seed}.pt";path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(".tmp");torch.save(merged,tmp);tmp.replace(path)
    store(path.with_suffix(".json"),dict(kind=kind,seed=seed,rows=len(t),sessions=len(uniq),epochs=epochs,sha256=sha(path),losses=losses))


def train_all():
    from socket import gethostname
    devices=os.environ.get("CUDA_VISIBLE_DEVICES","").split(",")
    if len(set(devices))!=16 or not os.environ.get("COMPUTE_POOL_TASK") or gethostname() not in ("dlch36bkb1sl1c3u-master-0","dlc1y655hnd6ohva-master-0"):
        raise ValueError("Formal 16-card fit requires an assigned real DLC")
    work=[(k,s) for k in KINDS for s in SEEDS]
    def train_one(item):
        i,(k,s)=item
        subprocess.run([sys.executable,"-Bu",__file__,"fit","--kind",k,"--seed",str(s)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[i],OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1"),check=True)
    with ThreadPoolExecutor(len(work)) as pool:list(pool.map(train_one,enumerate(work)))
    hashes={f"{k}-{s}":sha(folder(False)/f"{k}-{s}.pt") for k,s in work}
    store(folder(False)/"complete.json",dict(arms=hashes,seeds=SEEDS,source=sha(ROOT/"menu/fit/complete.json"),registered=sha(TASK/"research/edge-current-advantage.md")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=["smoke","fit","grid"]);p.add_argument("--kind",choices=KINDS);p.add_argument("--seed",type=int,default=SEEDS[0]);a=p.parse_args()
    if a.action=="grid":train_all()
    elif a.action=="smoke":
        for k in KINDS:fit(k,a.seed,True)
        store(folder(True)/"complete.json",dict(arms=KINDS,source=sha(ROOT/"smoke-menu/fit/complete.json")))
    else:fit(a.kind,a.seed,False)
