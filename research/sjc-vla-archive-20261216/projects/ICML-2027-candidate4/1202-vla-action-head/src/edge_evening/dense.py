"""Estimate prospective value of changing a fixed strong decision using the full native action menu."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import subprocess
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from menu import TASK,sha
from advantage import read,store,projection_ce,recordings

ROOT=TASK/"runtime/edge-dense-opportunity"
PACK=TASK/"runtime/edge-scale-support/packed"
SCALE=PACK.parent
CONTRACT=TASK/"research/edge-dense-opportunity.md"
WEIGHT=SCALE/"trained/six-components/weights.pt"
TYPES=("absolute","paired","tie","permuted")
SEEDS=(271111,271112,271113,271114)
from edge_proposals.model import ProposalHead

def original():
    if sha(WEIGHT)!=read(WEIGHT.with_name("complete.json"))["weights_sha256"]:raise ValueError("Changed reference scorer")
    state=torch.load(WEIGHT,map_location="cpu",weights_only=True)
    m=ProposalHead(state["motion_templates"]);m.load_state_dict(state)
    return m.eval().requires_grad_(False)


def prepare(small):
    dest=ROOT/("smoke-data" if small else "data");dest.mkdir(parents=True,exist_ok=True)
    data=read(PACK/"complete.json");tokens=np.load(PACK/"tokens.npy").astype(str);indices={t:i for i,t in enumerate(tokens)}
    array=np.load(PACK/"latent.npy",mmap_mode="r");soft=np.load(PACK/"soft-student.npy",mmap_mode="r");native=np.load(PACK/"native-student.npy",mmap_mode="r")
    count=8 if small else len(tokens)
    for name in ("soft-student.npy","native-student.npy","tokens.npy"):
        if sha(PACK/name)!=data["files"][name]:raise ValueError("Changed dense label tensor")
    rf=original().value;torch.set_num_threads(4)
    prior=np.empty((count,64,2),np.float32);tie=np.zeros_like(prior);perm=np.zeros_like(prior);eligible=np.zeros((count,64),bool);seen=np.zeros(count,bool)
    with torch.inference_mode():
        for st in range(0,count,96):
            x=torch.from_numpy(np.array(array[st:min(st+96,count)],copy=True))
            prior[st:st+len(x)]=rf(x).sigmoid().numpy()
    obs=read(SCALE/"actions-complete.json")
    for part,signed in obs["receipts_sha256"].items():
        folder=SCALE/part
        if sha(folder/"complete.json")!=signed:raise ValueError("Wrong action menu")
        tt=np.load(folder/"native-v1/tokens.npy").astype(str)
        if not np.array_equal(tt,np.load(folder/"native-v2/tokens.npy").astype(str)):raise ValueError("Mismatched protocol tokens")
        gid=np.fromiter((indices[t] for t in tt),dtype=np.int64)
        pos=np.flatnonzero(gid<count)
        if not len(pos):continue
        hard=[]
        for v,metric in (("v1","score"),("v2","score_no_ec")):
            home=folder/("native-"+v);d=read(home/"complete.json")
            if not small and sha(home/"metrics.npy")!=d["files_sha256"]["metrics.npy"]:raise ValueError("Original double-precision score changed")
            hard.append(np.load(home/"metrics.npy",mmap_mode="r")[pos,:,d["metric_names"].index(metric)])
        h=np.stack(hard,-1)
        if not np.array_equal(h.astype(np.float32),native[gid[pos]]):raise ValueError("CHECK actual per-candidate native values")
        for j,pi in enumerate(pos):
            row=gid[pi];seen[row]=True
            _,groups,n=np.unique(h[j],axis=0,return_inverse=True,return_counts=True)
            mask=n[groups]>1
            if not mask.any():continue
            eligible[row]=mask;ss=np.asarray(soft[row],np.float64)
            avg=np.stack([np.bincount(groups,weights=v,minlength=len(n))/n for v in ss.T],-1)
            residual=(ss-avg[groups]).astype(np.float32);tie[row]=residual
            changing=residual.copy()
            rng=np.random.default_rng(np.random.SeedSequence([271110,int(row)]))
            for k in np.flatnonzero(n>1):
                ii=np.flatnonzero(groups==k);changing[ii]=residual[rng.permutation(ii)]
            perm[row]=changing
    if not seen.all():raise ValueError("Missing raw native labels")
    inc=prior.mean(-1).argmax(1);v=native[:count];row=np.arange(count);base=v[row,inc]
    improve=(v-base[:,None,:]).min(-1).max(-1)
    stats={"rows":count,"source":sha(PACK/"complete.json"),"generator_source":sha(SCALE/"actions-complete.json"),"reference":sha(WEIGHT),
           "registered":sha(CONTRACT),"joint_tie_candidate_fraction":float(eligible.mean()),
           "source_reference_returns":base.mean(0,dtype=np.float64).tolist(),"pareto_improvable_by_three_points":float((improve>.03).mean()),
           "mean_available_paired_min_improvement":float(improve.mean()),"parts":{}}
    for name,values in (("prior",prior),("tie",tie),("permuted",perm),("mask",eligible),("incumbent",inc)):
        path=dest/(name+".npy");np.save(path,values,allow_pickle=False);stats["parts"][name]=sha(path)
    store(dest/"complete.json",stats)


class Field(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        atoms=([0,.05,.1,.2,.3,.4,.5,.6,.7,.8,.85,.9,.94,.96,.98,.99,1] if kind=="absolute" else
               [-1,-.7,-.5,-.3,-.15,-.07,-.03,-.01,0,.01,.03,.07,.15,.3,.5,.7,1])
        self.register_buffer("atoms",torch.tensor(atoms,dtype=torch.float32))
        self.command=nn.Sequential(nn.LayerNorm(224),nn.Linear(224,64),nn.GELU())
        self.context=nn.Sequential(nn.LayerNorm(224),nn.Linear(224,64),nn.GELU())
        self.read=nn.Sequential(nn.Linear(196,96),nn.LayerNorm(96),nn.GELU(),nn.Linear(96,36))

    def forward(self,x,prior,inc):
        row=torch.arange(len(x),device=x.device)
        h=self.command(x);a=self.context(x[row,inc])[:,None].expand_as(h)
        soft=prior[row,inc][:,None]
        r=self.read(torch.cat((h,a,h*a,prior,prior-soft),-1))
        return r[:,:,:34].reshape(len(x),64,2,17),r[:,:,34:]


def train(kind,seed,small):
    if torch.cuda.device_count()!=1:raise ValueError("Expected one real PPU")
    torch.manual_seed(seed);torch.set_num_threads(1);dev="cuda"
    home=ROOT/("smoke-data" if small else "data");data=read(home/"complete.json");n=data["rows"]
    def tensor(path):
        return torch.from_numpy(np.array(np.load(path,mmap_mode="r")[:n],copy=True)).to(dev)
    x=tensor(PACK/"latent.npy");native=tensor(PACK/"native-student.npy");prior=tensor(home/"prior.npy");inc=tensor(home/"incumbent.npy")
    tied=tensor(home/("permuted.npy" if kind=="permuted" else "tie.npy"));mask=tensor(home/"mask.npy")
    tk=np.load(PACK/"tokens.npy",mmap_mode="r")[:n].astype(str);g,pos=np.unique(recordings(tk),return_inverse=True)
    w=np.random.default_rng(seed).exponential(1,len(g)).clip(.20,3.)
    weight=torch.as_tensor((w[pos]/w[pos].mean()).astype(np.float32),device=dev)
    model=Field(kind).to(dev);optim=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.015)
    batch=4 if small else 128;epochs=2 if small else 8
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optim,epochs*((n+batch-1)//batch),eta_min=.00004)
    history=[]
    for ep in range(epochs):
        rng=np.random.default_rng(np.random.SeedSequence([seed,ep]))
        order=rng.permutation(n);agg=0.
        for j in range(0,n,batch):
            ix=torch.as_tensor(order[j:j+batch],device=dev);row=torch.arange(len(ix),device=dev)
            p=prior[ix];i=inc[ix];y=native[ix]
            if not small and ep%3==1:
                top=p.mean(-1).topk(4).indices;sample=torch.as_tensor(rng.integers(4,size=len(ix)),device=dev);i=top[row,sample]
            logits,t=model(x[ix],p,i);target=y if kind=="absolute" else y-y[row,i][:,None]
            scores=logits.softmax(-1);expected=(scores*model.atoms).sum(-1)
            wt=torch.ones((len(ix),64),device=dev);wt.scatter_(1,p.mean(-1).topk(8).indices,4.0);wt=wt/wt.sum(1,keepdim=True)
            ce=projection_ce(logits,target,model.atoms).mean(-1)
            err=F.smooth_l1_loss(expected,target,reduction="none",beta=.05).mean(-1)
            loss=((ce+2*err)*wt).sum(1)
            if kind in ("tie","permuted"):
                valid=mask[ix];resid=tied[ix]
                aux=F.smooth_l1_loss(t,resid*5,reduction="none",beta=.2).mean(-1)
                loss=loss+.35*(aux*valid).sum(1)/valid.sum(1).clamp_min(1)
            loss=(loss*weight[ix]).mean()
            optim.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True);optim.step();scheduler.step();agg+=float(loss.detach())*len(ix)
        history.append(agg/n)
    out=ROOT/("smoke" if small else "trained");out.mkdir(exist_ok=True,parents=True)
    p=out/(kind+"-"+str(seed)+".pt");tmp=p.with_suffix(".tmp");torch.save(model.cpu().state_dict(),tmp);tmp.replace(p)
    store(p.with_suffix(".json"),dict(kind=kind,seed=seed,rows=n,epochs=epochs,sha256=sha(p),history=history,source=sha(home/"complete.json")))


def grid():
    from socket import gethostname
    cards=os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(set(cards))!=16 or not os.environ.get("COMPUTE_POOL_TASK") or gethostname() not in ("dlc1y655hnd6ohva-master-0","dlch36bkb1sl1c3u-master-0"):raise ValueError("Wrong real research allocation")
    work=[(k,s) for k in TYPES for s in SEEDS]
    def lane(item):
        j,(k,s)=item
        subprocess.run([sys.executable,"-Bu",__file__,"fit","--kind",k,"--seed",str(s)],
                       env=dict(os.environ,CUDA_VISIBLE_DEVICES=cards[j],OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1"),check=True)
    with ThreadPoolExecutor(16) as ex:list(ex.map(lane,enumerate(work)))
    store(ROOT/"trained/complete.json",dict(weights={f"{k}-{s}":sha(ROOT/"trained"/f"{k}-{s}.pt") for k,s in work},source=sha(ROOT/"data/complete.json"),registered=sha(CONTRACT)))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=["prepare","smoke","fit","grid"]);p.add_argument("--kind",choices=TYPES,default="tie");p.add_argument("--seed",type=int,default=SEEDS[0]);a=p.parse_args()
    if a.action=="prepare":prepare(False)
    elif a.action=="smoke":
        prepare(True);train(a.kind,a.seed,True)
    elif a.action=="fit":train(a.kind,a.seed,False)
    else:grid()
