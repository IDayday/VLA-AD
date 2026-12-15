"""Freeze comparable conditional predictors and evaluate predeclared decisions on held-out data."""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from advantage import ANCHOR, KINDS, NAMES, ROOT, SEEDS, TASK, THRESHOLDS, Menu, Value, folder, geometric_features, load_menu, read, recordings, sha, store

SUPPORT=ROOT/"source-support.pt"
ALPHA=1.


def support_features(ctx):
    # Project the frozen scene query and causal vehicle state. The final 192 channels describe a chosen proposal.
    return ctx[:,:216]


def nearest(q,bank,held=None):
    dist=(q.square().sum(1,keepdim=True)+bank.square().sum(1)[None]-2*q@bank.T).clamp_min(0)
    if held is not None:dist=dist.masked_fill(held,torch.inf)
    return dist.topk(5,dim=1,largest=False).values.sqrt().mean(1)


def fit_support():
    tokens,_,c,_=load_menu("fit");x=support_features(c).double()
    mean=x.mean(0);sd=x.std(0).clamp_min(.03);x=((x-mean)/sd).clamp(-8,8)
    vals,vec=torch.linalg.eigh(x.T@x/(len(x)-1))
    proj=vec[:,-32:]/vals[-32:].clamp_min(.05).sqrt()
    emb=(x@proj).float();grp=recordings(tokens);_,ix=np.unique(grp,return_inverse=True)
    inds=np.random.default_rng(271104).permutation(len(x))[:4096]
    ref=emb[inds];rg=torch.from_numpy(ix[inds]);whole=torch.from_numpy(ix)
    ds=[]
    for low in range(0,len(x),256):
        ds.append(nearest(emb[low:low+256],ref,whole[low:low+256,None]==rg[None]))
    dist=torch.cat(ds);threshold=torch.quantile(dist,.95)
    tmp=SUPPORT.with_suffix(".tmp");torch.save(dict(mean=mean.float(),sd=sd.float(),proj=proj.float(),bank=ref,threshold=threshold),tmp);tmp.replace(SUPPORT)
    store(ROOT/"support.json",dict(sha256=sha(SUPPORT),source=sha(ROOT/"menu/fit/complete.json"),groups=int(len(np.unique(ix))),rows=len(x),
          calibration="leave-recording-out five-nearest distance, 95th percentile",value=float(threshold)))


def ood(ctx,s):
    x=((support_features(ctx)-s["mean"])/s["sd"]).clamp(-8,8)@s["proj"]
    return nearest(x,s["bank"])>s["threshold"]


class Decisions(nn.Module):
    def __init__(self,device):
        super().__init__();self.value_models=nn.ModuleDict()
        record=read(folder(False)/"complete.json")
        self.science=record["arms"]
        for k in KINDS:
            ensemble=nn.ModuleList()
            for seed in SEEDS:
                name=f"{k}-{seed}";path=folder(False)/(name+".pt")
                if sha(path)!=self.science[name]:raise ValueError("Changed fitted score head")
                state=torch.load(path,weights_only=True,map_location="cpu")
                m=Value(len(state["context_mean"]),len(state["local_mean"]),k);m.load_state_dict(state);ensemble.append(m)
            self.value_models[k]=ensemble
        if sha(SUPPORT)!=read(ROOT/"support.json")["sha256"]:raise ValueError("Changed source-only support bound")
        self.support={k:v.to(device) for k,v in torch.load(SUPPORT,weights_only=True,map_location="cpu").items()}
        self.to(device).eval().requires_grad_(False)

    @torch.inference_mode()
    def indices(self,p,c,wanted=None):
        n=len(p);result={};device=c.device;low=ood(c,self.support)
        names=list(NAMES)
        for j,name in enumerate(NAMES):
            if wanted is None or name in wanted or name+"-guard" in wanted:
                ix=torch.full((n,),j,device=device,dtype=torch.long)
                result[name]=ix;result[name+"-guard"]=torch.where(low,ANCHOR,ix)
        x=geometric_features(p)
        for k,group in self.value_models.items():
            if wanted is not None and not any(name.startswith(k+"-m") for name in wanted):continue
            predictions=torch.stack([model.expectation(c,x).mean(-1) for model in group])
            relative=predictions-predictions[:,:,ANCHOR:ANCHOR+1]
            gain=relative.mean(0)-ALPHA*relative.std(0,unbiased=False)
            best,arg=gain.max(1)
            for margin in THRESHOLDS:
                name=f"{k}-m{round(1000*margin):02}"
                choice=torch.where(best>margin,arg,ANCHOR)
                result[name]=choice;result[name+"-guard"]=torch.where(low,ANCHOR,choice)
        return ({k:v for k,v in result.items() if wanted is None or k in wanted},low)


def calculate(split,labels):
    tokens,p,c,y=load_menu(split,labels);model=Decisions("cpu")
    out={};low=[]
    with torch.inference_mode():
        for a in range(0,len(p),96):
            d,l=model.indices(p[a:a+96],c[a:a+96]);low.append(l.numpy())
            for k,v in d.items():out.setdefault(k,[]).append(v.numpy())
    return tokens,p,y,{k:np.concatenate(v) for k,v in out.items()},np.concatenate(low)


def stats(y,indices):
    values=y.numpy();r=np.arange(len(values));out={}
    for name,ix in indices.items():
        v=100*values[r,ix].mean(0,dtype=np.float64)
        out[name]=dict(v1=float(v[0]),v2=float(v[1]),objective=float(min(v[0]-94,v[1]-92)),switch_fraction=float((ix!=ANCHOR).mean()))
    return out


def choose():
    if not SUPPORT.is_file():fit_support()
    tok,p,y,index,low=calculate("design",True);m=stats(y,index)
    def best(names):return max(names,key=lambda k:m[k]["objective"])
    candidates={k:[f"{k}-m{round(1000*v):02}" for v in THRESHOLDS] for k in KINDS}
    nominees={"fixed":best(NAMES),**{k:best(v) for k,v in candidates.items()}}
    finalists=list(nominees.values())+[v+"-guard" for v in nominees.values()]
    nominal=best(finalists)
    selected=list(dict.fromkeys([nominal,nominal.removesuffix("-guard")+"-guard",*finalists,
            "drivor","drivor-mean","winner","main","six-components","slot-calibrated","bc-mean"]))
    # Match the abstention threshold in a direct comparison regardless of which threshold ordinary regression won.
    for kind,other in (("paired","absolute"),("absolute","paired")):
        same=nominees[kind].replace(kind+"-",other+"-");selected.extend((same,same+"-guard"))
    selected=list(dict.fromkeys(selected));target=ROOT/"frozen-policy.json"
    lock=dict(status="FULL_DESIGN_FROZEN_FOR_CONFIRMATION",declared=sha(TASK/"research/edge-current-advantage.md"),design_rows=len(tok),
              source=sha(ROOT/"menu/fit/complete.json"),design=sha(ROOT/"menu/design/complete.json"),support=sha(SUPPORT),
              fit_heads=sha(folder(False)/"complete.json"),source_outside_fraction=float(low.mean()),design_scores=m,nominees=nominees,
              single_nomination=nominal,transfer_nomination=nominal.removesuffix("-guard")+"-guard",formal_arms=selected)
    if target.is_file() and read(target)!=lock:raise ValueError("Cannot replace an existing DESIGN nomination")
    store(target,lock)
    for n in selected:
        q=ROOT/"policies"/n
        man=q/"policy.json";store(man,dict(method=n,lock_sha256=sha(target),calibrators=sha(folder(False)/"complete.json"),source_support=sha(SUPPORT)))
        plugin=Path(__file__).with_name("deploy.py")
        if plugin.is_file():
            store(q/"hug-entry.json",dict(kind="custom",method=n,weights=str(man),weights_sha256=sha(man),plugin=str(plugin),plugin_sha256=sha(plugin)))
    print("Registered fixed, ordinary, paired, deployed",nominees,nominal,{k:m[k] for k in finalists},flush=True)


def panel():
    frozen=read(ROOT/"frozen-policy.json")
    t,p,y,idx,low=calculate("confirm",True);s=stats(y,idx);grp,ix,num=np.unique(recordings(t),return_inverse=True,return_counts=True)
    ds=np.random.default_rng(271105).multinomial(len(grp),np.full(len(grp),1/len(grp)),size=10000);r=np.arange(len(t))
    pairs={}
    for a in frozen["formal_arms"]:
        for b in dict.fromkeys([frozen["nominees"]["fixed"],frozen["nominees"]["absolute"],"winner","main","drivor-mean"]):
            if a==b:continue
            diff=100*(y.numpy()[r,idx[a]]-y.numpy()[r,idx[b]])
            tot=np.stack([np.bincount(ix,weights=d) for d in diff.T],axis=1)
            ci=np.quantile((ds@tot)/(ds@num)[:,None],[.025,.975],axis=0)
            pairs[a+" minus "+b]=dict(mean=diff.mean(0,dtype=np.float64).tolist(),ci95=ci.T.tolist())
    store(ROOT/"confirmation.json",dict(rows=len(t),recordings=len(grp),frozen_sha256=sha(ROOT/"frozen-policy.json"),outside_source_fraction=float(low.mean()),scores={a:s[a] for a in frozen["formal_arms"]},comparisons=pairs))
    print("C",frozen["single_nomination"],s[frozen["single_nomination"]],flush=True)


def export(split):
    frozen=read(ROOT/"frozen-policy.json");t,p,_,idx,low=calculate(split,False)
    root=ROOT/"official"/split;root.mkdir(exist_ok=True,parents=True)
    m={};ident={};aliases={}
    for name in frozen["formal_arms"]:
        ids=idx[name];key=hashlib.sha256(ids.tobytes()).hexdigest()
        if key in ident:aliases[name]=ident[key];continue
        file=root/(name+".json");poses=p[torch.arange(len(t)),torch.from_numpy(ids)]
        data=json.dumps(dict(zip(t.tolist(),poses.tolist(),strict=True)),separators=(",",":"),allow_nan=False).encode()
        tmp=file.with_suffix(".partial");tmp.write_bytes(data);tmp.replace(file);m[name]=sha(file);ident[key]=name;aliases[name]=name
    store(root/"exports.json",dict(rows=len(t),source_support_outliers=int(low.sum()),bound=sha(ROOT/"frozen-policy.json"),files=m,aliases=aliases,
          switches={k:int((idx[k]!=ANCHOR).sum()) for k in frozen["formal_arms"]}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=["support","choose","confirm","export"]);p.add_argument("--split",choices=["TEST","NAVHARD"]);a=p.parse_args();torch.set_num_threads(3)
    if a.action=="support":fit_support()
    elif a.action=="choose":choose()
    elif a.action=="confirm":panel()
    else:export(a.split)
