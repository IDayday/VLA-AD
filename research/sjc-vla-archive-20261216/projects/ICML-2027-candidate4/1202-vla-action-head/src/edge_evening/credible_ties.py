"""Execute a behavior-preferred action within a bound on each predicted protocol score."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from menu import TASK,sha,NAMES
from advantage import ROOT as MENU,read,store,recordings
from dense import ROOT as DENSE
from dense_eval import get_observation,Base
from train import atomic_file

ROOT=TASK/"runtime/edge-credible-ties"
EPS=(0,.0025,.005,.01,.025,.05,.10)
REG=TASK/"research/edge-credible-ties.md"

def risk_bin(aux):
    v=aux[:,16];cmd=aux[:,12:16].argmax(1)
    return 4*((v>=2).astype(int)+(v>=6).astype(int))+cmd

def distance(a,b):
    wh=a[...,2]-b[...,2]
    return np.linalg.norm(a[...,:2]-b[...,:2],axis=-1).mean(-1)+1.5*np.abs(np.arctan2(np.sin(wh),np.cos(wh))).mean(-1)

def radii():
    from capture import inputs
    m,aux,b,ids=inputs("fit");root=MENU/"menu/fit"
    with np.load(root/"commands.npz") as z:
        if not np.array_equal(z["tokens"].astype(str),m.tokens[ids]):raise ValueError("Changed source roster")
        p=z["poses"]
    d=distance(p[:,NAMES.index("six-components")],p[:,NAMES.index("drivor-mean")]);bins=risk_bin(aux[ids])
    default=float(np.quantile(d,.90));res=[]
    for k in range(12):
        a=d[bins==k];res.append(float(np.quantile(a,.90)) if len(a)>=64 else default)
    store(ROOT/"source-radius.json",dict(radii=res,default=default,counts=np.bincount(bins,minlength=12).tolist(),rows=len(d),
          source=sha(root/"complete.json"),registered=sha(REG),distance="mean planar displacement + 1.5 mean wrapped heading error"))


def readout(p,prior,aux,rads,only=None):
    n=len(p);r=np.arange(n);rank=prior.mean(-1);inc=rank.argmax(1)
    shortfall=(prior[r,inc][:,None]-prior).max(-1)
    d=distance(p[:,:64],p[:,64:65])
    radius=np.asarray(rads)[risk_bin(aux)]
    result={"six-components":inc,"drivor-mean":np.full(n,64,int)}
    result["six-components-fallback"]=np.where(d[r,inc]>radius,64,inc)
    for eps in EPS[1:]:
        admissible=shortfall<=eps+1e-8
        slug=str(round(10000*eps))
        for method in ("behavior","central"):
            name=f"{method}-e{slug}"
            if only is not None and name not in only and name+"-fallback" not in only:continue
            if method=="behavior":cost=d
            else:
                # Loop over the small observed batch to keep the [64,64,8] matrix memory bounded.
                cost=np.empty_like(d)
                for j in range(n):
                    feasible=np.flatnonzero(admissible[j]);cost[j].fill(np.inf)
                    q=p[j,feasible]
                    cost[j,feasible]=distance(q[:,None],q[None,:]).mean(1)
            # Ties preserve the higher original score.
            choice=np.where(admissible,cost+1e-7*(1-rank),np.inf).argmin(1)
            if np.any(shortfall[r,choice]>eps+3e-7):raise ValueError("Pointwise predicted-score constraint violated")
            result[name]=choice
            result[name+"-fallback"]=np.where(d[r,choice]>radius,64,choice)
    return result if only is None else {key:result[key] for key in only}


def bundle(split):
    root=(DENSE if split=="design" else ROOT)/"cohorts"/split;rec=read(root/"complete.json");p=root/"commands.npz"
    if sha(p)!=rec["commands"] or sha(root/"prior.npy")!=rec["files"]["prior"]:raise ValueError("Changed dense real-action inputs")
    with np.load(p) as z:t=z["tokens"].astype(str);poses=z["poses"]
    m,aux,b,ids=get_observation_for_tie(split)
    if b!=rec["feature_binding"] or not np.array_equal(m.tokens[ids],t):raise ValueError("Past-state identities differ")
    return root,t,poses,np.load(root/"prior.npy"),aux[ids]


def get_observation_for_tie(split):
    if split in ("fit","design"):return get_observation(split)
    from features import bound_train,past_state
    from full_eval import external_observation
    if not (ROOT/"frozen-policy.json").exists():raise ValueError("Credible-tie readout not frozen")
    if split=="confirm":
        m,rows,_,b=bound_train("sft-g2","confirm",ROOT/"frozen-policy.json");return m,past_state(rows),b,np.arange(len(rows))
    m,aux,b=external_observation("sft-g2",split);return m,aux,b,np.arange(len(aux))


def all_indices(split):
    root,t,p,prior,aux=bundle(split);rads=read(ROOT/"source-radius.json")["radii"]
    selected=None if split=="design" else read(ROOT/"frozen-policy.json")["formal_arms"]
    out={}
    for st in range(0,len(t),48):
        d=readout(p[st:st+48],prior[st:st+48],aux[st:st+48],rads,selected)
        for k,v in d.items():out.setdefault(k,[]).append(v)
    return t,p,{k:np.concatenate(v) for k,v in out.items()}


def measure(split):
    t,p,j=all_indices(split);base=(DENSE if split=="design" else ROOT)/"cohorts"/split;n=len(t);r=np.arange(n);ys={}
    for v in ("v1","v2"):
        valid=read(base/(v+"-verified.json"));native=base/("native-"+v)
        if valid["native"]!=sha(native/"complete.json"):raise ValueError("Changed native outcomes")
        rec=read(native/"complete.json");ys[v]=np.load(native/"metrics.npy",mmap_mode="r")[:,:,rec["metric_names"].index(valid["metric"])]
    scores={k:{v:float(100*y[r,ix].mean()) for v,y in ys.items()} for k,ix in j.items()}
    if split=="design":
        def best(names):return max(names,key=lambda k:min(scores[k]["v1"]-94,scores[k]["v2"]-92))
        accepted=["six-components","six-components-fallback","drivor-mean"]
        families={}
        for w in ("behavior","central"):
            for fb in (False,True):
                key=w+("-fallback" if fb else "")
                options=[k for k in j if k.startswith(w+"-") and k.endswith("-fallback")==fb]
                families[key]=best(options);accepted.extend([families[key],families[key].replace(w+"-",("central" if w=="behavior" else "behavior")+"-")])
        champ=best(["six-components",*families.values()]);transfer=families["behavior-fallback"]
        accepted=list(dict.fromkeys([champ,transfer,*accepted]))
        info=dict(status="FULL_DESIGN_FROZEN_FOR_CONFIRMATION",rows=n,nominees={"fixed":"six-components","absolute":families["central"],**families},
                  single_nomination=champ,transfer_nomination=transfer,formal_arms=accepted,design=scores,source_radius=sha(ROOT/"source-radius.json"),
                  execution=sha(base/"complete.json"),registered=sha(REG))
        lock=ROOT/"frozen-policy.json"
        if lock.exists() and read(lock)!=info:raise ValueError("B nomination changed")
        store(lock,info)
        for k in accepted:
            dest=ROOT/"policies"/k;man=dest/"policy.json";store(man,dict(name=k,frozen=sha(lock)))
            src=Path(__file__).with_name("credible_deploy.py")
            store(dest/"hug-entry.json",dict(kind="custom",method=k,weights=str(man),weights_sha256=sha(man),plugin=str(src),plugin_sha256=sha(src)))
        print(champ,transfer,{k:scores[k] for k in ("six-components",champ,transfer)},flush=True)
    else:
        l=read(ROOT/"frozen-policy.json");g,ix,cnt=np.unique(recordings(t),return_inverse=True,return_counts=True)
        rnd=np.random.default_rng(271129).multinomial(len(g),np.full(len(g),1/len(g)),size=10000)
        pair={}
        for k in l["formal_arms"]:
            baselines=["six-components","drivor-mean"]
            if k.startswith("behavior"):baselines.append(k.replace("behavior-","central-"))
            for b in baselines:
                if b==k or b not in j:continue
                q={}
                for v,y in ys.items():
                    delta=100*(y[r,j[k]]-y[r,j[b]]);diff= np.bincount(ix,weights=delta)
                    q[v]=dict(mean=float(delta.mean()),ci95=np.quantile((rnd@diff)/(rnd@cnt),[.025,.975]).tolist())
                pair[k+" minus "+b]=q
        store(ROOT/"confirmation.json",dict(rows=n,recordings=len(g),scores=scores,changed_vs_six={k:int((j[k]!=j['six-components']).sum()) for k in j},
                     fallback_count={k:int((x==64).sum()) for k,x in j.items()},contrasts=pair,frozen=sha(ROOT/"frozen-policy.json")))


def export(split):
    import hashlib
    root=ROOT/"official"/split;root.mkdir(exist_ok=True,parents=True)
    t,p,ix=all_indices(split);frozen=read(ROOT/"frozen-policy.json");files={};aliases={};dm={};r=np.arange(len(t))
    for k in frozen["formal_arms"]:
        idx=ix[k];key=hashlib.sha256(idx.tobytes()).hexdigest()
        if key not in dm:
            dm[key]=k;path=root/(k+".json");buf=json.dumps(dict(zip(t.tolist(),p[r,idx].tolist(),strict=True)),separators=(",",":"),allow_nan=False).encode()
            atomic_file(path,lambda h:h.write(buf));files[k]=sha(path)
        aliases[k]=dm[key]
    store(root/"exports.json",dict(rows=len(t),files=files,aliases=aliases,bound=sha(ROOT/"frozen-policy.json"),
          fallback={k:int((x==64).sum()) for k,x in ix.items()}))

if __name__=="__main__":
    pr=argparse.ArgumentParser(description=__doc__);pr.add_argument("action",choices=["radii","measure","export"]);pr.add_argument("split",nargs="?",default="design",choices=["design","confirm","TEST","NAVHARD"]);a=pr.parse_args()
    if a.action=="radii":radii()
    elif a.action=="measure":measure(a.split)
    else:export(a.split)
