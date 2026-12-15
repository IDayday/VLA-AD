"""Evaluate the effect of changing only the geometry of the deployed proposal."""
import argparse
from pathlib import Path
import json
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
import torch

from physical import ROOT,REG,ARMS,SEEDS,Physical,inverse_controls,integrate,read,sha,store,TASK,decode
from dense import ROOT as DENSE
from credible_ties import ROOT as CREDIBLE, get_observation_for_tie
from capture import arrays
from train import atomic_file

FIXED=("six-components","drivor-mean","analytic-signed","analytic-forward")
PER=tuple(f"{a}-{s}" for a in ARMS for s in SEEDS)
MEANS=tuple(a+"-mean" for a in ARMS)
ALL=(*FIXED,*PER,*MEANS)

def states():
    w=read(ROOT/"trained/complete.json")["weights"];nets={}
    for name in PER:
        p=ROOT/"trained"/(name+".pt")
        if sha(p)!=w[name]:raise ValueError("Changed physical residual")
        m=Physical(name.startswith("forward"));m.load_state_dict(torch.load(p,weights_only=True,map_location="cpu"));nets[name]=m.eval()
    return nets

def trajectories(x,aux,original,anchor,nets,names):
    result={"six-components":original,"drivor-mean":anchor};raw=original[:,None]
    nominal={k:inverse_controls(raw,aux,k=="forward") for k in ("signed","forward")}
    for mode,nom in nominal.items():result["analytic-"+mode]=integrate(nom,aux,mode=="forward")[:,0]
    for arm in ARMS:
        flag=arm.startswith("forward");u0=nominal["forward" if flag else "signed"];parts=[]
        for s in SEEDS:
            key=f"{arm}-{s}"
            if key not in names and arm+"-mean" not in names:continue
            u=u0+1.5*nets[key].motion(x).reshape(len(x),1,8,2).tanh();parts.append(u)
            if key in names:result[key]=integrate(u,aux,flag)[:,0]
        if arm+"-mean" in names:result[arm+"-mean"]=integrate(torch.stack(parts).mean(0),aux,flag)[:,0]
    return {k:result[k] for k in names}

def assets(split):
    src=(DENSE if split=="design" else CREDIBLE)/"cohorts"/split
    sig=read(src/"complete.json");m,aux,bind,i=get_observation_for_tie(split)
    if bind!=sig["feature_binding"] or sha(src/"commands.npz")!=sig["commands"]:raise ValueError("Changed causal physical inputs")
    with np.load(src/"commands.npz") as z:t=z["tokens"].astype(str);p=z["poses"]
    if not np.array_equal(t,m.tokens[i]):raise ValueError("Different source row ordering")
    x=np.load(src/"latent.npy",mmap_mode="r");q=np.load(src/"prior.npy",mmap_mode="r")
    if sha(src/"latent.npy")!=sig["files"]["latent"] or sha(src/"prior.npy")!=sig["files"]["prior"]:raise ValueError("Changed fixed scorer input")
    return t,p,x,q,aux[i]

@torch.inference_mode()
def predict(split):
    if split!="design" and not (ROOT/"frozen-policy.json").is_file():raise ValueError("Select physical model on B first")
    names=ALL if split=="design" else read(ROOT/"frozen-policy.json")["formal_arms"]
    t,p,x,q,aux=assets(split);nets=states();torch.set_num_threads(4)
    outputs={n:[] for n in names}
    for st in range(0,len(t),96):
        a=np.arange(st,min(st+96,len(t)));slots=q[a].mean(-1).argmax(1)
        val=trajectories(torch.from_numpy(np.array(x[a,slots]))[:,None],torch.from_numpy(aux[a]),torch.from_numpy(p[a,slots]),torch.from_numpy(p[a,64]),nets,names)
        for k,v in val.items():outputs[k].append(v.numpy())
    outputs={k:np.concatenate(x) for k,x in outputs.items()}
    if any(v.shape!=(len(t),8,3) or not np.isfinite(v).all() for v in outputs.values()):raise ValueError("Invalid physical decoding")
    root=ROOT/("evaluations" if split in ("design","confirm") else "official")/split;root.mkdir(parents=True,exist_ok=True)
    if split in ("design","confirm"):
        cmd=root/"commands.npz";arrays(cmd,tokens=t,poses=np.stack([outputs[k] for k in names],1),candidate_ids=np.broadcast_to(np.arange(len(names)),(len(t),len(names))))
        store(root/"exports.json",dict(names=names,commands=sha(cmd),rows=len(t),trained=sha(ROOT/"trained/complete.json")))
    else:
        files={}
        for k,v in outputs.items():
            path=root/(k+".json");buf=json.dumps(dict(zip(t.tolist(),v.tolist(),strict=True)),separators=(",",":"),allow_nan=False).encode()
            atomic_file(path,lambda f:f.write(buf));files[k]=sha(path)
        store(root/"exports.json",dict(files=files,rows=len(t),aliases={k:k for k in files},bound=sha(ROOT/"frozen-policy.json")))

def choose():
    home=ROOT/"evaluations/design";m={v:read(home/(v+"-verified.json"))["means"] for v in ("v1","v2")}
    obj=lambda k:min(m["v1"][k]-94,m["v2"][k]-92)
    overall=max(("six-components","drivor-mean",*MEANS),key=obj)
    forward=max(("forward-original-mean","forward-teacher-mean"),key=obj)
    n=[overall,forward,forward.replace("forward-","signed-"),"six-components","drivor-mean","analytic-signed","analytic-forward",*MEANS]
    best=forward.removesuffix("-mean");n.extend(f"{best}-{s}" for s in SEEDS)
    names=list(dict.fromkeys(n));f=ROOT/"frozen-policy.json"
    meta=dict(status="FULL_DESIGN_FROZEN_FOR_CONFIRMATION",rows=3072,source=sha(ROOT/"trained/complete.json"),registered=sha(REG),design=m,
              single_nomination=overall,transfer_nomination="forward-teacher-mean",geometry_for_rescoring=best,formal_arms=names,
              nominees={"fixed":"six-components","absolute":forward.replace("forward-","signed-"),"nonnegative":forward,"mechanism":"forward-teacher-mean"})
    if f.exists() and read(f)!=meta:raise ValueError("Frozen geometry nomination changed")
    store(f,meta)
    for arm in names:
        folder=ROOT/"policies"/arm;man=folder/"policy.json";store(man,dict(name=arm,frozen=sha(f)))
        pp=Path(__file__).with_name("physical_deploy.py")
        store(folder/"hug-entry.json",dict(kind="custom",method=arm,weights=str(man),weights_sha256=sha(man),plugin=str(pp),plugin_sha256=sha(pp)))
    print(overall,forward,[(a,m['v1'][a],m['v2'][a]) for a in FIXED+MEANS],flush=True)

def panel_or_official(action,split,v):
    if action=="panel":
        import compact_eval as runner
        runner.ROOT=ROOT;runner.panel(split,v,30)
    else:
        import official as runner
        runner.ROOT=ROOT
        if action=="score":runner.score(split,v)
        else:runner.summarize(split)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=["predict","panel","choose","score","stats"]);p.add_argument("split",choices=["design","confirm","TEST","NAVHARD"]);p.add_argument("--protocol",choices=["v1","v2","navhard"]);a=p.parse_args()
    if a.action=="predict":predict(a.split)
    elif a.action=="choose":choose()
    else:panel_or_official(a.action,a.split,a.protocol)
