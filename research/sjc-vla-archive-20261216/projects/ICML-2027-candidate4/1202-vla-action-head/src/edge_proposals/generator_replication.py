"""Replicate full proposal and direct generators under shared exposure seeds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
import torch
from full_eval import commands,external_observation,load_head
from full_fit import BONES,POINTS,TARGETS,TASK,trained
from source import read,sha
from train import json_file,exposure

ROOT=TASK/"runtime/edge-generator-seed-replication"
CONTRACT=TASK/"research/edge-generator-seed-replication.md"
METHODS=("winner","set-teacher","point-v2","point-v1-demo")
EXTERNAL=("winner","point-v2")
SEEDS=(271071,271072,271073,271074)


def smoke():
    from full_fit import deployed
    modelroot=TASK/"runtime/edge-proposal-transfer/full"
    small=TASK/"runtime/edge_student/priority-pack-v1/release/fit"
    rows=np.array([0,3,7])
    z=torch.from_numpy(np.load(small/"z.npy",mmap_mode="r")[rows].copy()).view(torch.bfloat16)
    q=torch.from_numpy(np.load(small/"query.npy",mmap_mode="r")[rows].copy()).view(torch.bfloat16)
    aux=torch.from_numpy(np.load(small/"aux.npy",mmap_mode="r")[rows].copy())
    steps={}
    for m in METHODS:
        s=270991 if m in POINTS else 271011
        w=trained("release",m,s)/"weights.pt";receipt=read(w.with_name("complete.json"))
        model=load_head(m,w,receipt["weights_sha256"]);model.train()
        out=deployed(model,m,z,q,aux)
        if out.shape!=(3,8,3) or not torch.isfinite(out).all():raise ValueError("Wrong policy family output")
        steps[m]=receipt["weights_sha256"]
    enc={}
    for s in SEEDS:
        order=np.asarray(exposure(72075,s,0))
        if len(np.unique(order))!=72075 or order.min()!=0 or order.max()!=72074:raise ValueError("Wrong seed exposure")
        enc[str(s)]=order[:8].tolist()
    if len({tuple(x) for x in enc.values()})!=4:raise ValueError("New exposure seeds were reused")
    out=ROOT/"engineering/complete.json";out.parent.mkdir(parents=True,exist_ok=True)
    json_file(out,{"arms":steps,"new_seeds":SEEDS,"first_eight_rows":enc,"contract":sha(CONTRACT),"reference_gate":sha(modelroot/"dsw-smoke.json")})


def grid(bone):
    dev=os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if socket.gethostname()!=TARGETS[bone] or torch.cuda.device_count()!=16 or len(set(dev))!=16:raise ValueError("Wrong 16-PPU replication allocation")
    gate=read(ROOT/"engineering/complete.json")
    if gate["contract"]!=sha(CONTRACT):raise ValueError("Changed new-generator preregistration")
    works=[(m,s)for m in METHODS for s in SEEDS]
    logs=ROOT/bone/"training";logs.mkdir(parents=True,exist_ok=True)
    def train(lane):
        i,(m,s)=lane;env=dict(os.environ,CUDA_VISIBLE_DEVICES=dev[i],OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
        with (logs/f"{m}-{s}.log").open("a") as log:
            subprocess.run([sys.executable,"-B",str(Path(__file__).with_name("full_fit.py")),"fit",bone,"--method",m,"--seed",str(s)],
                           env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        f=trained(bone,m,s)/"weights.pt";d=read(f.with_name("complete.json"))
        if d["weights_sha256"]!=sha(f) or d["identity"]["rows"]!=72075 or d["identity"]["seed"]!=s or d["identity"]["method"]!=m:
            raise ValueError("Incomplete matched-generator training")
        return f"{m}-{s}",d["weights_sha256"]
    with ThreadPoolExecutor(16) as pool:models=dict(pool.map(train,enumerate(works)))
    json_file(ROOT/bone/"trained.json",{"bone":bone,"seeds":SEEDS,"weights":models,"contract":sha(CONTRACT),"cells":len(models)})


def export(bone,split):
    d=read(ROOT/bone/"trained.json");mapped,aux,binding=external_observation(bone,split)
    if d["contract"]!=sha(CONTRACT):raise ValueError("Changed generator replication data contract")
    dst=ROOT/bone/split;dst.mkdir(parents=True,exist_ok=True);paths={}
    for m in EXTERNAL:
        for s in SEEDS:
            k=f"{m}-{s}";w=trained(bone,m,s)/"weights.pt"
            model=load_head(m,w,d["weights"][k])
            with torch.inference_mode():p=commands(model,m,mapped,aux)
            f=dst/(k+".json");json_file(f,dict(zip(mapped.tokens.tolist(),p.tolist(),strict=True)));paths[k]=sha(f)
    json_file(dst/"exports.json",{"contract":sha(CONTRACT),"rows":len(aux),"cohort":split,"weights":sha(ROOT/bone/"trained.json"),"binding":binding,"files":paths})


def score(bone,split,v,workers):
    dst=ROOT/bone/split;ex=read(dst/"exports.json");final=dst/("official-"+v)
    if ex["contract"]!=sha(CONTRACT) or any(sha(dst/(k+".json"))!=h for k,h in ex["files"].items()):raise ValueError("Changed frozen predictions")
    if not (final/"complete.json").is_file():
        with TemporaryDirectory(dir=dst) as temp:
            out=Path(temp)/"native";cmd=[sys.executable,"-B",str(TASK/"src/score_policies.py"),"--protocol",v,"--split",split,"--workers",str(workers),"--output",str(out)]
            for k in ex["files"]:cmd+=["--predictions",f"{k}={dst/(k+'.json')}"]
            subprocess.run(cmd,env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1"),check=True);out.rename(final)
    d=read(final/"complete.json")
    if not d["full_split_covered"] or d["scenes"]!=ex["rows"] or set(d["models"])!=set(ex["files"]) or (v=="navhard" and d["groups"]!=225) or any(d["predictions"][k]["sha256"]!=h for k,h in ex["files"].items()):
        raise ValueError("Missing official matched-generator outcomes")
    json_file(dst/(v+"-verified.json"),{"scores":{k:x["value"] for k,x in d["models"].items()},"receipt":sha(final/"complete.json"),"contract":sha(CONTRACT)})


def summary(bone,split):
    from test_pairing import scene_scores
    from navhard_pairing import BINDING,HARD_MAPPING,load_cohort,load_mapping,official_rows
    import pandas as pd
    root=ROOT/bone/split;out={};canonical=None
    for v in (("v2","v1") if split=="TEST" else ("navhard",)):
        folder=root/("official-"+v);r=read(folder/"complete.json")
        if sha(folder/"complete.json")!=read(root/(v+"-verified.json"))["receipt"]:raise ValueError("Changed benchmark")
        if split=="TEST":
            f={k:scene_scores(folder,r,k) for k in r["models"]}
            if canonical is None:canonical=next(iter(f.values()))["log_name"]
            if any(not x.index.equals(canonical.index) for x in f.values()):raise ValueError("Different NAVTEST cohorts")
            group=canonical.str.rsplit("_",n=2).str[0];values={k:x["score"].to_numpy() for k,x in f.items()}
        else:
            cohort=load_cohort(BINDING.read_bytes(),split);mapping=load_mapping(HARD_MAPPING.read_bytes(),cohort,cohort)
            f=pd.read_csv(folder/next(iter(r["models"]))/"per-scene.csv.gz",usecols=["log_name","token"],dtype={"token":str}).set_index("token")
            log=f["log_name"].str.rsplit("_",n=2).str[0];group=np.array([log[a] for a,_ in mapping])
            values={k:official_rows(folder,r,k,set(cohort),mapping)[:,0] for k in r["models"]}
        diff=100*np.mean([values[f"winner-{s}"]-values[f"point-v2-{s}"] for s in SEEDS],axis=0)
        gr,ix,cnt=np.unique(group,return_inverse=True,return_counts=True)
        if len(gr)!=(44 if split=="TEST" else 34):raise ValueError("Incomplete source drives")
        draws=np.random.default_rng(271075).multinomial(len(gr),np.full(len(gr),1/len(gr)),size=10000)
        out[v]={"scores":{k:float(x.mean()*100) for k,x in values.items()},"winner_minus_point":float(diff.mean()),"recordings":len(gr),
                "paired_recording_ci95":np.quantile(draws@np.bincount(ix,weights=diff)/(draws@cnt),[.025,.975]).tolist()}
    json_file(root/"paired-summary.json",{"bone":bone,"split":split,"contract":sha(CONTRACT),"four_matched_seeds":SEEDS,"protocols":out})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("phase",choices=("smoke","grid","export","score","summary"))
    p.add_argument("--bone",choices=BONES);p.add_argument("--split",choices=("TEST","NAVHARD"));p.add_argument("--protocol",choices=("v1","v2","navhard"))
    p.add_argument("--workers",type=int,default=40);a=p.parse_args();torch.set_num_threads(5 if a.phase=="export" else 1)
    if a.phase=="smoke":smoke()
    elif a.phase=="grid":grid(a.bone)
    elif a.phase=="export":export(a.bone,a.split)
    elif a.phase=="score":score(a.bone,a.split,a.protocol,a.workers)
    else:summary(a.bone,a.split)
