"""Check the common frozen camera policy under the three unmodified native protocols."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np

from advantage import ROOT,TASK,read,sha,store
sys.path.insert(0,str(TASK/"src/edge_proposals"))
from point_external_pairs import BINDING,HARD_MAPPING,METRICS,load_cohort,load_mapping,official_rows,scene_scores

def score(split,proto):
    home=ROOT/"official"/split;ex=read(home/"exports.json");frozen=ROOT/"frozen-policy.json"
    if ex["bound"]!=sha(frozen) or any(sha(home/(k+".json"))!=v for k,v in ex["files"].items()):raise ValueError("Changed frozen external trajectories")
    native=home/("native-"+proto)
    if not (native/"complete.json").exists():
        attempts=(20,12,6) if proto=="navhard" else (32,20,12)
        for workers in attempts:
            with TemporaryDirectory(dir=home) as tmp:
                stage=Path(tmp)/"native";args=[sys.executable,"-Bu",str(TASK/"src/score_policies.py"),"--split",split,"--protocol",proto,
                                                "--workers",str(workers),"--output",str(stage)]
                for arm in ex["files"]:args+=["--predictions",arm+"="+str(home/(arm+".json"))]
                log=home/f"{proto}-workers-{workers}.log"
                with log.open("a") as stream:
                    status=subprocess.run(args,cwd=TASK,env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1"),
                                          stderr=subprocess.STDOUT,stdout=stream).returncode
                if status==0:
                    stage.rename(native);break
                if "BrokenProcessPool" not in log.read_text(errors="replace"):
                    raise RuntimeError(f"External evaluator failed, inspect {log}")
        else:raise RuntimeError("Repeated worker-pool losses")
    r=read(native/"complete.json")
    if (not r["full_split_covered"] or r["scenes"]!=ex["rows"] or {k:v["sha256"] for k,v in r["predictions"].items()}!=ex["files"]
        or (proto=="navhard" and r["groups"]!=225)):raise ValueError("Native evaluator receipt does not bind the complete external predictions")
    store(home/(proto+"-verified.json"),dict(native_sha256=sha(native/"complete.json"),export_sha256=sha(home/"exports.json"),
          scores={k:r["models"][k]["value"] for k in r["models"]},aliases=ex["aliases"],rows=r["scenes"],groups=r["groups"]))


def summarize(split):
    import pandas as pd
    home=ROOT/"official"/split;ex=read(home/"exports.json");lock=read(ROOT/"frozen-policy.json");out={}
    for proto in (("v2","v1") if split=="TEST" else ("navhard",)):
        path=home/("native-"+proto);r=read(path/"complete.json");v=read(home/(proto+"-verified.json"))
        if v["native_sha256"]!=sha(path/"complete.json") or v["export_sha256"]!=sha(home/"exports.json"):raise ValueError("Invalid native submission")
        raw={};f=next(iter(r["models"]))
        if proto=="navhard":
            c=load_cohort(BINDING.read_bytes(),split);g=load_mapping(HARD_MAPPING.read_bytes(),c,c)
            logs=pd.read_csv(path/f/"per-scene.csv.gz",usecols=["token","log_name"],dtype={"token":str}).set_index("token").log_name.str.rsplit("_",n=2).str[0]
            groups=np.asarray([logs[a] for a,b in g]);metric=METRICS
            for k in r["models"]:raw[k]=official_rows(path,r,k,set(c),g)
        else:
            reference=scene_scores(home/"native-v2",read(home/"native-v2/complete.json"),f).sort_index()
            groups=reference.log_name.str.rsplit("_",n=2).str[0].to_numpy();metric=("score",)
            for k in r["models"]:
                df=scene_scores(path,r,k).sort_index()
                if not df.index.equals(reference.index):raise ValueError("Changed scene roster")
                raw[k]=df[["score"]].to_numpy()
        values={k:raw[v] for k,v in ex["aliases"].items()}
        unique,ix,cnt=np.unique(groups,return_inverse=True,return_counts=True)
        d=np.random.default_rng(271106).multinomial(len(unique),np.full(len(unique),1/len(unique)),size=10000);pairs={}
        for a in dict.fromkeys([lock["single_nomination"],lock["transfer_nomination"],*lock["nominees"].values()]):
            comparators=[lock["nominees"]["fixed"],lock["nominees"]["absolute"],"drivor-mean","winner","main","six-components"]
            if a.startswith("paired-"):comparators.append(a.replace("paired-","absolute-"))
            for b in dict.fromkeys(comparators):
                if a==b or b not in values:continue
                delta=100*(values[a]-values[b]);sums=np.stack([np.bincount(ix,weights=f) for f in delta.T],axis=1)
                ci=np.quantile((d@sums)/(d@cnt)[:,None],[.025,.975],axis=0).T
                pairs[a+" minus "+b]={m:dict(diff=float(x),ci95=yr.tolist()) for m,x,yr in zip(metric,delta.mean(0),ci,strict=True)}
        out[proto]=dict(means={k:dict(zip(metric,(100*x.mean(0)).tolist(),strict=True)) for k,x in values.items()},comparisons=pairs,
             recordings=len(unique),rows=ex["rows"],extended_comfort_valid=(int(pd.read_csv(path/f/"per-scene.csv.gz",usecols=["two_frame_extended_comfort"]).notna().sum().iloc[0]) if proto=="v2" else None))
    store(home/"complete.json",dict(split=split,lock_sha256=sha(ROOT/"frozen-policy.json"),forecasts=ex["files"],aliases=ex["aliases"],protocols=out))
    print(split,{k:v['means'][lock['single_nomination']] for k,v in out.items()})

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=["score","stats"]);p.add_argument("split",choices=["TEST","NAVHARD"]);p.add_argument("--protocol",choices=["v1","v2","navhard"]);a=p.parse_args()
    if a.action=="score":score(a.split,a.protocol)
    else:summarize(a.split)
