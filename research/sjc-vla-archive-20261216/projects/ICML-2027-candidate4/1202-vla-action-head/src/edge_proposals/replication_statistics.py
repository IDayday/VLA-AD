"""Reconstruct official dense-calibration score differences across paired optimization seeds."""
import argparse
import numpy as np
import pandas as pd
from point_external_pairs import BINDING,HARD_MAPPING,METRICS,load_cohort,load_mapping,official_rows,scene_scores
from source import TASK,read,sha
from train import json_file

ROOT=TASK/"runtime/edge-scale-replication"
METHODS=("soft-T","soft-S","nativeS-softT","nativeS-softS")
SEEDS=(271011,271013,271014)


def summarize(values,labels,cols):
    means={m:np.stack([values[f"{m}-{s}"] for s in SEEDS]).mean(0) for m in METHODS}
    def points(x):return dict(zip(cols,(100*x.mean(0)).tolist(),strict=True))
    outcome={"seeds":{k:points(v) for k,v in values.items()},"means":{m:points(v) for m,v in means.items()},"contrasts":{}}
    for m,r in (("nativeS-softS","soft-S"),("nativeS-softT","soft-T"),("soft-S","soft-T")):
        delta=means[m]-means[r];ci={}
        for name,group in labels.items():
            uniq,ix,cnt=np.unique(group,return_inverse=True,return_counts=True)
            weights=np.random.default_rng(271060).multinomial(len(uniq),np.full(len(uniq),1/len(uniq)),size=10000)
            total=np.stack([np.bincount(ix,weights=v) for v in delta.T],axis=1)
            quantiles=np.quantile(100*(weights@total)/(weights@cnt)[:,None],[.025,.975],axis=0).T
            ci[name]={"n":len(uniq),"ci95":dict(zip(cols,quantiles.tolist(),strict=True))}
        outcome["contrasts"][m+" minus "+r]={"delta_pp":points(delta),"cluster_intervals":ci}
    return outcome


def run(split):
    top=ROOT/split;ex=read(top/"exports.json");out={};canonical=None
    for v in (("v2","v1") if split=="TEST" else ("navhard",)):
        d=top/("native-"+v);rec=read(d/"complete.json");check=read(top/(v+"-verified.json"))
        if (check["receipt"]!=sha(d/"complete.json") or not rec["full_split_covered"] or set(rec["models"])!=set(ex["predictions"])
                or any(rec["predictions"][k]["sha256"]!=h for k,h in ex["predictions"].items())):raise ValueError("Changed native repetition results")
        if split=="TEST":
            frames={k:scene_scores(d,rec,k) for k in rec["models"]}
            if canonical is None:canonical=next(iter(frames.values()))["log_name"]
            if any(not frame.index.equals(canonical.index) for frame in frames.values()):raise ValueError("Different official scene identities")
            names=canonical.str.rsplit("_",n=2).str[0]
            if names.nunique()!=44:raise ValueError("Wrong NAVTEST recording count")
            out[v]=summarize({k:f[["score"]].to_numpy() for k,f in frames.items()},{"source_recordings":names},("score",))
        else:
            cohort=load_cohort(BINDING.read_bytes(),split);mapping=load_mapping(HARD_MAPPING.read_bytes(),cohort,cohort)
            if rec["groups"]!=225 or rec["hard_mapping_sha256"]!=sha(HARD_MAPPING):raise ValueError("Incorrect reactive group mapping")
            f=d/next(iter(rec["models"]))/"per-scene.csv.gz"
            df=pd.read_csv(f,usecols=["token","log_name"],dtype={"token":str}).set_index("token")
            names=df["log_name"].str.rsplit("_",n=2).str[0];groups=np.array([[names[a],names[b]]for a,b in mapping])
            if not np.array_equal(groups[:,0],groups[:,1]) or len(set(groups[:,0]))!=34:raise ValueError("Incorrect source-recording units")
            out[v]=summarize({k:official_rows(d,rec,k,set(cohort),mapping)for k in rec["models"]},{"source_recordings":groups[:,0],"native_groups":np.arange(225)},METRICS)
    json_file(top/"paired-replication.json",{"same_generator":True,"complete_optimization_seeds":SEEDS,"readout_binding":ex["choices"],
              "weight_binding":ex["params"],"split":split,"protocols":out})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("split",choices=("TEST","NAVHARD"));run(p.parse_args().split)
