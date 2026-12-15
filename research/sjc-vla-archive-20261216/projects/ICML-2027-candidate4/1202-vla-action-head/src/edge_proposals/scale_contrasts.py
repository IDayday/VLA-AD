"""Paired external contrasts for the predeclared fully relabeled score heads."""
import argparse
import numpy as np
import pandas as pd
from point_external_pairs import METRICS,HARD_MAPPING,BINDING,load_cohort,load_mapping,official_rows,scene_scores
from source import TASK,read,sha
from train import json_file

OUT=TASK/"runtime/edge-scale-support/evaluation"
PRIMARY={"base":"nativeS-softS","aux":"true-context","teacher":"nativeT-softT"}


def run(group,split):
    base=OUT/group
    lock=base/"design/freeze.json";selected=read(lock)
    root=base/split;frozen=read(root/"exports.json")
    primary=PRIMARY[group]+"-l"+str(round(2*selected["lambda"][PRIMARY[group]]))
    names=[];res={};record=None
    # A common camera-conditioned forecast file is scored by each external single-stage protocol.
    identities={}
    for v in (("v2","v1") if split=="TEST" else ("navhard",)):
        directory=root/("native-"+v);r=read(directory/"complete.json");validation=read(root/(v+"-verified.json"))
        if (validation["native_receipt"]!=sha(directory/"complete.json") or validation["freeze"]!=sha(lock)
              or not r["full_split_covered"] or r["protocol"]!=v or r["split"]!=split or primary not in r["models"]):
            raise ValueError("Unbound full-A native evaluation")
        current={k:a["sha256"] for k,a in r["predictions"].items()}
        if identities and identities!=current:raise ValueError("The two primary protocols received different outputs")
        identities=current;names=list(r["models"])
        if split=="TEST":
            frames={k:scene_scores(directory,r,k) for k in names}
            if record is None:record=frames[primary]["log_name"]
            if any(not f.index.equals(record.index) for f in frames.values()):raise ValueError("Different full-A measurement rosters")
            values={k:f[["score"]].to_numpy() for k,f in frames.items()}
            clusters={"source_recordings":record.str.rsplit("_",n=2).str[0]};metrics=("score",)
        else:
            cohort=load_cohort(BINDING.read_bytes(),split);map_=load_mapping(HARD_MAPPING.read_bytes(),cohort,cohort)
            if r["hard_mapping_sha256"]!=sha(HARD_MAPPING) or r["groups"]!=225:raise ValueError("Different NavHard group mapping")
            frame=pd.read_csv(directory/primary/"per-scene.csv.gz",usecols=["token","log_name"],dtype={"token":str}).set_index("token")
            logs=frame["log_name"].str.rsplit("_",n=2).str[0];pairs=np.array([(logs[a],logs[b]) for a,b in map_])
            if not np.array_equal(pairs[:,0],pairs[:,1]):raise ValueError("Different stage-one recording identities")
            clusters={"source_recordings":pairs[:,0],"mapping_groups":np.arange(len(map_))}
            metrics=METRICS;values={k:official_rows(directory,r,k,set(cohort),map_) for k in names}
        block={"scores":{k:dict(zip(metrics,(100*x.mean(0)).tolist(),strict=True)) for k,x in values.items()},"primary_minus":{}}
        for k in names:
            if k==primary:continue
            delta=100*(values[primary]-values[k]);intervals={}
            for n,raw in clusters.items():
                grp,ix,counts=np.unique(raw,return_inverse=True,return_counts=True)
                if n=="source_recordings" and len(grp)!=(44 if split=="TEST" else 34):raise ValueError("Source number changed")
                draws=np.random.default_rng(271064).multinomial(len(grp),np.full(len(grp),1/len(grp)),size=10000)
                sums=np.stack([np.bincount(ix,weights=z) for z in delta.T],axis=1)
                q=np.quantile((draws@sums)/(draws@counts)[:,None],[.025,.975],axis=0).T
                intervals[n]={"n":len(grp),"ci95":dict(zip(metrics,q.tolist(),strict=True))}
            block["primary_minus"][k]={"delta":dict(zip(metrics,delta.mean(0).tolist(),strict=True)),"intervals":intervals}
        res[v]=block
    dst=root/"paired-contrasts.json";json_file(dst,{"primary":primary,"nomination":selected["b_nominee"],"frozen_sha256":sha(lock),
             "split":split,"observed_models":names,"predictions":identities,"exports_sha256":sha(root/"exports.json"),"protocols":res})
    print(group,split,{v:t["scores"][primary] for v,t in res.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("group",choices=tuple(PRIMARY));p.add_argument("split",choices=("TEST","NAVHARD"));a=p.parse_args();run(a.group,a.split)
