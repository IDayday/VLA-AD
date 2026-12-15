"""Pair the formal current-action calibration treatments on a single frozen generator."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from navhard_pairing import BINDING,HARD_MAPPING,METRICS,load_cohort,load_mapping,official_rows
from test_pairing import scene_scores
from full_eval import RESULTS
from source import TASK,read,sha
from train import json_file

ROOT=TASK/"runtime/edge-full-support"
SEEDS=(271011,271012)
ARMS=("native-soft-mix","teacher-native-soft-mix","original")


def check_native(split,v):
    parent=ROOT/"evaluation"/split
    export=read(parent/"exports.json")
    freeze=ROOT/"design/freeze.json"
    folder=parent/("official-"+v)
    native=read(folder/"complete.json")
    proof=read(parent/(v+"-verified.json"))
    roster={f"{arm}-{s}" for arm in ARMS for s in SEEDS}
    if (export["selection"]!=sha(freeze) or proof["native_receipt"]!=sha(folder/"complete.json")
            or native["status"]!="complete" or not native["full_split_covered"] or native["split"]!=split
            or native["protocol"]!=v or set(native["models"])!=roster or export["weights"]!=read(freeze)["weights"]
            or any(native["predictions"][name]["sha256"]!=export["predictions"][name] for name in roster)):
        raise ValueError("Calibration comparison needs six exact, frozen native interventions")
    return folder,native,sha(folder/"complete.json")


def records(values,labels,cols):
    means={arm:np.stack(list(seeds.values())).mean(0) for arm,seeds in values.items()}
    def points(x):return dict(zip(cols,(100*x.mean(0)).tolist(),strict=True))
    output={"paired_seeds":SEEDS, "means":{a:points(x) for a,x in means.items()},
            "by_seed":{a:{s:points(x) for s,x in y.items()} for a,y in values.items()},"contrasts":{}}
    for name in ARMS[1:]:
        x=means[ARMS[0]]-means[name]
        entry={"delta_pp":points(x),"intervals":{}}
        for label,identity in labels.items():
            groups,ix,count=np.unique(identity,return_inverse=True,return_counts=True)
            draws=np.random.default_rng(271024).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=10000)
            totals=np.stack([np.bincount(ix,weights=c) for c in x.T],axis=1)
            ci=np.quantile(100*(draws@totals)/(draws@count)[:,None],[.025,.975],axis=0).T
            entry["intervals"][label]={"clusters":len(groups),"ci95":dict(zip(cols,ci.tolist(),strict=True))}
        output["contrasts"][name]=entry
    return output


def original_action_check(split):
    dest=ROOT/"evaluation"/split
    result={}
    for s in SEEDS:
        path=RESULTS/split/"sft-g2"/"exports"/f"winner-{s}"
        r=read(path/"complete.json")
        a=path/"official.json";b=dest/(f"original-{s}.json")
        if sha(a)!=r["official_sha256"] or sha(b)!=read(dest/"exports.json")["predictions"][f"original-{s}"]:
            raise ValueError("Original action trace changed")
        before,after=read(a),read(b)
        if before.keys()!=after.keys():raise ValueError("Original action rosters differ")
        keys=sorted(before)
        d=np.abs(np.array([before[k] for k in keys])-np.array([after[k] for k in keys]))
        result[str(s)]={"rows":len(keys),"exact_pose_rows":int((d.max((1,2))==0).sum()),"max_abs_component":float(d.max())}
    return result


def compare(split):
    result={}
    if split=="TEST":
        sessions=None
        for v in ("v2","v1"):
            folder,r,digest=check_native(split,v)
            if r["scenes"]!=12146:raise ValueError("Incomplete NAVTEST")
            frames={a:{s:scene_scores(folder,r,f"{a}-{s}") for s in SEEDS} for a in ARMS}
            if sessions is None:sessions=frames[ARMS[0]][SEEDS[0]]["log_name"]
            for seeds in frames.values():
                for frame in seeds.values():
                    if not frame.index.equals(sessions.index) or (v=="v2" and not frame["log_name"].equals(sessions)):
                        raise ValueError("Different source drives in a paired cell")
            source=sessions.str.rsplit("_",n=2).str[0]
            if source.nunique()!=44 or sessions.nunique()!=136:raise ValueError("Unexpected NAVTEST recording clustering")
            values={a:{s:x[["score"]].to_numpy() for s,x in rows.items()} for a,rows in frames.items()}
            result[v]={"native":digest,**records(values,{"source_recordings":source,"log_segments":sessions},("score",))}
    else:
        folder,r,digest=check_native(split,"navhard")
        c=load_cohort(BINDING.read_bytes(),split);mapping=load_mapping(HARD_MAPPING.read_bytes(),c,c)
        if r["groups"]!=225 or r["scenes"]!=5912 or r["hard_mapping_sha256"]!=sha(HARD_MAPPING):raise ValueError("Changed official NavHard mapping")
        frame=pd.read_csv(folder/(f"{ARMS[0]}-{SEEDS[0]}")/"per-scene.csv.gz",usecols=["token","log_name"],dtype={"token":str}).set_index("token")
        src=frame["log_name"].str.rsplit("_",n=2).str[0];groups=np.array([(src[a],src[b]) for a,b in mapping])
        if len(set(groups[:,0]))!=34 or not np.array_equal(groups[:,0],groups[:,1]):raise ValueError("Different source drives across stages")
        values={a:{s:official_rows(folder,r,f"{a}-{s}",set(c),mapping) for s in SEEDS} for a in ARMS}
        result["navhard"]={"native":digest,**records(values,{"source_recordings":groups[:,0],"mapping_groups":np.arange(len(mapping))},METRICS)}
    dest=ROOT/"evaluation"/split/"paired-controls.json"
    json_file(dest,{"split":split,"primary":"native-soft-mix","frozen":sha(ROOT/"design/freeze.json"),"same_training_seeds":True,
                    "earlier_original_actions":original_action_check(split),"protocols":result})
    print(split,{v:{a:d["delta_pp"] for a,d in cell["contrasts"].items()} for v,cell in result.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=("TEST","NAVHARD"))
    compare(parser.parse_args().split)
