"""Compare accepted cached-feature and fresh-sensor runs without pooling their outcomes."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import infer
sys.path.insert(0,str(infer.ROOT/"src/v2"))
from contrast import estimate
from recordings import session


def plans(path):
    metadata=json.loads((path/"protocol.json").read_bytes())
    if json.loads((path/"acceptance.json").read_bytes())["status"]!="accepted" or metadata["root_seed"]!=20261202:
        raise ValueError("Unaccepted or mismatched public planner inference")
    found={}
    for f in sorted(path.glob("rank-*/[0-9]*.json")):
        if f.with_suffix(".sha256").read_text().strip()!=infer.filehash(f):
            raise ValueError("Changed predictions")
        for r in json.loads(f.read_bytes()):
            if r["token"] in found:
                raise ValueError("Nonunique prediction")
            found[r["token"]]=r
    return found


def append(target,col,values,logs):
    names=list(values)
    point,low,high,ns,cs=estimate(np.column_stack(list(values.values())),logs)
    target.extend(dict(metric=col,quantity=k,mean=point[i],low=low[i],high=high[i],
                       scenes=int(ns[i]),sessions=int(cs[i])) for i,k in enumerate(names))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--cached-preds",type=Path,required=True)
    p.add_argument("--raw-preds",type=Path,required=True)
    p.add_argument("--cached-v1",type=Path,required=True)
    p.add_argument("--cached-v2",type=Path,required=True)
    p.add_argument("--raw-v1",type=Path,required=True)
    p.add_argument("--raw-v2",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    o=p.parse_args()
    o.output.mkdir(exist_ok=True,parents=True)
    cached,fresh=plans(o.cached_preds),plans(o.raw_preds)
    if set(cached)!=set(fresh):
        raise ValueError("Input cohort mismatch")
    tokens=sorted(cached)
    logs=np.array([session(cached[t]["log_name"]) for t in tokens])
    for t in tokens:
        if any(cached[t][key]!=fresh[t][key] for key in ("log_name","seed","rng_sha256")):
            raise ValueError(f"Changed random state or scene {t}")
    table=[]
    quantiles={}
    for model in ("il","rl"):
        a=np.stack([cached[t][model] for t in tokens])
        b=np.stack([fresh[t][model] for t in tokens])
        xy=np.linalg.norm(a[:,:,:2]-b[:,:,:2],axis=2)
        yaw=np.abs(np.arctan2(np.sin(a[:,:,2]-b[:,:,2]),np.cos(a[:,:,2]-b[:,:,2])))
        cols={"mean_xy_m":xy.mean(axis=1),"peak_xy_m":xy.max(axis=1),"endpoint_xy_m":xy[:,-1],"peak_yaw_rad":yaw.max(axis=1)}
        append(table,model,cols,logs)
        quantiles[model]={name:dict(zip(("p50","p90","p99","max"),np.quantile(vals,[.5,.9,.99,1.]))) for name,vals in cols.items()}
    for v,old,new in ((1,o.cached_v1,o.raw_v1),(2,o.cached_v2,o.raw_v2)):
        y={}
        for arm in ("aa","bb","ab","ba","anchored","low","rlsmooth","posavg","retime"):
            for name,root in (("cache",old),("raw",new)):
                if json.loads((root/"acceptance.json").read_bytes())["status"]!="accepted":
                    raise ValueError("Unaccepted score source")
                df=pd.read_csv(root/f"{arm}.csv.gz",dtype={"token":str}).set_index("token").sort_index()
                if set(df.index)!=set(tokens):
                    raise ValueError("Unmatched scores")
                y[name,arm]=df
        metrics=["score","ego_progress","no_at_fault_collisions","drivable_area_compliance"]
        if v==2:metrics.append("two_frame_extended_comfort")
        for metric in metrics:
            diff={k:(y["raw",k][metric]-y["cache",k][metric]).to_numpy()*100
                  for k in ("aa","bb","ab","ba","anchored","low","rlsmooth","posavg","retime")}
            diff["change_in_RL_minus_IL"]=diff["bb"]-diff["aa"]
            diff["change_in_anchored_minus_RL"]=diff["anchored"]-diff["bb"]
            append(table,f"v{v}_{metric}",diff,logs)
    pd.DataFrame(table).to_csv(o.output/"pipeline-differences.csv",index=False)
    infer.write(o.output/"acceptance.json",dict(status="accepted",scenes=len(tokens),sessions=len(set(logs)),
                  trajectory_quantiles=quantiles,direction="fresh original-camera execution minus cached-feature execution; matched scenes and RNG; separate evaluation runs"))


if __name__=="__main__":
    main()
