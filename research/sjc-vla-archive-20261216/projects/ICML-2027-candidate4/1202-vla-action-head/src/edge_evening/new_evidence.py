"""Verify post-review arms against their individual original native submissions."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

T=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(T/"src/edge_proposals"))
from point_external_pairs import BINDING,HARD_MAPPING,METRICS,load_cohort,load_mapping,official_rows,scene_scores
from source import read,sha
from train import json_file

def main():
    out={};scores={}
    for proto in ("v1","v2","navhard"):
        split="NAVHARD" if proto=="navhard" else "TEST"
        paths=[T/"runtime/edge-scale-replication"/split/("native-"+proto),T/"runtime/edge-scale-support/evaluation/teacher"/split/("native-"+proto)]
        names=["nativeS-softT-271011","nativeT-softT-l0"];frames=[];forecasts=[];groups=None
        for directory,name in zip(paths,names,strict=True):
            proof=read(directory/"complete.json")
            if not proof["full_split_covered"] or proof["scenes"]!=(5912 if proto=="navhard" else 12146):raise ValueError("Incomplete split")
            forecast=Path(proof["predictions"][name]["file"]);digest=sha(forecast)
            if digest!=proof["predictions"][name]["sha256"]:raise ValueError("Forecast binding changed")
            forecasts.append(digest)
            if proto=="navhard":
                mapping=load_cohort(BINDING.read_bytes(),split);pairs=load_mapping(HARD_MAPPING.read_bytes(),mapping,mapping)
                if len(pairs)!=225:raise ValueError("Unexpected reactive map")
                f=official_rows(directory,proof,name,set(mapping),pairs)
                meta=pd.read_csv(directory/name/"per-scene.csv.gz",usecols=["token","log_name"],dtype={"token":str}).set_index("token")
                lg=meta.log_name.str.rsplit("_",n=2).str[0]
                g=np.asarray([lg[a] for a,b in pairs]);ix=METRICS.index("value");vals=f[:,ix]
            else:
                f=scene_scores(directory,proof,name).sort_index()
                metadata=pd.read_csv(directory.parent/"native-v2"/name/"per-scene.csv.gz",usecols=["token","log_name"],dtype={"token":str}).set_index("token")
                g=metadata.loc[f.index,"log_name"].str.rsplit("_",n=2).str[0].to_numpy();vals=f.score.to_numpy()
            if groups is not None and not np.array_equal(groups,g):raise ValueError("Unpaired source recordings")
            groups=g;frames.append(100*vals)
            if abs(frames[-1].mean()-proof["models"][name]["value"])>1e-6:raise ValueError("Native aggregate and independently recovered scores differ")
        unique,index,counts=np.unique(groups,return_inverse=True,return_counts=True)
        diff=frames[0]-frames[1];draw=np.random.default_rng(271088).multinomial(len(unique),np.full(len(unique),1/len(unique)),size=10000)
        ci=np.quantile((draw@np.bincount(index,weights=diff))/(draw@counts),[.025,.975])
        out[proto]=dict(means=[float(t.mean()) for t in frames],student_minus_teacher=float(diff.mean()),recording_ci95=ci.tolist(),recordings=len(unique),predictions=forecasts)
    if out["v1"]["predictions"]!=out["v2"]["predictions"]:raise ValueError("Different NAVTEST actions")
    json_file(T/"runtime/edge-evening/full-source-matched-native.json",dict(protocols=out,train_scenes=72075,seed=271011,denominator="one generator and optimization seed"))
    print({v:(s["student_minus_teacher"],s["recording_ci95"]) for v,s in out.items()})
if __name__=="__main__":main()
