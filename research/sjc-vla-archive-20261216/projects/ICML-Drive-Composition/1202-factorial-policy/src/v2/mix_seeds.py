"""Re-pair consecutive plans across seeds while holding the marginal policy samples exactly fixed."""
import gzip
import hashlib
import json
import os
import pickle
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
from v2 import score as v
from analyze import summarize

def h(x):
    return hashlib.sha256(x).hexdigest()

def read_raw(folder):
    receipt=json.loads((folder/"acceptance.json").read_text())
    if not (receipt["status"]=="accepted" and receipt["scenes"]==12146):raise ValueError(folder)
    for f in sorted((folder/"raw").glob("*.pkl.gz")):
        buf=f.read_bytes()
        r=json.loads(f.with_suffix(".json").read_text())
        if h(buf)!=r["sha256"] or r["identity"]["run_hash"]!=receipt["protocol_sha256"]:raise ValueError(f)
        yield from pickle.loads(gzip.decompress(buf))

def main():
    dest=ROOT/"results/v2/mixed-seeds";dest.mkdir(parents=True,exist_ok=True)
    v.initialize("TEST",dest)
    from aggregate import reduce_seed
    dirs=[ROOT/f"results/v2/dlc-qwen-test-{s}" for s in range(20261121,20261124)]
    cohort=pd.DataFrame([r for d in dirs for r in read_raw(d)])
    if len(cohort)!=3*6*12146 or cohort.duplicated(["token","cell","seed"]).any():raise ValueError("invalid cohort")
    base={s:int(h(("balanced-replanning-v1:"+s).encode())[:16],16)%3 for s in cohort.token.unique()}
    cohort["offset"]=(cohort.seed-20261121-cohort.token.map(base))%3
    keys=["score","two_frame_extended_comfort","ego_progress","lane_keeping"]
    allrows=[]
    for (cell,offset),part in cohort.groupby(["cell","offset"]):
        if len(part)!=12146 or not part.token.is_unique:raise ValueError("imbalance")
        final,_=reduce_seed(part.copy(),2,None)
        final=final[["token","log_name",*keys]].copy()
        final["cell"]=cell;final["offset"]=offset;allrows.append(final)
    table=pd.concat(allrows,ignore_index=True)
    table.to_csv(dest/"rescored.csv.gz",index=False)
    stats={}
    for key in keys:
        mixed=table.groupby(["token","cell"])[key].mean().unstack()
        native={}
        for cell in mixed:
            fs=[pd.read_csv(d/(cell+".csv.gz"),dtype={"token":str}).set_index("token").sort_index() for d in dirs]
            native[cell]=pd.concat([f[key] for f in fs],axis=1).mean(axis=1)
        fixed=pd.DataFrame(native).reindex(mixed.index)
        if key in ("ego_progress","lane_keeping") and not np.allclose(fixed,mixed,atol=1e-12,equal_nan=True):raise ValueError("marginal scores changed")
        def calc(t):
            delta=t.bb-t.aa
            geom=(t.ext_ba-t.aa+t.bb-t.ext_ab)/2
            return t.assign(net=delta,geometry=geom,clock=delta-geom)
        mixed,fixed=map(calc,(mixed,fixed))
        values=pd.concat([mixed.add_prefix("mixed_"),fixed.add_prefix("fixed_"),(mixed-fixed).add_prefix("change_")],axis=1).dropna()
        logs=fs[0].log_name.reindex(values.index).str.replace(r"_\d+_\d+$","",regex=True)
        stats[key]={"n":len(values),"estimates":summarize(values,logs)}
    (dest/"acceptance.json").write_text(json.dumps(dict(status="accepted",seeds=3,n=12146,cells=6,stats=stats),indent=2))
if __name__=="__main__":main()
