"""Compare native-range time profiles in matched four-second tracking simulations."""
from pathlib import Path
import gzip
import hashlib
import json
import pickle
import numpy as np
import pandas as pd

from analyze import summarize
from v2 import score as simulator

ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/"results/v2/dlc-qwen-pace-20261122"
OUT=ROOT/"results/motion-quality/qwen-native-pace"

def main():
    source=json.loads((FOLDER/"acceptance.json").read_bytes())
    if source["status"]!="accepted" or source["scenes"]!=12146:raise ValueError("Incomplete pace comparison")
    OUT.mkdir(exist_ok=True,parents=True)
    simulator.initialize("TEST",OUT)
    observed=[]
    for file in sorted((FOLDER/"raw").glob("*.pkl.gz")):
        payload=file.read_bytes()
        if hashlib.sha256(payload).hexdigest()!=json.loads(file.with_suffix(".json").read_bytes())["sha256"]:
            raise ValueError("Invalid simulated-state shard")
        for row in pickle.loads(gzip.decompress(payload)):
            if row["cell"] not in ("aa","aab","bba"):continue
            s=np.asarray(row["ego_simulated_states"])
            assert s.shape[0]==41
            observed.append(dict(token=row["token"],arm=row["cell"],log=row["log_name"],
                                 jerk95=np.quantile(abs(np.diff(s[1:,5])/.1),.95),
                                 speed=np.mean(s[1:,3]),distance=np.linalg.norm(np.diff(s[:,:2],axis=0),axis=1).sum()))
    table=pd.DataFrame(observed)
    reference=pd.read_csv(ROOT/"results/motion-quality/physical.csv.gz",dtype={"token":str})
    reference=reference.rename(columns=dict(tracker_p95_abs_long_jerk="jerk95",tracker_mean_long_velocity="speed",tracker_distance="distance"))
    result={}
    for key in ("jerk95","speed","distance"):
        q=table.pivot(index="token",columns="arm",values=key)
        b=reference.pivot(index="token",columns="arm",values=key).reindex(q.index)
        assert len(q)==12146 and np.isfinite(q.values).all() and np.max(abs(q.aa-b.aa))<1e-11
        q["bb"]=b.bb
        q["aab_delta_vs_aa"]=q.aab-q.aa
        q["bba_delta"]=q.bba-q.bb
        groups=reference[reference.arm=="bb"].set_index("token").log.loc[q.index].str.replace(r"_\d+_\d+$","",regex=True)
        result[key]=summarize(q,groups)
    (OUT/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print({k:v["bba_delta"] for k,v in result.items()})


if __name__=="__main__":main()
