"""Replay every changed no-at-fault outcome and capture the policy (pre-human-filter) collision time."""
from pathlib import Path
import gzip,json,sys
import numpy as np
import pandas as pd
from v2 import score as v

root=Path(__file__).resolve().parents[1]
src=root/"results/projection/clock-v2-test"
dest=root/"results/collision-cases";dest.mkdir(exist_ok=True)
def read(name):
    return pd.read_csv(src/f"{name}.csv.gz",dtype={"token":str}).set_index("token").sort_index()
aa,bb=read('bb'),read('anchored')
wanted=set(aa.index[aa.no_at_fault_collisions!=bb.no_at_fault_collisions])
cases={r["token"]:r for r in v.read_json(v.BINDING)["TEST"] if r["token"] in wanted}
plans={}
for f in sorted((src/"inputs").glob("*.jsonl.gz")):
    for line in gzip.open(f,"rt"):
        r=json.loads(line)
        if r["token"] in wanted:plans[r["token"]]=r["candidates"]
v.initialize("TEST",dest)
scorer=v.settings[2]
native_score=scorer.score_proposals
events=[]
def capture(*args,**kwargs):
    scored=native_score(*args,**kwargs)
    if len(args[0])==2:
        time=scorer.time_to_at_fault_collision(1)
        events.append(None if np.isinf(time) else float(time))
    return scored
scorer.score_proposals=capture
out=[]
for tok,c in sorted(cases.items()):
    record={"token":tok,"log":c["log_name"]}
    for name,df in [('bb',aa),('anchored',bb)]:
        events.clear()
        score,=v.score_case(2,c,{"token":tok,"candidate_count":1,"model":"audit","seeds":[0],"plans":[plans[tok][name]]},v.settings)
        assert len(events)==1 and np.isclose(score["no_at_fault_collisions"],df.loc[tok,"no_at_fault_collisions"])
        pose=np.array(score["ego_simulated_states"])
        record[name]={"nc":float(score["no_at_fault_collisions"]),"collision_time_s":events[0],"xy":pose[:,:2].tolist(),"vx":pose[:,3].tolist(),
            "distance":np.r_[0.,np.cumsum(np.linalg.norm(np.diff(pose[:,:2],axis=0),axis=1))].tolist()}
    hit="bb" if record["bb"]["nc"]<record["anchored"]["nc"] else "anchored"
    i=round(record[hit]["collision_time_s"]*10)
    record.update(hit=hit,impact_t=i/10,retime_minus_native_dist_m=record["anchored"]["distance"][i]-record["bb"]["distance"][i],
                  retime_minus_native_speed_mps=record["anchored"]["vx"][i]-record["bb"]["vx"][i])
    out.append(record)
(Path(dest)/"matched.json").write_text(json.dumps(out))
print(pd.DataFrame(out)[["token","hit","impact_t","retime_minus_native_dist_m","retime_minus_native_speed_mps"]].to_string(index=False))
