"""Check native-RL repeat identity in physical states, predictions and scores at two tolerances."""
from pathlib import Path
import pickle
import json
import hashlib
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from executed import ROOT,save,read
from reproducibility import diagnostics

def equal(a,b,digits):
    x,y=np.asarray(a),np.asarray(b)
    if x.shape!=y.shape:return False
    if digits is not None and x.dtype.kind in "fiu" and y.dtype.kind in "fiu":
        x,y=np.round(x,digits),np.round(y,digits)
    return np.array_equal(x,y)

def main():
    run="rankmatched-bb16-v1"
    target=ROOT/run
    new=read(target/"acceptance.json")["receipts"]
    old={r["case"]["scenario_id"]:r for r in read(ROOT/"uncapped16-a1/acceptance.json")["receipts"] if r["case"]["arm"]=="bb"}
    out=[]
    for current in new:
        c=current["case"]
        earlier=old[c["scenario_id"]]
        record=diagnostics(earlier,current)
        physics=[]
        actions=[]
        state_digests=[]
        devices=[]
        for r in (earlier,current):
            ep=Path(r["episode"])
            actions.append([json.loads(l) for l in (ep/"factor-plans.jsonl").read_text().splitlines()])
            with (ep/"data.pkl").open("rb") as stream:
                payload=stream.read()
                state_digests.append(hashlib.sha256(payload).hexdigest())
                physics.append(pickle.loads(payload)[0]["frames"])
            devices.append(read(ep/"COMPLETE.json")["device"]["uuid"])
        record["executed_state_pickle_sha256_old_new"]=state_digests
        record["same_physical_ppu"]=devices[0]==devices[1]
        differences={}
        for d in (None,6):
            first={}
            for x,y in zip(*physics):
                i=int(round(x["time_stamp"]/.25))-1
                fields=[(tag,x[tag],y[tag]) for tag in ("time_stamp","is_key_frame","obj_names","ego_box","obj_boxes","collision","rc")]
                fields+=[("planned_traj",x["planned_traj"]["traj"],y["planned_traj"]["traj"]),("timestep",x["planned_traj"]["timestep"],y["planned_traj"]["timestep"])]
                fields+=[(f,actions[0][i][f],actions[1][i][f]) for f in ("ego_speed","ego_accel","submitted","il","rl","twist")]
                for k,a,b in fields:
                    if k not in first and not equal(a,b,d):first[k]=i
            if len(physics[0])!=len(physics[1]):first["length"]=min(map(len,physics))
            differences["exact" if d is None else "rounded_six_decimals"]=first
        record["first_differences"]=differences
        record["all_seven_scores_rounded_six_equal"]=all(round(earlier["score"][k],6)==round(current["score"][k],6) for k in earlier["score"])
        out.append(record)
    result=dict(n=len(out),new_decisions=sum(r["trajectory_lengths"][1] for r in out),
                same_physical_ppu_count=sum(r["same_physical_ppu"] for r in out),
                exact_state_pickle_sha256_count=sum(len(set(r["executed_state_pickle_sha256_old_new"]))==1 for r in out),
                exact_trajectory_count=sum(not r["first_differences"]["exact"] for r in out),
                six_decimal_trajectory_count=sum(not r["first_differences"]["rounded_six_decimals"] for r in out),
                exact_score_count=sum(r["all_metric_exact"] for r in out),six_decimal_score_count=sum(r["all_seven_scores_rounded_six_equal"] for r in out),
                all_input_digests_same=sum(r["first_difference"]["input_sha256"] is None and len(set(r["trajectory_lengths"]))==1 for r in out),
                all_noise_digests_same=sum(r["first_difference"]["noise_sha256"] is None and len(set(r["trajectory_lengths"]))==1 for r in out),
                all_reasoning_digests_same=sum(r["first_difference"]["reasoning_sha256"] is None and len(set(r["trajectory_lengths"]))==1 for r in out),cases=out)
    save(target/"native-repeat-identity.json",result)
    print({k:v for k,v in result.items() if k!="cases"})

if __name__=="__main__":main()
