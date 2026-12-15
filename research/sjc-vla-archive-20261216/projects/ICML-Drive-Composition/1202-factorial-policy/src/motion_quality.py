"""Physical derivatives along requested trajectories and their four-second NAVSIM tracker rollouts."""
import gzip
import json
from pathlib import Path
import pickle
import sys
import numpy as np
import pandas as pd
from analyze import summarize
from v2 import score as driver
ROOT=Path(__file__).resolve().parents[1]
def main():
    folder=ROOT/"results/projection/clock-v2-test"
    summary=json.loads((folder/"acceptance.json").read_text());assert summary["status"]=="accepted"
    out=ROOT/"results/motion-quality";out.mkdir(exist_ok=True)
    driver.initialize("TEST",out)
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex as S
    obs=[]
    for f in sorted((folder/"raw").glob("*.pkl.gz")):
        inp=folder/"inputs"/(f.name.removesuffix(".pkl.gz")+".jsonl.gz")
        plans={r["token"]:r["candidates"] for r in map(json.loads,gzip.open(inp,"rt"))}
        # Sources were hashed on original acceptance. Match token and policy before measuring.
        for r in pickle.loads(gzip.decompress(f.read_bytes())):
            k=r["arm"];p=np.array(plans[r["token"]][k])
            v=np.linalg.norm(np.diff(np.vstack([np.zeros(2),p[:,:2]]),axis=0),axis=1)*2
            sim=np.asarray(r["ego_simulated_states"])
            if sim.shape[0]!=41:raise ValueError(sim.shape)
            ax=sim[1:,S.ACCELERATION_X];jx=np.diff(ax)/.1
            row=dict(token=r["token"],arm=k,log=r["log_id"],
                     requested_p95_abs_speed_jerk=np.quantile(np.abs(np.diff(v,n=2)*4),.95),
                     requested_peak_abs_accel=np.abs(np.diff(v)*2).max(),
                     tracker_p95_abs_long_jerk=np.quantile(np.abs(jx),.95),
                     tracker_rms_long_jerk=np.sqrt(np.mean(jx*jx)),
                     tracker_peak_deceleration=max(-ax.min(),0),
                     tracker_mean_long_velocity=sim[1:,S.VELOCITY_X].mean(),
                     tracker_distance=np.linalg.norm(np.diff(sim[:,:2],axis=0),axis=1).sum())
            obs.append(row)
    df=pd.DataFrame(obs)
    assert len(df)==12146*9 and not df.duplicated(["arm","token"]).any()
    df.to_csv(out/"physical.csv.gz",index=False)
    ans={}
    for k in df.columns[3:]:
        tab=df.pivot(index="token",columns="arm",values=k)
        logs=df[df.arm=="bb"].set_index("token").log.loc[tab.index].str.replace(r"_\d+_\d+$","",regex=True)
        for alt in ("anchored","low","retime","free_clock","uniform"):
            tab[alt+"_delta"]=tab[alt]-tab.bb
        ans[k]=summarize(tab,logs)
    (out/"summary.json").write_text(json.dumps(ans,indent=2))
    for k,v in ans.items():print(k,round(v["bb"]["mean"],3),round(v["anchored"]["mean"],3),v["anchored_delta"],flush=True)
if __name__=="__main__":main()
