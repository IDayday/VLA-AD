"""Bound only the affected terms of the v2 score when the preceding plan lacks support."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from analyze import summarize

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"results/v2/dlc-qwen-test-20261122"
GATES=["no_at_fault_collisions","drivable_area_compliance","driving_direction_compliance","traffic_light_compliance"]


def row_bounds(table,current):
    ordered=table.sort_values(["log_name","start_time"])
    adjacent=ordered.two_frame_extended_comfort.notna()
    within=ordered.groupby("log_name").start_time.diff().between(0,.55,inclusive="right")
    if not within.equals(adjacent):
        raise ValueError("The reconstructed adjacency differs from the released scorer")
    prior=current.reindex(ordered.index).groupby(ordered.log_name).shift()
    predecessor_only=(adjacent & prior.eq(False)).reindex(table.index) & current
    gate=table[GATES].prod(axis=1)
    ec=table.two_frame_extended_comfort
    rest=5*table.ego_progress+5*table.time_to_collision_within_bound+2*table.lane_keeping+2*table.history_comfort
    exact=gate*(rest+2*ec.fillna(0))/(14+2*ec.notna())
    disparity=float((exact-table.score).abs().max())
    if disparity>1e-12:
        raise ValueError("Released single-stage score is not reconstructed")
    lower=table.score.where(current,0).mask(predecessor_only,gate*rest/16)
    upper=table.score.where(current,1).mask(predecessor_only,gate*(rest+2)/16)
    if ((lower>table.score+1e-12)|(upper<table.score-1e-12)).any():
        raise ValueError("Executed completion is outside its bounds")
    return lower,upper,dict(unsupported_current=int((~current).sum()),predecessor_only=int(predecessor_only.sum()),
                            maximum_score_reconstruction_error=disparity)


def main():
    archive=np.load(ROOT/"delivery/replication/qwen-navtest-pairs.npz",allow_pickle=False)
    index=pd.Index(archive["token"],name="token")
    distances={}
    for head in ("supervised","reinforced"):
        xy=archive[head][:,:,:2]
        distances[head]=np.linalg.norm(np.diff(xy,axis=1,prepend=np.zeros_like(xy[:,:1])),axis=2).cumsum(axis=1)
    frames={arm:pd.read_csv(BASE/(arm+".csv.gz"),dtype={"token":str}).set_index("token").loc[index] for arm in ("aa","bb","ext_ab","ext_ba")}
    a,b=frames["aa"].score,frames["bb"].score
    groups=frames["aa"].log_name.str.replace(r"_\d+_\d+$","",regex=True)
    coarse=json.loads((ROOT/"results/support-curve.json").read_bytes())
    result={}
    for position in (7,8,9):
        horizon=(position+1)*.5
        bounds={}
        diagnostics={}
        for arm,geometry,clock in (("ext_ab","supervised","reinforced"),("ext_ba","reinforced","supervised")):
            current=pd.Series(distances[clock][:,7]<=distances[geometry][:,position]+1e-8,index=index)
            lower,upper,diagnostics[arm]=row_bounds(frames[arm],current)
            bounds[arm]=(lower,upper)
        ab_low,ab_high=bounds["ext_ab"]
        ba_low,ba_high=bounds["ext_ba"]
        geom_low=(ba_low-a+b-ab_high)/2
        geom_high=(ba_high-a+b-ab_low)/2
        delta=b-a
        table=pd.DataFrame(dict(geometry_low=geom_low,geometry_high=geom_high,clock_low=delta-geom_high,clock_high=delta-geom_low))
        result[str(horizon)]=dict(arms=diagnostics,intervals=summarize(table,groups))
        original=coarse[f"v2-{horizon}"]["summary"]
        low,high=result[str(horizon)]["intervals"]["clock_low"],result[str(horizon)]["intervals"]["clock_high"]
        if low["mean"]<original["clock_lo"]["mean"]-1e-10 or high["mean"]>original["clock_hi"]["mean"]+1e-10:
            raise ValueError("Refined interval became wider")
        print(horizon,*[round(v*100,3) for v in (low["mean"],high["mean"],high["hi"])])
    out=ROOT/"results/metric-aware-bounds.json"
    out.write_text(json.dumps(dict(version="NAVSIM v2.2 one-stage",anchors=len(index),recordings=groups.nunique(),results=result),indent=2)+"\n")


if __name__=="__main__":
    main()
