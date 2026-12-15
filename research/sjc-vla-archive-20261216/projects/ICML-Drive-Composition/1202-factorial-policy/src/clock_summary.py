"""Matched effects for clock policies on the official aggregation unit."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from analyze import summarize
from v2.contrast import group_values, MAPPING

def main():
    parser=argparse.ArgumentParser();parser.add_argument("folder",type=Path);args=parser.parse_args()
    receipt=json.loads((args.folder/"acceptance.json").read_text())
    assert receipt["status"]=="accepted"
    is_hard=receipt.get("navhard_groups")==225
    tab={}
    for name,record in receipt["arm_metrics"].items():
        frame=pd.read_csv(args.folder/(name+".csv.gz"),dtype={"token":str}).set_index('token').sort_index()
        if is_hard:
            frame=group_values(frame,list(json.loads(MAPPING.read_bytes()).values()))
        if abs(frame.score.mean()*100-record["value"])>1e-8:raise ValueError(name)
        if 'log_name' not in frame:frame['log_name']=frame.log_id
        tab[name]=frame
    logs=frame.log_name.str.replace(r"_\d+_\d+$","",regex=True)
    summary={}
    metrics=[k for k in ("score","no_at_fault_collisions","drivable_area_compliance","ego_progress",
                "time_to_collision_within_bound","comfort","lane_keeping","history_comfort","two_frame_extended_comfort") if k in frame]
    for metric in metrics:
        scores=pd.concat({k:v[metric] for k,v in tab.items()},axis=1).dropna()
        vals={k:scores[k] for k in scores}
        for a in ("anchored","free_clock","constant_accel","low","retime"):
            if a not in scores:continue
            for b in scores:
                if a!=b:vals[a+"-"+b]=scores[a]-scores[b]
        summary[metric]={"n":len(scores),"session_intervals":summarize(pd.DataFrame(vals),logs.loc[scores.index])}
    output=args.folder/"clock-summary.json"
    output.write_text(json.dumps(summary,indent=2))
    print(args.folder.name,{k:{m:round(100*v,3) for m,v in vv.items()} for k,vv in summary["score"]["session_intervals"].items() if k in ("anchored-bb","anchored-free_clock","anchored-retime","anchored-aa")})
if __name__=="__main__": main()
