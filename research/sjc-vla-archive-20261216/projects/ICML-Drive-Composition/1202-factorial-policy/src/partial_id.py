"""Compute completion-agnostic bounds including EC spillovers to neighboring plans."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from analyze import summarize
root=Path(__file__).resolve().parents[1]/"results"
def run():
    v1=pd.read_csv(root/"analysis-main/scene-metrics.csv.gz",dtype={"token":str}).set_index("token")
    def load(k):
        p=root/"v2/dlc-qwen-test-20261122"/(k+".csv.gz")
        return pd.read_csv(p,dtype={"token":str}).set_index("token").loc[v1.index]
    a,b=load("aa"),load("bb")
    net=b.score-a.score
    x={}
    coverage={}
    for k,cap,target in [("ab","len_ext_a","len_b"),("ba","len_ext_b","len_a")]:
        r=load("ext_"+k)
        valid=v1[target]<=v1[cap]+1e-8
        # For a valid current action, predecessor uncertainty can change only the EC term.
        ordered=r.sort_values(["log_name","start_time"])
        prev_valid=valid.loc[ordered.index].groupby(ordered.log_name).shift(1)
        has_prev=ordered.two_frame_extended_comfort.notna()
        adjacent=ordered.groupby("log_name").start_time.diff().between(0,.55,inclusive="right")
        assert (adjacent==has_prev).all()
        affected=(has_prev & (prev_valid==False)).reindex(v1.index)
        # Conservative [0,1] for either missing trajectory in a coupled score.
        both=valid & ~affected
        x[k+"lo"]=r.score.where(both,0)
        x[k+"hi"]=r.score.where(both,1)
        coverage[k]={"self":int(valid.sum()),"joint":int(both.sum()),"only_predecessor":int((valid&affected).sum())}
        x[k+"support"]=both
    gl=.5*(x["balo"]-a.score+b.score-x["abhi"])
    gh=.5*(x["bahi"]-a.score+b.score-x["ablo"])
    vals=pd.DataFrame({"geometry_lower":gl,"geometry_upper":gh,"clock_lower":net-gh,"clock_upper":net-gl})
    common=x["absupport"]&x["basupport"]
    for k in ["aa","bb","ext_ab","ext_ba"]:
        vals[k]=load(k).score
    vals["geometry"]=(vals.ext_ba-vals.aa+vals.bb-vals.ext_ab)/2
    vals["clock"]=net-vals.geometry
    result={"support":coverage,"joint_n":int(common.sum()),"n":len(v1)}
    groups=a.log_name.str.replace(r"_\d+_\d+$","",regex=True)
    by_session=vals.groupby(groups).agg(["sum","size"])
    upper=by_session["clock_upper"]
    leave_one_out=(vals["clock_upper"].sum()-upper["sum"])/(len(vals)-upper["size"])
    result["leave_one_recording_clock_upper_range"]=[float(leave_one_out.min()),float(leave_one_out.max())]
    result["recordings_with_negative_upper"]=int((upper["sum"]<0).sum())
    result["recordings"]=len(upper)
    result["full"]=summarize(vals,groups);result["supported"]=summarize(vals.loc[common],groups.loc[common])
    path=root/"partial-id-v2.json";path.write_text(json.dumps(result,indent=2));print(result["support"],result["joint_n"],{k:round(v["mean"]*100,3) for k,v in result["full"].items()})
if __name__=="__main__":run()
