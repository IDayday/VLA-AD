"""Hold all driving outcomes and three EC tests fixed, vary only the jerk gate."""
from pathlib import Path
import numpy as np
import pandas as pd
from analyze import summarize
base=Path(__file__).resolve().parents[1]/"results/v2"
scored=base/"dlc-qwen-test-20261122"
analysis=base/"recording-test"
def load(k):
    native=pd.read_csv(scored/f"{k}.csv.gz",dtype={"token":str}).set_index("token").sort_index()
    rms=pd.read_csv(analysis/f"rms-{k}.csv.gz",dtype={"token":str}).set_index("token").sort_index()
    weight=.125*native.loc[rms.index,["no_at_fault_collisions","drivable_area_compliance",
                                       "driving_direction_compliance","traffic_light_compliance"]].prod(axis=1)
    other=(rms.acceleration<=.7)&(rms.yaw_rate<=.1)&(rms.yaw_accel<=.1)
    cols={}
    for thresh in [.125,.25,.375,.5,.625,.75,1.,1.25,1.5,2.,4.,np.inf]:
        col=native.score.copy();new=other&(rms.jerk<=thresh)
        col.loc[rms.index]+=weight*(new.astype(float)-rms.ec)
        cols[str(thresh)]=col
    return pd.DataFrame(cols),native.log_name
a,logs=load("aa");b,_=load("bb");delta=b-a
out=summarize(delta,logs.str.replace(r"_\d+_\d+$","",regex=True))
tab=pd.DataFrame(out).T
ref=pd.read_csv(analysis/"score-ablation.csv")
expected=ref[ref.quantity=='bb_minus_aa'].set_index('metric')['mean']
assert abs(100*tab.at["inf","mean"]-expected["drop_jerk"])<1e-9
assert abs(100*tab.at["0.5","mean"]-expected["all"])<1e-9
print(expected)
print(100*tab)
tab.to_csv(base/"jerk-threshold-sweep.csv")
