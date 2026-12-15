"""Unaltered policy arms under the separate iteration-controlled HUGSIM experiment."""
import json
import os
from pathlib import Path
import sys

import numpy as np

frozen=Path(os.environ["HUG_PROJECTION_FROZEN"])
sys.path.insert(0,str(frozen))
from method import clock_bank
from calibration_policy import retime_plan

phase=np.array(json.loads((frozen/"fit.json").read_bytes())["coefficients"]["phase"])

def twist(scene):
    v=np.asarray(scene.ego_velocity,dtype=float)
    gap=float(scene.history[-1,2]-scene.history[-2,2])
    return np.array([v[0],v[1],np.arctan2(np.sin(gap),np.cos(gap))/.1])

def submitted(il,rl,current_twist,arm):
    a,b=[np.asarray(p,dtype=float)[4:40:5] for p in (il,rl)]
    if arm=="aa":
        plan=a
    elif arm=="bb":
        plan=b
    elif arm=="anchored":
        plan=clock_bank(a,b,current_twist)["anchored"]
    elif arm=="phase_rl":
        plan=retime_plan(b,phase)[0]
    else:
        raise ValueError(arm)
    return np.column_stack((-plan[:,1],plan[:,0]))
