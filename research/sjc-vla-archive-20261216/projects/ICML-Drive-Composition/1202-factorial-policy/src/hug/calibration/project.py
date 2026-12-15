"""Apply a frozen NAVSIM-TUNE calibration to the current RL head, before controller conversion."""
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
SRC=HERE.parents[1]
frozen=Path(os.environ["HUG_PROJECTION_FROZEN"])
sys.path.insert(0,str(frozen))
from method import retime_plan

coefficients=np.array(json.loads((frozen/"fit.json").read_bytes())["coefficients"]["phase"])

def twist(scene):
    v=np.asarray(scene.ego_velocity,dtype=float)
    gap=float(scene.history[-1,2]-scene.history[-2,2])
    return np.array([v[0],v[1],np.arctan2(np.sin(gap),np.cos(gap))/.1])


def submitted(il,rl,current_twist,arm):
    if arm!="phase_rl":
        raise ValueError(arm)
    native=np.asarray(rl,dtype=float)[4:40:5]
    plan,gain=retime_plan(native,coefficients)
    if not np.array_equal(plan[-1],native[-1]) or not 0<=gain<=1+1e-9:
        raise ValueError("Calibration did not preserve the endpoint or attenuation interval")
    return np.column_stack((-plan[:,1],plan[:,0]))
