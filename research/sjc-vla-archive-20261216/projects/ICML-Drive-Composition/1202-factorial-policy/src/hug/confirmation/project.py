"""The exact frozen BB, whole-clock BA and current-speed anchored policies for the new roster."""
import os
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,os.environ["HUG_PROJECTION_FROZEN"])
from method import clock_bank
from operators import compose

def twist(scene):
    velocity=np.asarray(scene.ego_velocity,dtype=float)
    gap=float(scene.history[-1,2]-scene.history[-2,2])
    return np.array([velocity[0],velocity[1],np.arctan2(np.sin(gap),np.cos(gap))/.1])

def submitted(il,rl,current_twist,arm):
    a,b=[np.asarray(p,dtype=float)[4:40:5] for p in (il,rl)]
    if arm=="bb":
        plan=b
    elif arm=="ba":
        plan=compose(b,a)
    elif arm=="anchored":
        plan=clock_bank(a,b,current_twist)["anchored"]
    else:
        raise ValueError(arm)
    return np.column_stack((-plan[:,1],plan[:,0]))
