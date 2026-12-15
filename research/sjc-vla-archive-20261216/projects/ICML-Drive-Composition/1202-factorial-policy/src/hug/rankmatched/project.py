"""Native RL and supervised-budget/RL-pace actions on the frozen four-second RL geometry."""
import os
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,os.environ["HUG_FACTOR_FROZEN"])
from operators import compose

def twist(scene):
    v=np.asarray(scene.ego_velocity,dtype=float)
    gap=float(scene.history[-1,2]-scene.history[-2,2])
    return np.array([v[0],v[1],np.arctan2(np.sin(gap),np.cos(gap))/.1])

def submitted(il,rl,current_twist,arm):
    a,b=[np.asarray(p,dtype=float)[4:40:5] for p in (il,rl)]
    if a.shape!=(8,3) or b.shape!=(8,3):
        raise ValueError("Expected two eight-waypoint 4 s curves")
    if arm=="bb":
        chosen=b
    elif arm=="bab":
        length_a=np.linalg.norm(np.diff(a[:,:2],axis=0,prepend=np.zeros((1,2))),axis=1).sum()
        chosen=compose(b,b,distance=length_a)
    else:
        raise ValueError(arm)
    return np.column_stack((-chosen[:,1],chosen[:,0]))
