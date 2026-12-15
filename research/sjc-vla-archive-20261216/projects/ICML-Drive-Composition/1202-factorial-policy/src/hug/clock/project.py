"""Registered single-RL-head timing functions on the observed twist and planned route."""
import os
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
frozen=os.environ.get("HUG_PROJECTION_FROZEN")
sys.path[:0]=[frozen] if frozen else [str(HERE.parents[1]/"projection"),str(HERE.parents[1])]
if frozen:
    from method import clock_bank
else:
    from clock_policy import clock_bank
from comparators import controls

def twist(scene):
    velocity=np.asarray(scene.ego_velocity,dtype=float)
    gap=float(scene.history[-1,2]-scene.history[-2,2])
    return np.array([velocity[0],velocity[1],np.arctan2(np.sin(gap),np.cos(gap))/0.1])


def submitted(il,rl,current_twist,arm):
    a,b=[np.asarray(p,dtype=float)[4:40:5] for p in (il,rl)]
    if arm=="retime":
        plan=controls(b)[arm]
    else:
        plan=clock_bank(a,b,current_twist)[arm]
    return np.column_stack((-plan[:,1],plan[:,0]))
