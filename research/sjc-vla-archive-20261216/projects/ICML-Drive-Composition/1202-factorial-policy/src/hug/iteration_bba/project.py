"""Transfer normalized time profiles on a native four-second path with its original terminal budget."""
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


def own_range(path,clock):
    g=np.asarray(path,dtype=float)
    t=np.asarray(clock,dtype=float)
    if g.shape!=(8,3) or t.shape!=g.shape:
        raise ValueError("Expected eight 2Hz poses per head")
    length=np.linalg.norm(np.diff(g[:,:2],axis=0,prepend=np.zeros((1,2))),axis=1).sum()
    s=np.linalg.norm(np.diff(t[:,:2],axis=0,prepend=np.zeros((1,2))),axis=1).cumsum()
    u=s/s[-1] if s[-1]>1e-10 else np.arange(1,9)/8
    distances=np.clip(u*length,0,length)
    distances[-1]=length
    if np.any(np.diff(distances)<0) or np.any(distances>length):
        raise ValueError("Clock left the original path support")
    reference=np.zeros_like(g)
    reference[:,0]=distances
    transported=compose(g,reference)
    # Confirm equivalence to the registered distance-normalization operator, up to numerical endpoint rounding.
    check=compose(g,t,distance=length)
    np.testing.assert_allclose(transported[:,:2],check[:,:2],atol=1e-8,rtol=1e-10)
    np.testing.assert_allclose(transported[-1,:2],g[-1,:2],atol=1e-8,rtol=1e-10)
    transported[-1]=g[-1]
    return transported,distances


def submitted(il,rl,current_twist,arm):
    a,b=[np.asarray(p,dtype=float)[4:40:5] for p in (il,rl)]
    if arm=="bba":
        plan,_=own_range(b,a)
    elif arm=="aab":
        plan,_=own_range(a,b)
    else:
        raise ValueError(arm)
    return np.column_stack((-plan[:,1],plan[:,0]))
