"""Choose or average nearby high-score complete trajectories from a single observation."""
from itertools import product
from pathlib import Path
import numpy as np
from menu import TASK
from credible_ties import distance

ROOT=TASK/"runtime/edge-local-consensus"
REG=TASK/"research/edge-local-consensus.md"
KINDS=("winner-local","behavior-local","behavior-pull","behavior-local-pull")
EPS=(.0025,.008)
RAD=(.75,2.,4.)
CONTROLS=("six-components","drivor-mean","hard-behavior","global-average")
def tag(kind,e,r):return f"{kind}-e{round(10000*e)}-r{round(100*r)}"
NAMES=CONTROLS+tuple(tag(k,e,r) for k,e,r in product(KINDS,EPS,RAD))

def average(poses,weights):
    w=weights/weights.sum(1,keepdims=True)
    xy=(poses[...,:2]*w[:,:,None,None]).sum(1)
    ss=(np.sin(poses[...,2])*w[:,:,None]).sum(1)
    cc=(np.cos(poses[...,2])*w[:,:,None]).sum(1)
    return np.concatenate((xy,np.arctan2(ss,cc)[:,:,None]),axis=-1).astype(np.float32)

def predict_batch(poses,prior,names):
    p=poses[:,:64];direct=poses[:,64];b=len(p);rows=np.arange(b);scores=prior.mean(-1)
    idx=scores.argmax(1);base=p[rows,idx];drop=(prior[rows,idx][:,None]-prior).max(-1)
    behavior=distance(p,direct[:,None])
    result={"six-components":base,"drivor-mean":direct}
    if "global-average" in names:result["global-average"]=average(p,np.ones_like(scores))
    for e in EPS:
        good=drop<=e+1e-8;best=np.where(good,behavior+1e-7*(1-scores),np.inf).argmin(1)
        if e==EPS[0]:result["hard-behavior"]=p[rows,best]
        for mode,sl in (("winner",idx),("behavior",best)):
            target=p[rows,sl];shift=p-target[:,None]
            d=np.linalg.norm(shift[...,:2],axis=-1).max(-1)
            yaw=np.abs(np.arctan2(np.sin(shift[...,2]),np.cos(shift[...,2]))).max(-1)
            diff=direct-target;ad=np.linalg.norm(diff[...,:2],axis=-1).max(-1)
            ay=np.abs(np.arctan2(np.sin(diff[...,2]),np.cos(diff[...,2]))).max(-1)
            for radius in RAD:
                local=tag(mode+"-local",e,radius);pull=tag("behavior-pull",e,radius);joint=tag("behavior-local-pull",e,radius)
                need=(local in names or (mode=="behavior" and joint in names))
                if not need and (mode!="behavior" or pull not in names):continue
                near=((ad<=radius)&(ay<=.35)).astype(np.float32)/3
                def attach(command):
                    return average(np.stack((command,direct),1),np.column_stack((1-near,near)))
                if need:
                    permitted=good&(d<=radius)&(yaw<=.35)
                    weights=np.where(permitted,np.exp(-np.maximum(drop,0)/e-.5*(d/radius)**2),0.)
                    if (weights.sum(1)<=0).any():raise ValueError("Missing within-mode center")
                    mean=average(p,weights)
                    if local in names:result[local]=mean
                    if mode=="behavior" and joint in names:result[joint]=attach(mean)
                if mode=="behavior" and pull in names:result[pull]=attach(target)
    for name in names:
        v=result[name]
        if v.shape!=(b,8,3) or not np.isfinite(v).all():raise ValueError("Invalid emitted command")
    return {k:result[k] for k in names}
