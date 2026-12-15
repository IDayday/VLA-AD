"""Fixed physical readouts over the frozen G2 proposal and DrivoR heads."""

from pathlib import Path

import numpy as np


TASK=Path(__file__).resolve().parents[2]
RULES={"joint-a50":{"column":"joint","epsilon":.008,"alpha":.5},
       "joint-a67":{"column":"joint","epsilon":.008,"alpha":2/3}}
for version in ("v1","v2"):
    RULES[version+"-winner"]={"column":version,"epsilon":None,"alpha":0.}
    for epsilon,label in ((.0025,"e25"),(.008,"e80")):
        for alpha,suffix in ((0.,"a00"),(1/3,"a33"),(.5,"a50"),(2/3,"a67")):
            RULES[f"{version}-{label}-{suffix}"]={"column":version,"epsilon":epsilon,"alpha":alpha}


def apply(poses, scores, rule):
    p,d=poses[:,:64],poses[:,64]
    rows=np.arange(len(p)); col=rule["column"]
    utility=scores.mean(-1) if col=="joint" else scores[...,0 if col=="v1" else 1]
    winner=utility.argmax(1)
    eps=rule["epsilon"]
    if eps is None:
        return p[rows,winner]
    diff=scores[rows,winner][:,None]-scores
    loss=diff.max(-1) if col=="joint" else diff[...,0 if col=="v1" else 1]
    delta=p-d[:,None]
    yaw=np.abs(np.arctan2(np.sin(delta[...,2]),np.cos(delta[...,2]))).mean(-1)
    cost=np.linalg.norm(delta[...,:2],axis=-1).mean(-1)+1.5*yaw+1e-7*(1-utility)
    choice=p[rows,np.where(loss<=eps+1e-8,cost,np.inf).argmin(1)]
    alpha=rule["alpha"]
    if alpha==0:
        return choice
    if alpha==1:
        return d
    pair=np.stack((choice,d),axis=1)
    w=np.full(len(p),alpha,dtype=np.float32)
    weights=np.column_stack((1-w,w))
    weights=weights/weights.sum(1,keepdims=True)
    xy=(pair[...,:2]*weights[:,:,None,None]).sum(1)
    s=(np.sin(pair[...,2])*weights[:,:,None]).sum(1)
    c=(np.cos(pair[...,2])*weights[:,:,None]).sum(1)
    return np.concatenate((xy,np.arctan2(s,c)[:,:,None]),axis=-1).astype(np.float32)
