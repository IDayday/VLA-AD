"""Fit and export the locked two-input single-world policy and verify the deployed forward pass."""

import joblib
import numpy as np
from scipy.linalg import solve

from motion_within_pair_data import OUT,write


def fit_export(src,cfg,static_tree,stem):
    ref,hard,k,alpha=cfg
    blocks=[src["hidden"],src["plan"]]
    if ref=="current":
        blocks=[blocks[0]-src["h0"][:,None,:],blocks[1]-src["p0"][:,None,:]]
    parts=[]; params={"reference":np.asarray(ref),"hard":np.asarray(hard)}
    for i,b in enumerate(blocks):
        n,d=b.shape[0],b.shape[-1]
        x=b.reshape(2*n,d).astype(float)
        mu=x.mean(0);sd=x.std(0)
        sd=np.where(sd>1e-5,sd,1.)
        params[f"mean_{i}"]=mu
        params[f"sd_{i}"]=sd
        parts.append(np.clip((x-mu)/sd,-8,8)/np.sqrt(d))
    x=np.column_stack(parts)
    mean=x.mean(0); x-=mean
    penalty=np.eye(2*n)
    slow=np.arange(0,2*n,2);fast=slow+1
    fraction=k/(1+k)/2
    penalty[slow,slow]-=fraction
    penalty[fast,fast]-=fraction
    penalty[slow,fast]+=fraction
    penalty[fast,slow]+=fraction
    dual=solve(x@x.T+alpha*penalty,np.tile([-1.,1.],n),assume_a="pos")
    params.update(weight=x.T@dual,offset=mean)
    np.savez_compressed(OUT/(stem+"-motion.npz"),**params)
    joblib.dump(static_tree,OUT/(stem+"-current-values.joblib"),compress=3)


class SingleWorldPolicy:
    def __init__(self,stem):
        with np.load(OUT/(stem+"-motion.npz"),allow_pickle=False) as f:
            self.params={k:f[k] for k in f.files}
        self.current_tree=joblib.load(OUT/(stem+"-current-values.joblib"))

    def __call__(self,current_features,history_hidden,history_plan,*,current_hidden=None,current_plan=None):
        values=[np.asarray(history_hidden,dtype=float),np.asarray(history_plan,dtype=float)]
        if self.params["reference"]=="current":
            if current_hidden is None or current_plan is None:
                raise ValueError("Locked policy requires the repeated-current forward pass")
            values=[values[0]-current_hidden,values[1]-current_plan]
        norm=[]
        for i,v in enumerate(values):
            if v.shape!=self.params[f"mean_{i}"].shape:
                raise ValueError("Expected a single-world feature vector")
            norm.append(np.clip((v-self.params[f"mean_{i}"])/self.params[f"sd_{i}"],-8,8)/np.sqrt(len(v)))
        signed=float((np.concatenate(norm)-self.params["offset"])@self.params["weight"])
        p=float(signed>0) if self.params["hard"] else np.clip((1+signed)/2,0,1)
        slow,fast=self.current_tree.predict(np.asarray(current_features)[None,:])[0]
        return float(signed),int((1-p)*slow+p*fast>0)


def verify_deployment(dest,signed,choices,stem,menu):
    policy=SingleWorldPolicy(stem)
    observed=[]
    for i in range(len(dest["id"])):
        for w in range(2):
            ref=({"current_hidden":dest["h0"][i],"current_plan":dest["p0"][i]}
                 if policy.params["reference"]=="current" else {})
            observed.append(policy(dest["static"][i],dest["hidden"][i,w],dest["plan"][i,w],**ref))
    scores,actions=np.asarray(observed).T
    error=float(np.max(np.abs(scores-signed.ravel())))
    mismatches=int(np.count_nonzero(actions!=choices.ravel()))
    if error>1e-8 or mismatches:
        raise ValueError(f"Single-world export disagrees with the batch scorer: {error}, {mismatches}")
    write(OUT/(stem+"-check.json"),{"heldout_worlds":len(actions),"action_disagreements":mismatches,
                                       "max_abs_score_shift":error,"reference":str(policy.params["reference"]),
                                       "three_camera_inputs_per_world":12,"qwen_calls_per_world":
                                       1+int(menu=="native" or policy.params["reference"]=="current")})
