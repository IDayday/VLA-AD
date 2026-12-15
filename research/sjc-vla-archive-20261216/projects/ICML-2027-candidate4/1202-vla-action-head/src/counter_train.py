"""Enrich finite return superlevel sets with measured off-grid actions while training a continuous policy."""
import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch.nn import functional as F

from dense_decision import ProbeGeometry,log_margin
from direct_actor import coordinates,trajectory_loss
from direct_finetune import train
from train_data import tensor

THRESHOLDS=np.array([.50,.70,.85,.95],dtype=np.float32)

def matched_negatives(q,estimated,valid,radii):
    selected_false=np.zeros((len(q),len(THRESHOLDS),q.shape[1]),bool)
    selected_consistent=np.zeros_like(selected_false)
    dr=[];dv=[]
    for i,(truth,static,mask,length) in enumerate(zip(q,estimated,valid,radii)):
        for k,tau in enumerate(THRESHOLDS):
            below=mask&(truth<tau)
            bad=np.flatnonzero(below&(static>=tau));known=np.flatnonzero(below&(static<tau))
            if not len(bad) or not len(known):continue
            spread=max(np.median(length[mask]),.05)
            cost=np.abs(length[bad,None]-length[known][None,:])/spread+np.abs(truth[bad,None]-truth[known][None,:])/.15
            b,g=linear_sum_assignment(cost)
            selected_false[i,k,bad[b]]=True;selected_consistent[i,k,known[g]]=True
            dr.extend(np.abs(length[bad[b]]-length[known[g]]).tolist());dv.extend(np.abs(truth[bad[b]]-truth[known[g]]).tolist())
    if not np.array_equal(selected_false.sum(-1),selected_consistent.sum(-1)):raise ValueError("Unmatched same-scene controls")
    return selected_false,selected_consistent,dict(edges=len(dr),mean_radius_delta=float(np.mean(dr)) if dr else None,mean_true_reward_delta=float(np.mean(dv)) if dv else None)

def prepare(cfg,device):
    dense=Path(cfg.pack);native=Path(cfg.native);grad=Path(cfg.projection)
    bank_meta=json.loads((dense/"complete.json").read_text());nat_meta=json.loads((native/"complete.json").read_text())
    projection=json.loads((grad/"complete.json").read_text())
    if bank_meta['scope']!='TRAIN' or not bank_meta['full'] or nat_meta["population"]!="TRAIN" or nat_meta["purpose"]!="primary_generator" or projection['source_panel_sha256']!=nat_meta['panel_sha256']:
        raise ValueError("Unaligned dense and on-policy TRAIN sources")
    with np.load(native/"panel.npz") as f, np.load(grad/"measurements.npz") as hints:
        if not np.array_equal(f["tokens"],hints["tokens"]):raise ValueError("The proxy measurements must be for the same native panel rows")
        fit=f["split"]=="TRAIN_FIT"
        ix=f["corpus_row"][fit]
        ntok=f["tokens"][fit]
        poses=f["poses"][fit,:49]
        nq=f["returns_by_protocol"][fit,:49].mean(-1).astype(np.float32)
        predicted=hints["proxy"][fit,:49,:,0].mean(-1)
        allowed=f["same_information_train_mask"][fit,:49].copy()
        distance=f["phi_distance"][fit,:49]
    # Matched negative insertion uses interventions. The pre-existing model center is shared as an anchor.
    allowed[:,0]=False
    mf,mc,stats=matched_negatives(nq,predicted,allowed,distance)
    load=lambda name:np.load(dense/(name+".npy"),mmap_mode="r")
    dense_tok=load("token");N=len(dense_tok)
    if not np.array_equal(dense_tok[ix],ntok):raise ValueError("Raw TRAIN lookup mismatch")
    smoke=getattr(cfg,"smoke",False)
    rows=np.unique(np.r_[ix,np.arange(4)]) if smoke else np.arange(N)
    view=lambda a:a[rows] if smoke else a
    which=np.zeros(N,np.int32);which[ix]=np.arange(1,len(ix)+1)
    def pad(a,fill=0):
        return np.concatenate([np.full((1,*a.shape[1:]),fill,dtype=a.dtype),a],axis=0)
    valid=np.concatenate([np.ones((len(nq),1),bool),allowed[:,1:]],axis=1)
    maxq=np.where(valid,nq,-np.inf).max(1,keepdims=True)
    best=np.where(valid&(nq>=maxq-1e-7),distance,np.inf).argmin(1)
    bank_poses=tensor(load("poses"),device)
    result=dict(q=tensor(view(load("reward")),device),bank=ProbeGeometry(bank_poses),poses=bank_poses,
                dense_teacher=tensor(view(load("teachers")[:,2]).astype(np.int32),device).long(),
                which=tensor(view(which),device).long(),tokens=view(dense_tok),
                nphi=coordinates(tensor(pad(poses),device)),ntarget=tensor(pad(poses[np.arange(len(ix)),best]),device),
                nq=tensor(pad(nq),device),guess=tensor(pad(predicted),device),valid=tensor(pad(allowed),device),
                false_match=tensor(pad(mf),device),consistent_match=tensor(pad(mc),device),
                design=dict(full_bank_receipt=bank_meta["source_sha256"],native_source=nat_meta["panel_sha256"],
                            projection_source=projection["sha256"],fit_rows=len(ix),thresholds=THRESHOLDS.tolist(),matching=stats))
    return rows,result

def nearest_site(dist,points,mask,rows):
    # Points are shared across scenes for the static library and scene-specific for measured actions.
    ds=dist.masked_fill(~mask,torch.inf)
    val,idx=ds.min(1)
    return val,points[idx] if points.ndim==2 else points[rows,idx]

def set_loss(p,hi,lo,hval,lval,margin):
    supported=torch.isfinite(hval)&torch.isfinite(lval)
    sep=(hi-lo).norm(dim=1).clamp_min(.05)
    err=((p-hi).square().sum(1)-(p-lo).square().sum(1))/(2*sep)
    return torch.where(supported,log_margin(err,margin),0.).mean()

def choose(existing,added):
    v,p=existing;w,q=added
    return torch.minimum(v,w),torch.where((w<v)[:,None],q,p)

def step(model,latent,plan,idx,cases,data,cfg,rng):
    p=coordinates(plan);q=data["q"][idx]
    n=data["which"][idx];nl=data["nq"][n];nh=data["guess"][n];obs=data["valid"][n]
    local=data["nphi"][n];bank=data["bank"];batch=torch.arange(len(idx),device=plan.device)
    with torch.no_grad():
        d=bank.distances(plan.detach());ld=.5*(p.detach()[:,None]-local).square().sum(-1)
    preference=plan.sum()*0;control=plan.sum()*0;affected=0.
    active_thresholds=[.85] if cfg.method=="single" else THRESHOLDS.tolist()
    for threshold in active_thresholds:
        k=int(np.abs(THRESHOLDS-threshold).argmin())
        sh=nearest_site(d,bank.a,q>=threshold,batch);sl=nearest_site(d,bank.a,q<threshold,batch)
        truth_low=obs&(nl<threshold);truth_high=obs&(nl>=threshold)
        method=cfg.method
        if method in ("false_only","single","both_false"):
            low=truth_low&(nh>=threshold)
        elif method=="matched_false":low=data["false_match"][n,k]
        elif method=="matched_consistent":low=data["consistent_match"][n,k]
        elif method in ("all_low","both","separate"):low=truth_low
        elif method=="shuffled":
            rotated=torch.cat([nl[:,:1],nl[:,1:].reshape(len(nl),8,6).roll(3,1).reshape(len(nl),48)],1)
            low=obs&(rotated<threshold)&(nh>=threshold)
        else:low=torch.zeros_like(obs)
        high=truth_high if method in ("all_high","both","both_false","separate") else torch.zeros_like(obs)
        ah=nearest_site(ld,local,high,batch);al=nearest_site(ld,local,low,batch)
        if method=="separate":
            preference=preference+set_loss(p,sh[1],sl[1],sh[0],sl[0],cfg.margin)
            # Weight per actual eligible source. Preserve scaling under random TRAIN exposure.
            local_part=set_loss(p,ah[1],al[1],ah[0],al[0],cfg.margin)
            control=control+local_part
        else:
            h,g=choose(sh,ah);l,b=choose(sl,al)
            preference=preference+set_loss(p,g,b,h,l,cfg.margin)
        affected=affected+(al[0]<sl[0]).float().mean()
    preference=preference/len(active_thresholds);control=control/len(active_thresholds)
    bc=trajectory_loss(plan,cases.gt[idx]);dense_target=data["poses"][data["dense_teacher"][idx]]
    dense_teacher=trajectory_loss(plan,dense_target)
    masked_target=torch.where((n>0)[:,None,None],data["ntarget"][n],dense_target)
    actual_teacher=trajectory_loss(plan,masked_target)
    loss=.5*bc+.35*dense_teacher+.15*actual_teacher+cfg.pref_weight*(preference+control)
    return loss,dict(bc=bc,dense_teacher=dense_teacher,native_teacher=actual_teacher,level=preference,separate_native=control,
                     fraction_changed_nearest_low=affected/len(active_thresholds),native_exposure=(n>0).float().mean())
if __name__=="__main__":train(prepare,step,["counter_train.py","dense_decision.py"])
