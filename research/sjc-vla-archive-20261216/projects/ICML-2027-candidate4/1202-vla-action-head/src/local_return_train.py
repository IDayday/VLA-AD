"""One-decision improvement from native evaluations of the previous policy's action and smooth perturbations."""
import json
from pathlib import Path
import math
import numpy as np
import torch
from torch.nn import functional as F

from direct_actor import trajectory_loss,coordinates
from direct_finetune import train
from level_loss import level_objective
from train_data import tensor

def prepare(cfg,device):
    root=Path(cfg.pack)
    meta=json.loads((root/"complete.json").read_text())
    if (meta["population"],meta["purpose"])!=("TRAIN","primary_generator"):raise ValueError("Use the primary TRAIN-only on-policy panel")
    with np.load(root/"panel.npz",allow_pickle=False) as arrays:
        fit=arrays["split"]=="TRAIN_FIT"
        orig_rows=arrays["corpus_row"][fit]
        if not fit.any() or arrays["same_information_train_mask"][~fit].any():raise ValueError("Invalid TRAIN fit mask")
        scores=arrays["returns_by_protocol"][fit,:49].astype(np.float32)
        masks=arrays["same_information_train_mask"][fit,:49]
        if not masks[:,0].all() or (arrays["role"][1:49]!=1).any():raise ValueError("Unexpected action exposure")
        command=arrays["poses"][fit,:49].astype(np.float32);logits=arrays["control"][fit,:49].astype(np.float32)
        dist=arrays["phi_distance"][fit,:49].astype(np.float32)
        radii=arrays["realized_radius"][fit,:49].astype(np.float32)
        axis=arrays["axis_basis"][:8].astype(np.float32)
        tokens=arrays["tokens"][fit]
    q=cfg.v1_weight*scores[:,:,0]+(1-cfg.v1_weight)*scores[:,:,1]
    # For endpoints at radii 1 and 2, both the endpoint and the measured half step must be available.
    ids=np.arange(1,49).reshape(8,3,2)
    ends=ids[:,1:,:].reshape(-1);halves=ids[:,:2,:].reshape(-1)
    shuffled=ids[np.roll(np.arange(8),3),:2,:].reshape(-1)
    end=np.r_[0,ends];half=np.r_[0,halves];sham=np.r_[0,shuffled]
    eligible=masks[:,end]&masks[:,half]
    near=np.where(masks[:,sham],q[:,sham],q[:,:1])
    # Endpoints are shared across the true, wrong-axis and half-target controls. Ties favor staying close to the old plan.
    if cfg.method in ('all_best','native_levels','native_single','weighted','es','bc','anchor'):
        value=q;choices=np.arange(49);allow=masks
    else:
        choices=end;allow=eligible
        half_q=near if cfg.method=="wrong_half" else q[:,half]
        if cfg.method=="min_half":value=np.minimum(q[:,end],half_q)
        else:value=(1-cfg.half_probability)*q[:,end]+cfg.half_probability*half_q
    maxval=np.where(allow,value,-np.inf).max(1,keepdims=True)
    ties=allow&(value>=maxval-1e-7)
    selected=np.where(ties,dist[:,choices],np.inf).argmin(1)
    slot=half[selected] if cfg.method=="half_target" else choices[selected]
    row=np.arange(len(tokens));selected_pose=command[row,slot]
    if cfg.method=="anchor":selected_pose=command[:,0].copy()
    # ES in physical acceleration/curvature units averages the measured symmetric slopes along the fixed axes.
    if cfg.method=="es":
        raw=q[:,1:].reshape(-1,8,3,2)
        norms=radii[:,1:].reshape(-1,8,3,2).sum(-1)
        valid=masks[:,1:].reshape(-1,8,3,2).all(-1)
        slopes=np.divide(raw[...,1]-raw[...,0],norms,out=np.zeros_like(norms),where=(norms>1e-6)&valid)
        slope=np.divide(slopes.sum(2),np.maximum(valid.sum(2),1))
        # The directions are partially redundant. Preserve the same unwhitened ES estimator as the registered reference.
        v=np.einsum("nb,btk->ntk",slope,axis)/(np.maximum(valid.any(2).sum(1),1)[:,None,None])
        mag=np.sqrt(np.sum(v*v,axis=(1,2))/8)
        unit=np.array([1.,.025],np.float32);base=np.tanh(logits[:,0])*np.array([6.,.26],np.float32)
        target=base+v*unit*cfg.es_scale/np.maximum(mag[:,None,None],.05)
        eps=1e-5;controls=np.arctanh(np.clip(target/np.array([6.,.26],np.float32),-1+eps,1-eps))
        from direct_actor import DirectActor
        with torch.no_grad():
            aux=np.load(Path(cfg.corpus)/"TRAIN/aux.npy",mmap_mode="r")[orig_rows]
            selected_pose=DirectActor.integrate(torch.from_numpy(aux),torch.tensor(controls).float()).numpy()
    data={"tokens":tokens,"chosen":tensor(selected_pose,device),"center":tensor(command[:,0],device),
          "design":{"primary_panel_sha256":meta["panel_sha256"],"fit_rows":int(fit.sum()),"panel_rows":len(fit),
                    "endpoint_choices":len(choices),"fraction_picking_center":float((slot==0).mean()),
                    "end_native_gain":float(np.mean(q[row,slot]-q[:,0]))}}
    if cfg.method in ('native_levels','native_single','weighted'):
        data.update(actions=tensor(command,device),q=tensor(q,device),mask=tensor(masks,device))
    return orig_rows,data

def step(model,latent,plan,idx,cases,data,cfg,rng):
    original=data["center"][idx];anchor=trajectory_loss(plan,original)
    bc=trajectory_loss(plan,cases.gt[idx]);teacher=trajectory_loss(plan,data["chosen"][idx])
    zero=teacher.detach()*0
    extra=zero;regret=zero
    if cfg.method in ("native_levels","native_single","weighted"):
        acts=data["actions"][idx];mask=data["mask"][idx];q=data["q"][idx]
        if cfg.method=="weighted":
            w=(q/cfg.weight_temperature).masked_fill(~mask,-torch.inf).softmax(1)
            # Expected original imitation loss has yaw/XY terms evaluated at each distinct action.
            pe=plan[:,None].expand_as(acts)
            scale=torch.tensor([3.,1.5],device=plan.device)
            xy=F.smooth_l1_loss(pe[...,:2]/scale,acts[...,:2]/scale,reduction="none",beta=.4).mean((-1,-2))
            yaw=(1-(pe[...,2]-acts[...,2]).cos()).mean(-1)
            teacher=(w*(xy+1.5*yaw)).sum(1).mean()
        else:
            # Invalid/duplicate sign pairs get no extra influence in the nearest-set objectives.
            acts=torch.where(mask[:,:,None,None],acts,original[:,None])
            q=torch.where(mask,q,q[:,:1])
            extra,regret=level_objective(plan,acts,q,"levels" if cfg.method=="native_levels" else "single_level",cfg.margin,cfg.band)
    if cfg.method=="bc":teacher=bc
    loss=cfg.bc_weight*bc+cfg.anchor_weight*anchor+(1-cfg.bc_weight-cfg.anchor_weight)*teacher+cfg.pref_weight*extra
    return loss,dict(teacher=teacher,cloning=bc,anchor=anchor,native_preference=extra,native_probe_regret=regret)

if __name__=="__main__":train(prepare,step,["local_return_train.py","level_loss.py"])
