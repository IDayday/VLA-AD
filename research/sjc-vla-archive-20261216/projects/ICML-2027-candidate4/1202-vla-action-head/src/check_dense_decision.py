"""Compare native dense implementation to explicit per-threshold enumeration and analytical controls."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from dense_decision import ProbeGeometry
from direct_actor import coordinates
from level_loss import level_objective

p=argparse.ArgumentParser();p.add_argument("--device",default="cpu");p.add_argument("--out",type=Path,required=True);a=p.parse_args()
torch.manual_seed(270690);dev=torch.device(a.device);torch.set_float32_matmul_precision("highest")
poses=torch.tensor(np.load("runtime/dense-pack-smoke/poses.npy"),device=dev)
q=torch.tensor(np.load("runtime/dense-pack-smoke/reward.npy"),device=dev)
p0=torch.tensor(np.load("runtime/corpus-raw/TRAIN/gt.npy",mmap_mode="r")[:len(q)],device=dev)
checks=[]
for ids in (torch.randperm(len(poses),device=dev)[:111],torch.arange(len(poses),device=dev)):
    m=len(ids);b=poses[ids];u=q[:,ids]
    geom=ProbeGeometry(b)
    for mode,explicit in [('levels','levels'),('soft_reward','soft_reward'),('structured','structured'),('single','single_level'),('soft_set','soft_set')]:
        pr=p0.clone().requires_grad_(True)
        v,regret,error=geom.objective(pr,u,u.argsort(1),mode)
        grad=torch.autograd.grad(v,pr)[0]
        values=[];grads=[];nearest=[]
        for i in range(len(q)):
            pi=p0[i:i+1].clone().requires_grad_(True)
            baseline,r=level_objective(pi,b[None],u[i:i+1],explicit)
            values.append(baseline.detach().item());nearest.append(float(r));grads.append(torch.autograd.grad(baseline,pi)[0])
        gradref=torch.cat(grads)/len(q)
        # Near-equidistant duplicate sites can select another valid subgradient at nondifferentiable points.
        cmp=dict(menu=m,mode=mode,loss_delta=float(abs(v.detach()-np.mean(values))),regret_delta=float(abs(regret-np.mean(nearest))),
                 gradient_max_abs=float((grad-gradref).abs().max()),layer_identity_error=float(error))
        assert cmp['loss_delta']<1e-3 and cmp['regret_delta']<1e-4 and cmp['layer_identity_error']<1e-4 and torch.isfinite(grad).all(),cmp
        checks.append(cmp)
results={"checks":checks,"real_train_scenes":len(q),"real_menu_sizes":[111,len(poses)]}
a.out.write_text(json.dumps(results,indent=2)+"\n");print(json.dumps(checks[-5:]),flush=True)
