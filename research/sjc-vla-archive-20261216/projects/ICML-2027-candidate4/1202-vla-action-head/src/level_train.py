"""Train an executable action directly using a finite-probe, deployment-relevant decision surrogate."""
import torch
from torch.nn import functional as F

from continuous_train import main
from direct_actor import trajectory_loss,coordinates
from level_loss import level_objective,witness_objective
from train_data import utilities


def step(model,critic,bank,batch,cfg,edge_rng):
    scenes,ids,labels=batch
    rows=scenes.flatten();n=len(rows);poses=bank.poses[ids]
    z,mask,aux,gt=bank.z[rows].float(),bank.mask[rows],bank.aux[rows],bank.gt[rows]
    _,latent,plan=model.observe(z,mask,aux)
    value,_,_=utilities(labels,bank.has_v1,cfg.v1_weight)
    acts=poses[:,None].expand(-1,2,-1,-1,-1).reshape(n,-1,8,3)
    value=value.reshape(n,-1)
    targets=labels.reshape(n,-1,14)
    distance=(coordinates(acts)-coordinates(gt)[:,None]).norm(dim=-1)
    top=(value-cfg.teacher_regularization*distance).argmax(1);idx=torch.arange(n,device=plan.device)
    teacher=acts[idx,top]
    cloning=trajectory_loss(plan,gt);distill=trajectory_loss(plan,teacher)
    target_loss=(1-cfg.teacher_weight)*cloning+cfg.teacher_weight*distill
    dense=F.binary_cross_entropy_with_logits(critic(latent,acts).float(),targets) if cfg.aux_weight else target_loss*0
    with torch.autocast(device_type=plan.device.type,enabled=False):
        if cfg.objective in ('witness','witness_sham'):
            action_ids=ids[:,None].expand(-1,2,-1).reshape(n,-1)
            pref=witness_objective(plan,acts,value,action_ids,cfg.margin,'shuffled' if cfg.objective=='witness_sham' else 'supported')
            nearest=(coordinates(acts)-coordinates(plan)[:,None]).norm(dim=-1).argmin(1)
            regret=(value.amax(1)-value[idx,nearest]).mean()
        elif cfg.objective=='distill':
            pref=distill*0;regret=distill*0
        else:
            pref,regret=level_objective(plan,acts,value,cfg.objective,cfg.margin,cfg.top_band)
    loss=target_loss+cfg.aux_weight*dense+cfg.pref_weight*pref
    return loss,dict(cloning=cloning,distill=distill,auxiliary=dense,preference=pref,nearest_probe_regret=regret)


if __name__=='__main__':main(step_function=step,extra_sources=('level_train.py','level_loss.py'))
