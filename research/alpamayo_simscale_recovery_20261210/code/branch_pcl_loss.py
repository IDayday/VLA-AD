"""Expected paired PCL teacher reward for a fixed, offline branch model.

The teacher reward includes privileged future information and is used only
for an explicitly disclosed NavHard-source training diagnostic.
"""
import torch
from torch.nn import functional as F

def expected_branch_pcl_loss(now_scores,prev_scores,reward,reference_now,reference_prev,temperature=.05):
    if now_scores.ndim!=2 or prev_scores.shape!=now_scores.shape or reward.shape!=(now_scores.shape[0],now_scores.shape[1],now_scores.shape[1]):
        raise ValueError('expected paired scores [B,K] and rewards [B,K,K]')
    if reference_now.shape!=now_scores.shape or reference_prev.shape!=now_scores.shape or temperature<=0:raise ValueError('invalid reference or temperature')
    target=reward.float().detach()
    if not torch.isfinite(target).all() or (target<0).any() or (target>1.00001).any():raise ValueError('invalid offline branch reward')
    p=F.softmax(now_scores.float()/temperature,dim=-1);q=F.softmax(prev_scores.float()/temperature,dim=-1)
    expected=(p[:,:,None]*q[:,None,:]*target).sum(dim=(-1,-2))
    gap=(target.amax(dim=(-1,-2))-expected).mean()
    keep=.5*(F.mse_loss(now_scores.float(),reference_now.float().detach())+F.mse_loss(prev_scores.float(),reference_prev.float().detach()))
    return gap,keep,expected.mean().detach()
