"""Native-label-supervised score changes across real/recovery pairs."""
import torch
from torch.nn import functional as F

def paired_quality_delta_loss(real_logits,recovery_logits,real_truth,recovery_truth,match_indices,match_mask):
    """Compare score differences using independently measured candidate labels.

    Geometry supplies matching and mask only; it does not assume score equality.
    Averaging each informative scene separately avoids overweighting dense matches.
    """
    if real_logits.ndim!=2 or real_logits.shape!=recovery_logits.shape or real_logits.shape!=real_truth.shape or real_logits.shape!=recovery_truth.shape or match_indices.shape!=recovery_logits.shape or match_mask.shape!=recovery_logits.shape:
        raise ValueError('paired candidate tensor shapes differ')
    idx=match_indices.long()
    if bool((idx<0).any()) or bool((idx>=real_logits.shape[-1]).any()):raise ValueError('invalid matched candidate index')
    mask=match_mask.bool();r=real_logits.float().sigmoid().gather(1,idx);s=recovery_logits.float().sigmoid();target_r=real_truth.float().gather(1,idx);target_s=recovery_truth.float()
    if not all(torch.isfinite(x).all() for x in (r,s,target_r,target_s)):raise ValueError('nonfinite prediction or target')
    err=F.smooth_l1_loss(s-r,target_s-target_r,reduction='none');count=mask.sum(1);valid=count>0
    means=(err*mask.float()).sum(1)/count.clamp_min(1)
    return (means*valid.float()).sum()/valid.float().sum().clamp_min(1),valid.float().mean()
