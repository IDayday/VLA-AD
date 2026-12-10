"""Supervise native component changes for geometrically matched action pairs."""
import torch
from torch.nn import functional as F

def paired_component_delta_loss(real_logits,recovery_logits,real_truth,recovery_truth,match_indices,match_mask):
    if real_logits.ndim!=3 or real_logits.shape[-1]!=8 or real_logits.shape!=recovery_logits.shape or real_truth.shape!=real_logits.shape or recovery_truth.shape!=real_logits.shape:
        raise ValueError('invalid component tensor shape')
    if match_indices.shape!=real_logits.shape[:2] or match_mask.shape!=match_indices.shape:raise ValueError('invalid match shape')
    idx=match_indices.long()
    if bool((idx<0).any()) or bool((idx>=real_logits.shape[1]).any()):raise ValueError('invalid index')
    ridx=idx.unsqueeze(-1).expand_as(real_logits);pred_r=real_logits.float().sigmoid().gather(1,ridx);pred_s=recovery_logits.float().sigmoid()
    target_r=real_truth.float().gather(1,ridx);target_s=recovery_truth.float()
    if not all(bool(torch.isfinite(x).all()) for x in (pred_r,pred_s,target_r,target_s)):raise ValueError('nonfinite data')
    delta=target_s-target_r
    # Upweight informative differences without treating missing/unequal labels as invariant.
    weight=(1.+2.*(delta.abs()>.1).float())*match_mask.unsqueeze(-1).float()
    elem=F.smooth_l1_loss(pred_s-pred_r,delta,reduction='none')
    numerator=(elem*weight).sum((1,2));denom=weight.sum((1,2));valid=denom>0
    return (numerator/denom.clamp_min(1)*valid).sum()/valid.float().sum().clamp_min(1),valid.float().mean()
