"""Train on a real selected failure only when an alternative is certified better.

The certificate covers the fixed score decomposition under unknown EC in [0,1];
the five-gate labels are single-frame and do not certify closed-loop safety.
"""
import torch
from torch.nn import functional as F

def selected_certified_safe_rank_loss(scores, truth, components, temperature=.05):
    if scores.ndim!=2 or truth.shape!=scores.shape or components.shape!=(*scores.shape,8):
        raise ValueError('expected scores/truth [B,K], components [B,K,8]')
    if temperature<=0:raise ValueError('temperature must be positive')
    q=truth.float().detach()
    c=components.float().detach()
    s=scores.float()
    batch=torch.arange(s.shape[0],device=s.device)
    chosen=s.detach().argmax(-1)
    safe=(c[...,(0,1,2,3,5)]>=.999).all(-1)
    chosen_safe=safe[batch,chosen]
    safety_chosen=c[batch,chosen,:4].prod(-1)
    better=(14*(q-q[batch,chosen,None])>2*safety_chosen[:,None]+1e-5)
    eligible=safe & (q>=.8) & better & (~chosen_safe[:,None])
    informative=eligible.any(-1)
    target=q.masked_fill(~eligible,float('-inf')).argmax(-1)
    penalty=F.softplus((s[batch,chosen]-s[batch,target])/temperature)
    # Average per scene, retaining zero contributions where no real
    # certificate is available; no unlabelled candidate becomes a negative.
    return (penalty*informative.float()).mean(), informative.float().mean()
