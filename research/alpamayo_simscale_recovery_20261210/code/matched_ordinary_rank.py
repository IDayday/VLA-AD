"""Equal-count, same-loser comparator with near-boundary uncertified pairs."""
import torch
from torch.nn import functional as F
from certified_partial_rank import certified_preference_mask

def matched_ordinary_mask(single_truth,components,eps=1e-5):
    q=single_truth.float().detach();delta=q.unsqueeze(-1)-q.unsqueeze(-2)
    cert=certified_preference_mask(q,components,eps=eps)
    uncertain=(delta>eps)&~cert
    # For each scene/loser, replace the closest certified positives to the
    # boundary with the closest uncertified positives; keep pair counts and
    # loser safety/type exactly fixed. No synthetic trajectories are made.
    nc=cert.sum(dim=1,keepdim=True);nu=uncertain.sum(dim=1,keepdim=True);n=torch.minimum(nc,nu)
    large=torch.full_like(delta,float('inf'))
    cert_rank=torch.argsort(torch.argsort(torch.where(cert,delta,large),dim=1),dim=1)
    uncertain_rank=torch.argsort(torch.argsort(torch.where(uncertain,-delta,large),dim=1),dim=1)
    result=(cert&(cert_rank>=n))|(uncertain&(uncertain_rank<n))
    return result,cert,uncertain

def matched_ordinary_rank_loss(deployed_scores,single_truth,components,temperature=.05):
    mask,_,_=matched_ordinary_mask(single_truth,components)
    scores=deployed_scores.float();gap=scores.unsqueeze(-1)-scores.unsqueeze(-2)
    count=mask.sum(dim=(-1,-2));per=(F.softplus(-gap/temperature)*mask).sum(dim=(-1,-2))/count.clamp_min(1)
    eligible=count>0
    return (per*eligible).sum()/eligible.sum().clamp_min(1)
