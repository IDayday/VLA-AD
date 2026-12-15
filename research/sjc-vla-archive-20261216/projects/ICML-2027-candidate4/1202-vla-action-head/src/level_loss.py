"""Pointwise and cost-sensitive metric objectives for a single continuous action."""
import math
import torch
from torch.nn import functional as F
from direct_actor import coordinates


def margin_loss(signed_error,margin):
    # At zero the value is one. Whenever the nearest lower-return action is preferred, the loss is >=1.
    return F.softplus(signed_error/margin)/math.log(2.)


def level_objective(plan,actions,utility,mode,margin=.25,top_band=.10,sort_index=None):
    p=coordinates(plan);bank=coordinates(actions);q=utility.float()
    distances=.5*(p[:,None]-bank).square().sum(-1)
    batch=torch.arange(len(plan),device=plan.device)
    best=q.amax(1);floor=q.amin(1);span=best-floor
    closest=distances.argmin(1);nearest_reward=q[batch,closest]
    regret=best-nearest_reward
    if mode=='soft_reward':
        loss=best-(q*(-distances/margin).softmax(1)).sum(1)
        return loss.mean(),regret.mean()
    if mode=='centroid' or mode=='medoid':
        high=(q>=best[:,None]-top_band)
        center=(bank*high[:,:,None]).sum(1)/high.sum(1,keepdim=True)
        if mode=='medoid':
            idx=(bank-center[:,None]).square().sum(-1).masked_fill(~high,torch.inf).argmin(1)
            center=bank[batch,idx]
        loss=F.smooth_l1_loss(p,center,reduction='none',beta=.10).sum(-1)/math.sqrt(p.shape[-1])
        return loss.mean(),regret.mean()
    if mode=='structured':
        # Latent positive among tied winners, loss-augmented worst negative. Same set of observed utilities.
        positive=distances.masked_fill(q<best[:,None]-1.e-6,torch.inf).amin(1)
        loss=(best[:,None]-q+(positive[:,None]-distances)/margin).amax(1).clamp_min(0)
        return loss.mean(),regret.mean()
    if mode in ('hard_hinge','hard_regression','top_pairs'):
        # Individual hard pair selection in the same action menu: largest gap relative to physical separation.
        i,j=torch.triu_indices(q.shape[1],q.shape[1],1,device=q.device)
        diff=q[:,i]-q[:,j]
        geom=(bank[:,i]-bank[:,j]).norm(dim=-1).clamp_min(.03)
        weights=diff.abs()/(geom+.22)
        if mode=='top_pairs':weights=weights.masked_fill(torch.maximum(q[:,i],q[:,j])<best[:,None]-.05,-1)
        chosen=weights.topk(min(16,len(i)),dim=1).indices
        left=i[chosen];right=j[chosen];delta=diff.gather(1,chosen)
        signed=(distances.gather(1,left)-distances.gather(1,right))/geom.gather(1,chosen)
        if mode=='hard_regression':
            loss=F.smooth_l1_loss(-signed,.75*delta,beta=.25,reduction='none')+.25*F.binary_cross_entropy_with_logits(-signed/(.75*.15),(delta/.15).sigmoid(),reduction='none')
        else:loss=delta.abs()*margin_loss(delta.sign()*signed,margin)
        return loss.mean(),regret.mean()
    if mode not in ('levels','rank_levels','single_level','winner_level','all_high','soft_set','witness_hinge'):
        raise ValueError(f'Unknown policy objective {mode}')
    if mode=='witness_hinge':
        # Use disjoint original IDs via the caller's split. This optional control is handled separately.
        raise ValueError('Use witness_objective with explicitly disjoint IDs')
    # Ascending utility. Each nonzero jump separates a nonempty lower and upper set.
    sort_index=q.argsort(1) if sort_index is None else sort_index
    ordered=q.gather(1,sort_index);dist=distances.gather(1,sort_index)
    low_dist,low_idx=torch.cummin(dist,dim=1)
    rev_dist,rev_idx=torch.cummin(dist.flip(1),dim=1)
    high_dist=rev_dist.flip(1);high_idx=(q.shape[1]-1-rev_idx).flip(1)
    neg=sort_index.gather(1,low_idx[:,:-1]);pos=sort_index.gather(1,high_idx[:,1:])
    length=(bank[batch[:,None],pos]-bank[batch[:,None],neg]).norm(dim=-1).clamp_min(.05)
    errors=(high_dist[:,1:]-low_dist[:,:-1])/length
    jumps=ordered[:,1:]-ordered[:,:-1]
    if mode=='soft_set':
        logits=-dist/margin
        log_all=torch.logsumexp(logits,1,keepdim=True)
        log_positive=torch.logcumsumexp(logits.flip(1),dim=1).flip(1)[:,1:]
        loss=(jumps*(log_all-log_positive)).sum(1)
    elif mode=='levels':
        loss=(jumps*margin_loss(errors,margin)).sum(1)
    elif mode=='rank_levels':
        nonzero=(jumps>0).float();weights=nonzero/nonzero.sum(1,keepdim=True).clamp_min(1)
        loss=span*(weights*margin_loss(errors,margin)).sum(1)
    elif mode=='all_high':
        # Conjunctive rather than disjunctive interpretation: the farthest high must beat the nearest low.
        worst,rev_id=torch.cummax(dist.flip(1),dim=1);worst=worst.flip(1)[:,1:];far_idx=(q.shape[1]-1-rev_id).flip(1)[:,1:];far=sort_index.gather(1,far_idx)
        far_length=(bank[batch[:,None],far]-bank[batch[:,None],neg]).norm(dim=-1).clamp_min(.05)
        loss=(jumps*margin_loss((worst-low_dist[:,:-1])/far_length,margin)).sum(1)
    else:
        cutoff=best-(top_band if mode=='single_level' else 1.e-6)
        # Select the unique adjacent reward jump just below the cutoff.
        crossing=(ordered[:,:-1]<cutoff[:,None]) & (ordered[:,1:]>=cutoff[:,None]);loss=span*(crossing*margin_loss(errors,margin)).sum(1)
    return loss.mean(),regret.mean()


def witness_objective(plan,actions,utility,ids,margin=.25,criterion='supported'):
    # Fixed hash classes keep repeated occurrences of the same physical ID on exactly one side of the split.
    candidates=coordinates(actions);p=coordinates(plan);q=utility.float();B,K=q.shape
    pair_ids=torch.triu_indices(K,K,1,device=q.device);i,j=pair_ids
    query=(ids%3!=0);witness=~query
    # Bound memory by taking the 32 highest-gap nonduplicate pairs before calculating witness margins.
    gap=q[:,i]-q[:,j];valid=query[:,i]&query[:,j]&(ids[:,i]!=ids[:,j]);length=(candidates[:,i]-candidates[:,j]).norm(dim=-1).clamp_min(.05)
    scored=(gap.abs()/(length+.22)).masked_fill(~valid,-1);chosen=scored.topk(min(40,len(i)),1).indices
    l=i[chosen];r=j[chosen];row=torch.arange(B,device=q.device)[:,None];sign=gap.gather(1,chosen).sign()
    n=(candidates[row,l]-candidates[row,r])*sign[:,:,None];n=n/n.norm(dim=-1,keepdim=True).clamp_min(.05);mid=.5*(candidates[row,l]+candidates[row,r]);offset=(n*mid).sum(-1)
    observed=q
    if criterion=='shuffled':
        pos=torch.arange(K,device=q.device)[None].expand(B,-1)
        within=witness.long().cumsum(1)-1
        size=witness.sum(1,keepdim=True).clamp_min(1)
        packed=torch.where(witness,pos,K+pos).argsort(1)
        destination=packed.gather(1,(within+size//2)%size)
        observed=torch.where(witness,q.gather(1,destination),q)
    high=observed>=observed.masked_fill(~witness,-1).amax(1,keepdim=True)-.05
    low=observed<=observed.masked_fill(~witness,-1).amax(1,keepdim=True)-.20
    high &= witness;low &= witness
    side=(n@candidates.transpose(-2,-1)>offset[:,:,None]).float()
    power=(side*high[:,None]).sum(-1)/high.sum(-1,keepdim=True).clamp_min(1)-(side*low[:,None]).sum(-1)/low.sum(-1,keepdim=True).clamp_min(1)
    keep=power.topk(min(8,power.shape[1]),dim=1).indices
    raw=margin_loss(offset-(n*p[:,None]).sum(-1),margin)*gap.abs().gather(1,chosen)
    return raw.gather(1,keep).mean()
