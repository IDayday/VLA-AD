"""Select identical physical action probes across contexts and supervise one output per scene."""
import torch
from torch.nn import functional as F

from direct_actor import coordinates


def _gather(values, indices):
    return values.gather(-1, indices)


def edge_data(actions, utility, action_ids, count, method, generator):
    """Choose training edges. Each endpoint of an edge is a fixed physical command."""
    # actions [P,M,8,3], utility [P,2,M]. Upper-triangle comparisons are unordered.
    coord = coordinates(actions)
    n = coord.shape[1]
    a, b = torch.triu_indices(n, n, 1, device=coord.device)
    gaps = utility[:, :, a] - utility[:, :, b]
    peak = torch.maximum(utility[:, :, a], utility[:, :, b])
    arms = gaps.abs()
    physical_distance = (coord[:, a] - coord[:, b]).norm(dim=-1)
    valid = (action_ids[:, a] != action_ids[:, b]) & (physical_distance > .04)
    reversal = (gaps.prod(dim=1) < 0) & (arms.amin(1) >= .12)
    both = arms.amin(1) + .15 * (peak.amin(1) >= .6)
    # Deterministic geometry tie breaker does not affect the preference direction.
    locality = .025 / (.1 + physical_distance)
    take = min(count, len(a))
    selected = (both + 1.2 * reversal + locality).masked_fill(~valid, -10).topk(take, dim=1).indices
    if method == 'single_hard':
        # DA-WAM-style per-world hard alternatives, selected independently from the exact same action menu.
        reward = (arms/(.22+physical_distance[:, None])).masked_fill(~valid[:, None], -10)
        chosen = reward.topk(take, dim=2).indices
    else:
        if method == 'sham':
            # Nearest non-reversing contrasts match the four reward magnitudes, quality, and geometric separation.
            # Reuse is forbidden within a scene pair; residual imbalance is recorded in the training summaries.
            fields = torch.stack((arms[:,0]/.2,arms[:,1]/.2,peak[:,0]/.3,peak[:,1]/.3,
                                  torch.log(physical_distance+.1)/.65), -1)
            target = fields.gather(1, selected[:,:,None].expand(-1,-1,fields.shape[-1]))
            costs = torch.cdist(target,fields).masked_fill((~valid | reversal)[:,None], 1.e5)
            used = torch.zeros_like(valid)
            ids = []
            for j in range(take):
                best = costs[:,j].masked_fill(used, 1.e6).argmin(1,keepdim=True)
                used.scatter_(1,best,True)
                ids.append(best)
            selected = torch.cat(ids,dim=1)
        elif method == 'shared_hard':
            selected = (both + locality).masked_fill(~valid, -10).topk(take,dim=1).indices
        elif method == 'random':
            choices = torch.rand(valid.shape,device=actions.device,generator=generator)
            selected = choices.masked_fill(~valid,-10).topk(take,dim=1).indices
        elif method != 'reversal':
            raise ValueError(f'Unknown edge sampler {method}')
        chosen = selected[:,None].expand(-1,2,-1)
    arm = torch.arange(2, device=actions.device)[None,:,None]
    pair = torch.arange(len(actions),device=actions.device)[:,None,None]
    i, j = a[chosen], b[chosen]
    x,y = coord[pair,i], coord[pair,j]
    length = (x-y).norm(dim=-1).clamp_min(.1)
    direction = (x-y)/length[...,None]
    return dict(direction=direction, midpoint=(x+y)/2, gaps=gaps[pair,arm,chosen],
                reversal=reversal[pair,chosen], distance=length,quality=peak[pair,arm,chosen],
                valid=valid[pair,chosen])


def cross_validate_direction(actions, utility, ids, ridge=.15):
    """Estimate local linear reliability on other action IDs using only the training scene pair."""
    x=coordinates(actions).float()
    y=(utility[:,0]-utility[:,1]).float()
    even=(ids%2==0).float()
    def fit_score(train,test):
        nt=train.sum(1,keepdim=True).clamp_min(1)
        mean_x=(x*train[...,None]).sum(1)/nt
        mean_y=(y*train).sum(1,keepdim=True)/nt
        design=(x-mean_x[:,None])*train[...,None]
        target=(y-mean_y)*train
        lhs=design.transpose(1,2)@design
        lhs=lhs+ridge*torch.eye(lhs.shape[-1],device=lhs.device)
        rhs=design.transpose(1,2)@target[...,None]
        coef=torch.linalg.solve(lhs,rhs)
        prediction=((x-mean_x[:,None])@coef).squeeze(-1)
        nv=test.sum(1,keepdim=True).clamp_min(1)
        p=(prediction-(prediction*test).sum(1,keepdim=True)/nv)*test
        t=(y-(y*test).sum(1,keepdim=True)/nv)*test
        correlation=(p*t).sum(1)/(p.norm(dim=1)*t.norm(dim=1)).clamp_min(1e-5)
        return correlation.clamp(min=0).square()*(nt[:,0]>=5)*(nv[:,0]>=5)
    return .5*(fit_score(even,1-even)+fit_score(1-even,even))


def regression_terms(prediction, target, scale):
    soft_sign=F.binary_cross_entropy_with_logits(prediction/(scale*.15),(target/.15).sigmoid(),reduction='none')
    return F.smooth_l1_loss(prediction,scale*target,beta=.25,reduction='none')+.25*soft_sign


def preference_loss(plans, edges, mode, scale, extra_weight, reliability=None):
    actor=coordinates(plans)[:,:,None]
    gap=((actor-edges['midpoint'])*edges['direction']).sum(-1)
    target=edges['gaps']
    mask=edges['valid'].float()
    individual=regression_terms(gap,target,scale)
    within=(individual*mask).sum()/mask.sum().clamp_min(1)
    if mode=='within':return within
    if mode=='more_within':return (1+extra_weight)*within
    if mode=='hard_individual':
        top=individual.masked_fill(~edges['valid'],0).flatten(1).topk(max(1,individual.shape[2]//2),dim=1).values.mean()
        return within+extra_weight*top
    cross_mask=mask.amin(1)
    if mode=='joint':
        # The worse endpoint, measured on the same physical comparison. Opposite rankings require two correct decisions.
        term=individual.amax(1)
    elif mode in ('cross','reliable_cross','permuted_weight'):
        term=regression_terms(gap[:,0]-gap[:,1],target[:,0]-target[:,1],scale)
    elif mode=='reliable_within':
        term=individual.mean(1)
    else:raise ValueError(mode)
    if reliability is not None:
        weights=.1+reliability
        if mode=='permuted_weight':weights=weights.roll(1)
        cross_mask=cross_mask*weights[:,None]
    extra=(term*cross_mask).sum()/cross_mask.sum().clamp_min(1)
    return within+extra_weight*extra
