"""Finite-bank, return-sensitive objectives for a directly executable continuous policy."""
import math
import torch
from torch.nn import functional as F

from direct_actor import coordinates

def log_margin(error, temperature):
    return F.softplus(error/temperature)/math.log(2.)

class ProbeGeometry:
    def __init__(self, poses):
        self.a = coordinates(poses).float()
        self.squared = self.a.square().sum(-1)
        self.separation = torch.cdist(self.a,self.a).clamp_min(.05)

    def distances(self, plan):
        p = coordinates(plan)
        return .5*(p.square().sum(-1,keepdim=True)+self.squared[None])-p@self.a.T

    def objective(self,plan,q,order,mode,temperature=.25,top_band=.1,robust_radius=0.):
        d = self.distances(plan)
        row=torch.arange(len(q),device=q.device)
        nearest=d.argmin(1)
        best=q.max(1).values
        regret=best-q[row,nearest]
        zero=regret.mean()*0
        if mode=='distill':
            return d[:,0].mean()*0,regret.mean(),zero
        if mode=='soft_reward':
            loss=best-((-d/temperature).softmax(1)*q).sum(1)
            return loss.mean(),regret.mean(),zero
        if mode=='structured':
            high=d.masked_fill(q<best[:,None]-1e-6,torch.inf).amin(1)
            cost=(best[:,None]-q+(high[:,None]-d)/temperature).amax(1).clamp_min(0)
            return cost.mean(),regret.mean(),zero
        if mode in ('winner','closest_high','center'):
            high=q>=best[:,None]-(1e-6 if mode=='winner' else top_band)
            if mode=='center':
                targets=high.float()@self.a/high.sum(1,keepdim=True).clamp_min(1)
            else:
                selected=d.masked_fill(~high,torch.inf).argmin(1)
                targets=self.a[selected]
            loss=F.smooth_l1_loss(coordinates(plan),targets,beta=.1,reduction="none").sum(1)/math.sqrt(targets.shape[-1])
            return loss.mean(),regret.mean(),zero
        sorted_id=order.long()
        y=q.gather(1,sorted_id)
        jumps=y[:,1:]-y[:,:-1]
        if mode=='soft_set':
            scale=-d.gather(1,sorted_id)/temperature
            logp=torch.logcumsumexp(scale.flip(1),1).flip(1)
            cost=(jumps*(logp[:,:1]-logp[:,1:])).sum(1)
            return cost.mean(),regret.mean(),zero
        # Only the winning indices determine subgradients of each within-class nearest distance.
        with torch.no_grad():
            ordered=d.detach().gather(1,sorted_id)
            low_index=ordered.cummin(1).indices[:,:-1]
            rev_index=ordered.flip(1).cummin(1).indices.flip(1)[:,1:]
            lo=sorted_id.gather(1,low_index)
            hi=sorted_id.gather(1,q.shape[1]-1-rev_index)
        dhi=d.gather(1,hi);dlo=d.gather(1,lo)
        if mode in ('levels','single','rank_levels'):
            length=self.separation[hi,lo]
            errors=(dhi-dlo)/length
        elif mode=='ball':
            # Difference of ordinary distances / 2 gives a lower bound on the class-preserving ball size
            # when the nearest is high. Positive target radius deliberately penalizes uncertain boundaries.
            # An epsilon prevents the derivative of square root at an exactly matching geometric site.
            errors=.5*((2*dhi).clamp_min(1.e-8).sqrt()-(2*dlo).clamp_min(1.e-8).sqrt())+robust_radius
        else:raise ValueError(mode)
        span=best-y[:,0]
        if mode=='single':
            inside=(y[:,:-1]<best[:,None]-top_band)&(y[:,1:]>=best[:,None]-top_band)
            weights=span[:,None]*inside
        elif mode=='rank_levels':
            weight=(jumps>0).float()
            weights=span[:,None]*weight/weight.sum(1,keepdim=True).clamp_min(1)
        else:weights=jumps
        loss=(weights*log_margin(errors,temperature)).sum(1)
        hard=(jumps*(dhi>dlo)).sum(1)
        return loss.mean(),regret.mean(),(hard-regret).abs().mean()
