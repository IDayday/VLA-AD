"""Matched joint routing and execution updates. No simulator imports or data dependencies."""
import math
import torch
import credit28


class History:
    """A scalar control-variate weight for the NEXT step only. Never uses today's score to set today's weight."""
    def __init__(self,decay=.95):
        if not 0 <= decay < 1:
            raise ValueError("invalid decay")
        self.decay = decay
        self.num = self.den = 0.

    def value(self):
        return min(1.,max(0.,self.num/self.den)) if self.den>1.e-20 else .5

    def update(self,stats):
        n,d = list(map(float,stats))
        if not math.isfinite(n) or not math.isfinite(d) or d < 0:
            raise ValueError("invalid past moments")
        self.num = self.decay*self.num + (1-self.decay)*n
        self.den = self.decay*self.den + (1-self.decay)*d


def projected(a,b,probe):
    """Two backward probes on a fixed parameter block. Keep tape for actual update."""
    if not probe:
        raise ValueError("empty trainable final layer")
    x,y = [torch.autograd.grad(t,probe,retain_graph=True) for t in (a,b)]
    g = torch.cat([s.reshape(-1) for s in x]).float()
    d = torch.cat([s.reshape(-1) for s in y]).float()-g
    return torch.stack([-torch.dot(g,d),torch.dot(d,d)]).detach()


def draws(logits,keys,arm):
    """A fresh request stream and 16 independent noise tapes per scene."""
    if len(logits)!=len(keys) or logits.shape!=(len(keys),8):
        raise ValueError("scene alignment")
    if arm not in ("iid","global","local","blend","fixed","native"):
        raise ValueError("unknown arm")
    eps,z = [],[]
    for p,seed in zip(logits.detach(),keys):
        rng = torch.Generator(device=p.device).manual_seed(int(seed))
        noise = torch.randn(17,6,8,3,device=p.device,generator=rng)
        if arm=="iid":
            r = torch.multinomial(p.softmax(-1),16,replacement=True,generator=rng)
        elif arm in ("fixed","native"):
            r = p.argmax().expand(16)
        else:
            r = torch.arange(8,device=p.device).repeat_interleave(2)
        eps.append(noise)
        z.append(r)
    return torch.stack(z),torch.stack(eps)


def loss(arm,logits,prior,z,terms,rewards,alpha,probe=()):
    """Rewards are online V1 outcomes. KL evaluated on visited states is a regularizer.
    1/120 is an explicit *post-estimator* actor step scale, not a likelihood replacement.
    Route and execution blocks are disjoint. Clip them separately outside this function.
    """
    lp,k = terms["logp"],terms["kl"]
    b = len(logits)
    if any(t.shape!=(b,16) for t in (lp,k,rewards,z)) or prior.shape!=logits.shape:
        raise ValueError("need two requests per class or 16 independent draws")
    if rewards.requires_grad or not ((rewards>=0)&(rewards<=1.00001)).all().item():
        raise ValueError("expected external normalized V1 PDMS")
    zeros = lp.new_zeros(2)
    p = logits.softmax(-1)
    route_kl = (p*(logits.log_softmax(-1)-prior.detach().log_softmax(-1))).sum(-1).mean()
    if arm=="iid":
        out = credit28.iid(logits,z,lp,rewards)
        kl = k.mean()
    elif arm=="fixed":
        if not torch.equal(z,logits.argmax(1,keepdim=True).expand_as(z)):
            raise ValueError("fixed means one greedy request per scene")
        adv = rewards-(rewards.sum(1,keepdim=True)-rewards)/15
        out = dict(execution_loss=-(adv*lp).mean(),route_loss=lp.new_zeros(()),
                   expected=rewards.mean(),advantage=adv)
        kl = k.mean()
        route_kl = route_kl.detach()*0
    elif arm in ("global","local","blend"):
        if not torch.equal(z,torch.arange(8,device=z.device).repeat_interleave(2).expand_as(z)):
            raise ValueError("allocated class order")
        weight = {"global":0., "local":1., "blend":alpha}[arm]
        def branch(w):
            return credit28.stratified(logits,lp.reshape(b,8,2),rewards.reshape(b,8,2),within=w)
        out = branch(weight)
        kl = (p.detach()*k.reshape(b,8,2).mean(2)).sum(1).mean()
        if arm=="blend":
            zeros = projected(branch(0.)["execution_loss"],branch(1.)["execution_loss"],probe)
    else:
        raise ValueError("unknown matched estimator")
    # No replay updates, group std, learned noise scale, PPO ratios or reference BC in matched arms.
    route = out["route_loss"] + .02*route_kl
    actor = out["execution_loss"]/120. + .02*kl
    return dict(loss=actor+route,kl=kl,route_kl=route_kl,expected=out["expected"],
                advantage=out["advantage"].reshape(b,16),moments=zeros,
                actor=actor,route=route)


def rate(step,total,high=1.e-4,low=1.e-5):
    if not 0<=step<total or total<2:
        raise ValueError("bad schedule")
    return low+(high-low)*.5*(1+math.cos(math.pi*step/(total-1)))
