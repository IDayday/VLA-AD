"""Re-evaluate realized trajectories. Inputs never include simulator outputs."""
import torch
from torch import nn
from torch.nn import functional as F
from heads import check, outputs

ARMS = ("plain", "flat", "pair", "intent", "id", "sham")
READOUTS = ("free", "leaders")


def leaders(base):
    return base.reshape(-1,8,2).argmax(2)+2*torch.arange(8,device=base.device)


def select_scores(out,mode):
    """Keep all 16, or keep exactly the frozen local winner per request."""
    check(mode in READOUTS,"readout")
    score = out["score"]
    if mode=="free":
        return score
    idx = leaders(out["base"])
    return torch.full_like(score,-1.).scatter(1,idx,score.gather(1,idx))


@torch.no_grad()
def prior(net,tokens,state,plans):
    # Frozen 23 pool scorer, with the actual full-set context, in FP32.
    check(not net.training,"prior must be frozen and in eval mode")
    ctx = net.encode(tokens,state)
    parts = net.score(ctx,plans)
    return outputs(parts)["formula"],parts[...,1:].sigmoid()


class Judge(nn.Module):
    """Each candidate reads the whole scene at four temporal segments."""
    def __init__(self,arm,width=128,channels=1536,drop=.1):
        super().__init__()
        check(arm in ARMS and width%4==0,"arm/width")
        self.arm = arm
        d = width
        self.memory = nn.Sequential(nn.LayerNorm(channels),nn.Linear(channels,d))
        self.ego = nn.Sequential(nn.Linear(24,d),nn.LayerNorm(d))
        self.kin = nn.Sequential(nn.Linear(12,d),nn.GELU(),nn.Linear(d,d))
        self.time = nn.Embedding(4,d)
        self.request = nn.Embedding(8,d)
        self.evidence = nn.Linear(7,d)
        self.read = nn.MultiheadAttention(d,4,dropout=drop,batch_first=True)
        self.segment = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,1))
        self.pair = nn.Sequential(nn.Linear(3*d,d),nn.GELU(),nn.Linear(d,d))
        self.layers = nn.ModuleList(nn.TransformerEncoderLayer(d,4,d*3,drop,
                                   activation="gelu",batch_first=True,norm_first=True) for _ in range(2))
        self.out = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),nn.GELU(),nn.Linear(d,6))
        # Exactly recover the original score ordering at initialization.
        with torch.no_grad():
            self.out[-1].weight[0].zero_()
            self.out[-1].bias[0].zero_()

    def forward(self,tokens,state,plans,base,parts):
        b = len(plans)
        check(plans.shape==(b,16,8,3) and state.shape==(b,24) and base.shape==(b,16)
              and parts.shape==(b,16,6),"8 requested classes, each in two adjacent slots")
        xy = plans.detach()[...,:2].float()
        angle = plans.detach()[...,2:3].float()
        delta = xy-torch.cat((torch.zeros_like(xy[:,:,:1]),xy[:,:,:-1]),dim=2)
        track = torch.cat([xy/30.,delta/5.,angle.sin(),angle.cos()],-1)
        x = self.kin(track.reshape(b,16,4,12))+self.time.weight
        query = self.ego(state.float())[:,None]+self.evidence(torch.cat([base[...,None],parts],-1))
        if self.arm in ("id","intent"):
            query = query+self.request.weight.repeat_interleave(2,0)
        x = x+query[:,:,None]
        mem = self.memory(tokens.float())
        attn = self.read(x.reshape(b,64,-1),mem,mem,need_weights=False)[0]
        h = x+attn.reshape(b,16,4,-1)
        h = (self.segment(h).softmax(2)*h).sum(2)
        if self.arm in ("pair","intent"):
            peer = h.reshape(b,8,2,-1).flip(2).reshape_as(h)
        elif self.arm=="sham":
            # Pair z with (z+4) mod 8, same draw index. Keep true labels and losses.
            peer = h.roll(8,dims=1)
        else:
            # Matched capacity without access to a designated partner.
            peer = h.mean(1,keepdim=True).expand_as(h)
        x = h+self.pair(torch.cat([h,peer,h-peer],-1))
        for layer in self.layers:
            x = layer(x)
        prediction = self.out(x).float()
        logit = base.clamp(1e-6,1-1e-6).logit()+prediction[...,0]
        return dict(logit=logit,score=logit.sigmoid(),base=base,aux=prediction[...,1:])


def objective(out,y,w,arm):
    """Per-frame loss. Q winners are selected BEFORE reading outcomes."""
    check(y.shape==(len(w),16,9) and w.ndim==1,"training table")
    y = y.float()
    s = y[...,0].clamp(0,1)
    n,d,p,t = y[...,1:5].unbind(-1)
    z = torch.arange(8,device=w.device).repeat_interleave(2)
    f = y[...,7]
    aux = torch.stack([n*d,p,t,f,f*(y[...,8]==z)],-1).clamp(0,1)
    term = F.binary_cross_entropy_with_logits(out["logit"],s,reduction="none")
    loss = dict(all_S=term.mean(1),
                outcomes=.5*F.binary_cross_entropy_with_logits(out["aux"],aux,reduction="none").mean((1,2)))
    if arm!="plain":
        # Refit value and between-class differences of the members actually delivered
        # by the fixed local policy. The true best member is not used as the target.
        idx = leaders(out["base"])
        loss["winner_S"] = .5*term.gather(1,idx).mean(1)
        err = (out["score"]-s).gather(1,idx)
        gap = err[:,:,None]-err[:,None,:]
        top = out["base"].argmax(1)//2
        a = F.one_hot(top,8).float()
        weight = (1+3*(a[:,:,None]+a[:,None,:]))*(1-torch.eye(8,device=w.device))
        loss["gaps"] = (weight*gap.square()).sum((1,2))/weight.sum((1,2))
    return {k:(v*w).mean() for k,v in loss.items()}
