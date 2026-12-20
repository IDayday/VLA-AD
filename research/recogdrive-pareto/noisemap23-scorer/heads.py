"""Scorer trained on raw actions. The route can run before any action is decoded."""
import torch
import torch.nn as nn
import torch.nn.functional as F

# labels are float S,NC,DAC,EP,TTC,comfort,DDC. No tracked states or source IDs as features.
def check(ok,why):
    if not ok:
        raise ValueError(why)


def combine(parts):
    nc,dac,progress,ttc,comfort,_ = parts.unbind(-1)
    return nc*dac*(5*progress+5*ttc+2*comfort)/12


def weights_for_readout(raw, value, req, alpha):
    """Use a calibrated pre-generation estimate as a partial replacement for a class mean."""
    check(raw.shape==req.shape and value.shape==(len(req),8) and 0<=alpha<=1,"readout inputs")
    num = torch.zeros_like(value).scatter_add(1,req,torch.ones_like(raw))
    avg = torch.zeros_like(value).scatter_add(1,req,raw)/num.clamp_min(1)
    return raw+alpha*(value-avg).gather(1,req)


def outputs(logits):
    prob = logits.float().sigmoid()
    return {"score":prob[...,0],"formula":combine(prob[...,1:])}


def objective(logits,y,recipe):
    """Per scene. A separate head for the true score stays untrained in the GA control."""
    check(y.shape==logits.shape and logits.size(-1)==7,"labels")
    y = y.float()
    if recipe=="ga":
        y = y.clone()
        for j in (1,6):
            y[...,j] = torch.where(y[...,j]==.5,0.,y[...,j])
    term = F.binary_cross_entropy_with_logits(logits.float(),y.clamp(0,1),reduction="none")
    if recipe=="scalar":
        return term[...,0].mean(-1)
    if recipe=="chain":
        # Target NC, DAC weighted by NC, and utility components weighted by NC*DAC.
        # Do not divide by a mini-batch passing count. DDC stays an auxiliary label.
        n,d = y[...,1],y[...,2]
        g = n*d
        one = torch.ones_like(g)
        weights = torch.stack([one,n,g,g,g,one],dim=-1)
        return (weights*term[...,1:]).mean((-1,-2))
    check(recipe in ("ga","parts","both"),"loss")
    # Match the weight of Q relative to V across recipes. GA is a label-policy ablation.
    return (term if recipe=="both" else term[...,1:]).mean((-1,-2))


class Scorer(nn.Module):
    """All Q candidates share a scene but the pre-generation V decoder never sees Q."""
    def __init__(self,memory="full",width=256,layers=4,channels=1536,heads=4,drop=.1):
        super().__init__()
        check(memory in ("full","mean","state"),"memory")
        self.memory = memory
        self.project = nn.Sequential(nn.LayerNorm(channels),nn.Linear(channels,width))
        self.ego = nn.Sequential(nn.Linear(24,width),nn.LayerNorm(width))
        self.geometry = nn.Sequential(nn.Linear(24,4*width),nn.ReLU(),nn.Linear(4*width,width))
        self.intent = nn.Embedding(8,width)
        def decoder():
            # Initialize layers independently. No candidate slot embedding.
            return nn.ModuleList(nn.TransformerDecoderLayer(width,heads,width*4,drop,
                                 activation="gelu",batch_first=True,norm_first=True)
                                 for _ in range(layers))
        self.score_decoder = decoder()
        self.intent_decoder = decoder()
        def mlp():
            return nn.Sequential(nn.LayerNorm(width),nn.Linear(width,4*width),
                                 nn.ReLU(),nn.Linear(4*width,1))
        self.out = nn.ModuleList(mlp() for _ in range(7))
        self.value = mlp()

    def encode(self,tokens,state):
        check(state.shape==(len(tokens),24) and tokens.ndim==3,"observations")
        # Archived features include prompt text and possible padding. No inferred image grid.
        if self.memory=="mean":
            tokens = tokens.float().mean(1,keepdim=True)
        if self.memory=="state":
            tokens = torch.zeros_like(tokens[:,:1])
        return self.project(tokens.float()),self.ego(state.float())

    def route(self,context):
        mem,ego = context
        q = self.intent.weight[None]+ego[:,None]
        for layer in self.intent_decoder:
            q = layer(q,mem)
        return self.value(q).squeeze(-1).float()

    def score(self,context,plans):
        mem,ego = context
        check(plans.ndim==4 and plans.shape[2:]==(8,3) and len(plans)==len(mem),"raw actions")
        q = self.geometry(plans.detach().flatten(-2).float())
        for layer in self.score_decoder:
            q = layer(q,mem)
        return torch.cat([h(q+ego[:,None]) for h in self.out],-1).float()

    def forward(self,tokens,state,plans,bank=None,route=True):
        ctx = self.encode(tokens,state)
        # Separate candidate self-attention. No bank action can win a live selection.
        return (self.route(ctx) if route else None,self.score(ctx,plans),
                self.score(ctx,bank) if bank is not None else None)


def losses(model,batch,recipe):
    pretrain = "value" not in batch
    v,q,a = model(batch["tokens"],batch["state"],batch["plans"],batch.get("aux"),not pretrain)
    terms = dict(Q=objective(q,batch["label"],recipe))
    if not pretrain:
        # Raw mean over 3 keys is computed before this BCE, not a product of marginal predictions.
        terms["V"] = F.binary_cross_entropy_with_logits(v,batch["value"],reduction="none").mean(1)
    if a is not None:
        terms["bank"] = .5*objective(a,batch["aux_label"],recipe)
    return {name:(value*batch["weight"]).mean() for name,value in terms.items()}
