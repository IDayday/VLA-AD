"""Let a frozen candidate query the current VLM evidence when estimating its own native utility."""
import copy
import torch
from torch import nn
from torch.nn import functional as F

class TrajectoryValue(nn.Module):
    def __init__(self, kind, original, width=96):
        super().__init__()
        self.kind=kind
        self.value=copy.deepcopy(original).requires_grad_(True)
        if kind=='old':return
        self.scene=nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,width))
        self.last=nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,width))
        self.action=nn.Sequential(nn.LayerNorm(224),nn.Linear(224,width))
        self.position=nn.Parameter(torch.randn(1,132,width)*.01)
        self.attention=nn.MultiheadAttention(width,4,dropout=0.,batch_first=True)
        self.residual=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,192))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, candidate, spatial, query):
        hidden=self.value[:-1](candidate)
        if self.kind!='old':
            visual=self.scene(spatial.float())
            if self.kind=='global':visual=visual.mean(1,keepdim=True).expand_as(visual)
            key=visual+self.position
            ask=self.action(candidate)+self.last(query.float())[:,None]
            response,_=self.attention(ask,key,key,need_weights=False)
            hidden=hidden+self.residual(response)
        return self.value[-1](hidden).float()

def loss(logits,target):
    return .30*F.binary_cross_entropy_with_logits(logits,target)-.15*(F.softmax(target/.08,dim=1)*F.log_softmax(logits.sigmoid()/.08,dim=1)).sum(1).mean()
