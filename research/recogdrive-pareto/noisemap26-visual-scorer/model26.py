"""A single K16 scorer. No teacher logit, action-source class, slot ID or hard routing."""
import torch
from torch import nn
from heads import check, combine

ARMS = ("state", "vlm", "current", "history", "visual", "sides")
# Each contrast uses the same memory lengths, parameters and optimization budget.
# 'visual' reads the same history as 'history' with the VLM memory removed.


class Scorer26(nn.Module):
    def __init__(self, channels, views, width=256, drop=.1, hidden=1536):
        super().__init__()
        d = width
        check(views in (4,6) and d%4==0, "views/width")
        self.views = views
        self.language = nn.Sequential(nn.LayerNorm(hidden),nn.Linear(hidden,d))
        self.vision = nn.Sequential(nn.LayerNorm(channels),nn.Linear(channels,d))
        self.ego = nn.Sequential(nn.Linear(24,d),nn.LayerNorm(d))
        self.obs = nn.Sequential(nn.Linear(4,d),nn.GELU(),nn.Linear(d,d))
        self.xy = nn.Parameter(torch.randn(6,10,d)*.02)
        self.view = nn.Embedding(views,d)
        self.future = nn.Embedding(4,d)
        self.plan = nn.Sequential(nn.Linear(12,d),nn.GELU(),nn.Linear(d,d))
        self.global_query = nn.Linear(4*d,d)
        self.semantic = nn.ModuleList(nn.TransformerDecoderLayer(
            d,4,4*d,drop,batch_first=True,norm_first=True,activation="gelu") for _ in range(2))
        self.video = nn.TransformerEncoderLayer(d,4,2*d,drop,batch_first=True,
                                                norm_first=True,activation="gelu")
        self.spatial = nn.MultiheadAttention(d,4,dropout=drop,batch_first=True)
        self.fuse = nn.Sequential(nn.LayerNorm(3*d),nn.Linear(3*d,d),nn.GELU(),nn.Linear(d,d))
        self.interact = nn.ModuleList(nn.TransformerEncoderLayer(
            d,4,4*d,drop,batch_first=True,norm_first=True,activation="gelu") for _ in range(2))
        self.when = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,6))
        self.heads = nn.ModuleList(nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d),
                                    nn.GELU(),nn.Linear(d,1)) for _ in range(6))

    def forward(self,tokens,state,plans,patch,pose,arm,valid=None):
        b,k = plans.shape[:2]
        check(arm in ARMS and k==16 and plans.shape==(b,k,8,3) and state.shape==(b,24)
              and patch.shape[:4]==(b,self.views,6,10) and pose.shape==(b,self.views,4),
              "K16 and 4/6-view layout")
        check(arm!="sides" or self.views==6, "need side cameras")
        mask = None
        if arm in ("state","visual"):
            # No leakage of prompt length via token mask. The memory remains constant.
            tokens = torch.zeros_like(tokens)
        elif valid is not None:
            check(valid.dtype==torch.bool and valid.shape==tokens.shape[:2] and
                  valid.any(1).all().item(),"valid token mask")
            mask = ~valid
        mem = self.language(tokens.float())
        # All arms get the same pose/time tags, even when replacing history by
        # current-frame copies. These are ego poses, not object motion or optical flow.
        if arm in ("state","vlm"):
            patch = torch.zeros_like(patch)
        elif arm=="current":
            patch = patch[:,3:4].expand_as(patch)
        elif arm!="sides" and self.views==6:
            patch = torch.cat([patch[:,:4],patch[:,3:4].expand_as(patch[:,4:])],1)
        views = self.vision(patch.float()) + self.xy
        tags = self.view.weight + self.obs(pose.float())
        vision = self.video((views + tags[:,:,None,None]).flatten(1,3))

        # Two poses per forward second. No sample-order embedding.
        xy = plans.detach()[...,:2].float()
        h = plans.detach()[...,2:].float()
        delta = xy-torch.cat([torch.zeros_like(xy[:,:,:1]),xy[:,:,:-1]],2)
        track = torch.cat([xy/30.,delta/5.,h.sin(),h.cos()],-1)
        pieces = self.plan(track.reshape(b,k,4,12))+self.future.weight
        glob = self.global_query(pieces.flatten(2))+self.ego(state.float())[:,None]
        for layer in self.semantic:
            glob = layer(glob,mem,memory_key_padding_mask=mask)
        x = glob[:,:,None]+pieces
        local = self.spatial(x.flatten(1,2),vision,vision,need_weights=False)[0].reshape_as(x)
        fused = x + self.fuse(torch.cat([x,local,local*x],-1))
        ctx = fused.mean(2)
        for block in self.interact:
            ctx = block(ctx)
        # Outcome-specific weights on forward segments, *not* observed event times.
        pool = torch.einsum("bktc,bktd->bkcd",self.when(fused).softmax(2),fused)
        return torch.cat([head(pool[:,:,j]+ctx) for j,head in enumerate(self.heads)],-1).float()

    @torch.no_grad()
    def choose(self,*args,**kwargs):
        check(not self.training,"eval required")
        prob = self(*args,**kwargs).sigmoid()
        scores = combine(prob)
        check(torch.isfinite(scores).all().item(),"nonfinite predictions")
        return scores.argmax(1),scores,prob
