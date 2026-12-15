"""Declared random-init two-attention-block readout; zero auxiliary DiT calls."""
import hashlib
import torch
from torch import nn


class Model(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        from b8s2_model_v1 import ReadBlock
        self.cfg=cfg;self.calls=0
        self.bridge=nn.ModuleDict(dict(z=nn.Linear(384,256),delta=nn.Linear(384,256,bias=False),aux=nn.Sequential(nn.Linear(24,256),nn.GELU(),nn.Linear(256,256)),position=nn.Linear(5,256),blocks=nn.ModuleList([ReadBlock(),ReadBlock()]),norm=nn.LayerNorm(256),output=nn.Linear(256,3)))
        self.bridge['queries']=nn.Embedding(8,256)

    def set_calls(self,calls):
        # The shared training loop has a course argument. This readout has no
        # native denoising calls regardless of that argument, recorded as zero.
        self.calls=0

    def forward(self,e):
        z=e['z'];B,L,_=z.shape;K=e['delta'].shape[1];mask=e['mask'].float()
        t=torch.arange(L,device=z.device,dtype=z.dtype)
        pos=torch.stack([torch.sin(t*.01),torch.cos(t*.01),torch.sin(t*.001),torch.cos(t*.001)],-1)
        pos=torch.cat([pos[None].expand(B,-1,-1),mask[...,None]],-1)
        memory=self.bridge['z'](z)+self.bridge['position'](pos)
        shifts=self.bridge['z'](e['delta'])-self.bridge['z'].bias+self.bridge['delta'](e['delta'])
        memory=memory[:,None]+mask[:,None,:,None]*shifts[:,:,None]
        memory=memory.reshape(B*K,L,256)
        queries=self.bridge['queries'].weight[None,None]+self.bridge['aux'](e['aux'])[:,None,None]
        queries=queries.expand(-1,K,-1,-1).reshape(B*K,8,256)
        for block in self.bridge['blocks']:queries=block(queries,memory)
        normalized=self.bridge['output'](self.bridge['norm'](queries)).reshape(B,K,8,3)
        x=normalized.clamp(-1,1)
        trajectory=torch.cat([(x[...,0:1]+1)/2*66.74-1.57,(x[...,1:2]+1)/2*42.-19.68,(x[...,2:3]+1)/2*3.53-1.67],-1)
        return dict(endpoints=normalized[:,:,None],trajectory=trajectory)

    def frozen_hash(self):
        digest=hashlib.sha256()
        for name,value in self.named_parameters():
            if not value.requires_grad:digest.update(name.encode());digest.update(value.detach().cpu().numpy().tobytes())
        return digest.hexdigest()
