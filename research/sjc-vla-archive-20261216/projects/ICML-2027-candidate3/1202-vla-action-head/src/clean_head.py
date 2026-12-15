"""Trainable budgeted visual decoding on a vocabulary fitted solely to training demonstrations."""
from dataclasses import dataclass
from pathlib import Path
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from action_head import mlp


@dataclass
class CleanConfig:
    geometry: str='executed'
    readout: str='transport'   # transport, shortlist, dense, coarse
    probe_selection: str='cover'   # cover or topk
    width: int=192
    budget: int=8
    prior: float=.025
    ego_only: bool=False


class CleanHead(nn.Module):
    def __init__(self,cfg,geometry_file,device):
        super().__init__();self.cfg=cfg;d=cfg.width
        with np.load(geometry_file) as z:
            for name in ('poses','tracked','speed','accel'):
                self.register_buffer(name,torch.from_numpy(z[name]).float(),persistent=False)
        self.register_buffer('scale',torch.tensor([12.,3.,.3]*4+[1.]*4+[10.,3.,3.,3.]+[1.]*4),persistent=False)
        self.project=nn.Sequential(nn.LayerNorm(1536),nn.Linear(1536,d),nn.LayerNorm(d))
        self.pos=nn.Parameter(torch.randn(1,67,d)*.02)
        self.state=mlp(24,d,d)
        self.glb=nn.Sequential(nn.LayerNorm(4*d),mlp(4*d,3*d,d,.15),nn.LayerNorm(d))
        self.prior=nn.Linear(d,len(self.poses))
        self.motion=nn.Sequential(mlp(8*10,2*d,d),nn.LayerNorm(d))
        self.cheap=nn.Sequential(mlp(d*3,2*d,d,.1),nn.LayerNorm(d),nn.Linear(d,10))
        self.cross=nn.MultiheadAttention(d,4,batch_first=True)
        self.expert=nn.Sequential(nn.LayerNorm(d*3),mlp(d*3,d*2,d,.1),nn.LayerNorm(d),nn.Linear(d,10))
        self.gate=nn.Linear(d,2);nn.init.zeros_(self.gate.weight);nn.init.constant_(self.gate.bias,1.)
        self.log_scale=nn.Parameter(torch.zeros(()));self.log_range=nn.Parameter(torch.tensor(.5))
        self.to(device)

    def context(self,prefix,aux):
        im=self.project(prefix.float());im=torch.zeros_like(im) if self.cfg.ego_only else im
        state=self.state((aux/self.scale).clamp(-10.,10.))
        scene=self.glb(torch.cat([state,im[:,:64].mean(1),im[:,65],im[:,66]],dim=-1))
        return im+self.pos,scene

    def geometry(self,aux,ids):
        cmd=self.poses[ids]
        if self.cfg.geometry=='nominal':return cmd,cmd
        vx=aux[:,16:17];ax=aux[:,18:19]
        if self.cfg.geometry=='fixed':vx=torch.full_like(vx,6.);ax=torch.zeros_like(ax)
        def interp(g,v):
            v=v.clamp(g[0],g[-1]).contiguous();hi=torch.searchsorted(g,v,right=True).clamp(1,len(g)-1)
            return hi-1,hi,((v-g[hi-1])/(g[hi]-g[hi-1]))[...,None,None]
        i,j,s=interp(self.speed,vx);k,l,a=interp(self.accel,ax)
        # Use wrapped interpolation to preserve the heading convention near +/-pi.
        def interp_pose(x,y,w):
            delta=y-x;angle=delta[...,2];delta=torch.cat([delta[...,:2],torch.atan2(angle.sin(),angle.cos()).unsqueeze(-1)],-1)
            return x+w*delta
        track=interp_pose(interp_pose(self.tracked[i,k,ids],self.tracked[i,l,ids],a),interp_pose(self.tracked[j,k,ids],self.tracked[j,l,ids],a),s)
        return cmd,track

    @staticmethod
    def affine_features(p):
        t=torch.arange(1,9,device=p.device,dtype=p.dtype)*.5;x,y,h=p.unbind(-1)
        return torch.stack([x/(10*t),y/(1+t),h.sin(),h.cos(),y/(1+x.abs())],-1).flatten(-2)

    @staticmethod
    def footprint(p):
        x,y,h=p.unbind(-1)
        return torch.stack([x/4.8,y/2.,h.sin(),h.cos()],-1).flatten(-2)/math.sqrt(8.)

    @torch.no_grad()
    def probe_ids(self,coords,value,k):
        # Choose low-cost landmarks without reading labels from the current scene.
        b,n=value.shape;k=min(k,n)
        if k==n:return torch.arange(n,device=value.device).expand(b,-1)
        if self.cfg.probe_selection=='topk':return value.topk(k,dim=1).indices
        weight=torch.softmax((value-value.amax(1,keepdim=True))/.10,dim=1).sqrt()
        distance=torch.full_like(value,float('inf'));used=torch.zeros_like(value,dtype=torch.bool)
        indices=[];next_id=value.argmax(1);rows=torch.arange(b,device=value.device)
        for i in range(k):
            indices.append(next_id);center=coords[rows,next_id]
            d=(coords-center[:,None]).square().sum(-1)
            distance=torch.minimum(distance,d);used[rows,next_id]=True
            next_id=(weight*distance.clamp(max=9.)).masked_fill(used,-1.).argmax(1)
        return torch.stack(indices,dim=1)

    def decode(self,prefix,aux,ids,k):
        view,scene=self.context(prefix,aux);b,n=ids.shape
        cmd,executed=self.geometry(aux,ids)
        action=self.motion(torch.cat([self.affine_features(cmd),self.affine_features(executed)],dim=-1))
        loc=self.footprint(executed).float()
        summary=scene[:,None].expand(-1,n,-1)
        coarse=self.cheap(torch.cat([summary,action,summary*action],dim=-1)).float()
        base=coarse[:,:,-2:].sigmoid();prior=self.prior(scene).float()
        prior_score=F.log_softmax(prior,-1).gather(1,ids)
        priority=base.mean(-1)+self.cfg.prior*prior_score
        if self.cfg.readout=='coarse':
            return base,prior,coarse,None,None,None
        if self.cfg.readout=='dense':k=n
        anchors=self.probe_ids(loc,priority.detach(),k)
        rows=torch.arange(b,device=ids.device)[:,None]
        landmark=action[rows,anchors];inter=self.cross(landmark,view,view,need_weights=False)[0]
        fine=self.expert(torch.cat([landmark,inter,scene[:,None].expand_as(inter)],dim=-1)).float();anchor_score=fine[:,:,-2:].sigmoid()
        if self.cfg.readout in ('shortlist','dense'):
            score=torch.full_like(base,-10.).scatter(1,anchors[...,None].expand(-1,-1,2),anchor_score)
        else:
            # The expensive visual calls determine values only at the anchors. All
            # unqueried commands can receive differentiable neighborhood corrections.
            with torch.autocast('cuda',enabled=False):
                z=loc[rows,anchors];dist2=(loc.square().sum(-1,keepdim=True)+z.square().sum(-1)[:,None]-2*loc@z.transpose(1,2)).clamp_min(0.)
                near,nid=dist2.topk(min(4,k),dim=2,largest=False)
                w=torch.softmax(-near/self.log_scale.clamp(-3,2).exp().square(),dim=2)
                dif=anchor_score-base[rows,anchors]
                change=(dif[rows[:,:,None],nid]*w[...,None]).sum(2)
                trust=self.gate(scene.float()).sigmoid()[:,None]*torch.exp(-near[:,:,:1]/self.log_range.clamp(-3,3).exp().square())
                score=(base+trust*change).scatter(1,anchors[...,None].expand(-1,-1,2),anchor_score)
        return score,prior,coarse,fine,anchors,prior_score

    def losses(self,prefix,aux,gt,ids,y):
        score,prior,coarse,fine,anchors,_=self.decode(prefix,aux,ids,self.cfg.budget)
        dist=(self.poses[None,:,:,:2]-gt[:,None,:,:2]).square().sum(-1).clamp_min(1e-9).sqrt().mean(-1)
        imitation=-(F.softmax(-dist/.6,dim=-1)*F.log_softmax(prior,dim=-1)).sum(-1).mean()
        loss=.5*imitation+F.binary_cross_entropy_with_logits(coarse,y)
        if fine is not None:
            labels=y.gather(1,anchors[...,None].expand(-1,-1,10));loss=loss+F.binary_cross_entropy_with_logits(fine,labels)
        if self.cfg.readout=='transport':
            blocked=torch.zeros_like(score[:,:,0],dtype=torch.bool).scatter(1,anchors,True)
            dy=(score-y[:,:,-2:]).square().mean(-1)
            loss=loss+4*(dy*(~blocked)).sum()/(~blocked).sum().clamp_min(1)
        return loss

    @torch.no_grad()
    def decide(self,prefix,aux,ids=None,k=None,prior=None):
        if ids is None:ids=torch.arange(len(self.poses),device=aux.device).expand(len(aux),-1)
        score,prior_logits,_,_,anchors,_=self.decode(prefix,aux,ids,k or self.cfg.budget)
        w=self.cfg.prior if prior is None else prior
        val=score.mean(-1)+w*F.log_softmax(prior_logits,-1).gather(1,ids)
        winner=val.argmax(-1);selected=ids.gather(1,winner[:,None])[:,0]
        return selected,winner,(None if anchors is None else ids.gather(1,anchors))
