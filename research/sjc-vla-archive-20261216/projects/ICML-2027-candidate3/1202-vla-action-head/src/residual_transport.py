"""Predict unqueried command values using visual corrections at a few scored commands."""
from pathlib import Path
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from action_head import ActionHead, utility_labels
from tracking_geometry import TrackingLookup, COARSE_STEPS


def descriptors(poses):
    x,y,yaw=poses.unbind(-1)
    return torch.stack([x/4.8,y/2.,yaw.sin(),yaw.cos()],dim=-1).flatten(-2)/math.sqrt(8.)


class ResidualTransport(nn.Module):
    """The released object includes the full VLM action head and the calibrated readout."""
    def __init__(self,head,table,device,space='executed',neighbors=4):
        super().__init__()
        self.head=head
        self.space=space
        self.neighbors=neighbors
        lookup=TrackingLookup(Path(table))
        self.register_buffer('velocity',torch.tensor(lookup.speed,dtype=torch.float32,device=device),persistent=False)
        self.register_buffer('acceleration',torch.tensor(lookup.accel,dtype=torch.float32,device=device),persistent=False)
        self.register_buffer('nominal',descriptors(head.poses),persistent=False)
        if space!='nominal':
            sampled=torch.as_tensor(np.take(lookup.values,COARSE_STEPS,axis=3),device=device)
            self.register_buffer('executed',descriptors(sampled).half(),persistent=False)
        # Initialise near a one-vehicle-width residual kernel; tune using withheld commands.
        self.log_bandwidth=nn.Parameter(torch.tensor(.0,device=device))
        self.log_range=nn.Parameter(torch.tensor(.5,device=device))
        self.gate=nn.Linear(head.cfg.width*2,2,device=device)
        nn.init.zeros_(self.gate.weight);nn.init.constant_(self.gate.bias,1.)

    def coordinates(self,aux,ids):
        if self.space=='nominal': return self.nominal[ids]
        vx=aux[:,16:17];ax=aux[:,18:19]
        if self.space=='fixed': vx=torch.full_like(vx,6.);ax=torch.zeros_like(ax)
        # Nearest lookup for the inexpensive dense distance calculation only.
        # Fine visual scoring uses the interpolated full-precision contact path.
        v=(vx-self.velocity).abs().argmin(-1)[:,None]
        a=(ax-self.acceleration).abs().argmin(-1)[:,None]
        return self.executed[v,a,ids].float()

    def corrected(self,summary,aux,targets,anchors,coarse_values,anchor_values):
        # Subtracting nearby half-precision dot products can destroy near-zero distances.
        with torch.autocast('cuda',enabled=False):
            x=self.coordinates(aux,targets).float();z=self.coordinates(aux,anchors).float()
            distances=(x.square().sum(-1,keepdim=True)+z.square().sum(-1)[:,None]-2*(x@z.transpose(1,2))).clamp_min(0.)
            d,nbr=distances.topk(min(self.neighbors,anchors.shape[1]),largest=False,dim=2)
            bandwidth=self.log_bandwidth.clamp(-3,2).exp()
            w=F.softmax(-d/bandwidth.square(),dim=-1)
            batch=torch.arange(len(x),device=x.device)[:,None,None]
            coarse_at_anchors=coarse_values.gather(1,anchors[...,None].expand(-1,-1,2))
            correction=((anchor_values-coarse_at_anchors)[batch,nbr]*w[...,None]).sum(2)
            base=coarse_values.gather(1,targets[...,None].expand(-1,-1,2))
            confidence=self.gate(summary.float()).sigmoid()[:,None]*torch.exp(-d[:,:,:1]/self.log_range.clamp(-3,3).exp().square())
            value=base+confidence*correction
            # For a command that received expensive computation its own corrected value is known.
            matches=targets[:,:,None]==anchors[:,None,:]
            j=matches.long().argmax(-1)
            direct=anchor_values.gather(1,j[...,None].expand(-1,-1,2))
            return torch.where(matches.any(-1)[...,None],direct,value)

    def anchor_values(self,slots,summary,aux,coarse,ids):
        fine=self.head.fine_scores(slots,summary,aux,ids).float().sigmoid()
        value=utility_labels(fine[:,:,:8]) if self.head.cfg.loss=='factorized' else fine[:,:,8:]
        coarse_u=coarse[:,:,1:].float().sigmoid().gather(1,ids[...,None].expand(-1,-1,2))
        return .75*value+.25*coarse_u

    def estimate(self,slots,summary,aux,coarse,anchors,targets):
        values=self.anchor_values(slots,summary,aux,coarse,anchors)
        base=coarse[:,:,1:].float().sigmoid()
        return self.corrected(summary,aux,targets,anchors,base,values)

    def calibration_loss(self,prefix,aux,metrics,k):
        # The teacher's outcome is revealed only after selection of both queried and target commands.
        with torch.no_grad():
            slots,summary,coarse=self.head.scene(prefix,aux)
            priority=self.head.coarse_value(coarse)
            anchors=self.head.shortlist(priority,aux,k)
            pool=priority.topk(384,dim=1).indices
            hard=pool.gather(1,torch.randint(384,(len(aux),96),device=aux.device))
            uniform=torch.randint(self.head.n_actions,(len(aux),48),device=aux.device)
            targets=torch.cat([hard,uniform],dim=1)
            anchors_u=self.anchor_values(slots,summary,aux,coarse,anchors).detach()
            y=metrics.transpose(1,2).gather(1,targets[...,None].expand(-1,-1,8)).float()/250.
            target_u=utility_labels(y)
        estimates=self.corrected(summary.detach(),aux,targets,anchors,coarse[:,:,1:].float().sigmoid(),anchors_u)
        withheld=~(targets[:,:,None]==anchors[:,None,:]).any(-1)
        return ((estimates-target_u).square().mean(-1)*withheld).sum()/withheld.sum().clamp_min(1)

    @torch.no_grad()
    def decide(self,prefix,aux,k=None,prior_weight=None,pool_size=8192):
        slots,summary,coarse=self.head.scene(prefix,aux)
        priority=self.head.coarse_value(coarse,prior_weight)
        ids=self.head.shortlist(priority,aux,k or self.head.cfg.shortlist)
        if pool_size==self.head.n_actions:
            targets=torch.arange(pool_size,device=aux.device).expand(len(aux),-1)
        else:
            targets=torch.cat([ids,priority.topk(pool_size,dim=1).indices],dim=1)
        anchors_u=self.anchor_values(slots,summary,aux,coarse,ids)
        coarse_u=coarse[:,:,1:].float().sigmoid()
        # Bound peak memory independently of the deployable vocabulary size.
        pieces=[]
        for chunk in targets.split(512,dim=1):
            pieces.append(self.corrected(summary,aux,chunk,ids,coarse_u,anchors_u).mean(-1))
        weight=self.head.cfg.imitation_weight if prior_weight is None else prior_weight
        utility=torch.cat(pieces,dim=1)+weight*F.log_softmax(coarse[:,:,0].float(),dim=1).gather(1,targets)
        return targets.gather(1,utility.argmax(1,keepdim=True))[:,0],ids
