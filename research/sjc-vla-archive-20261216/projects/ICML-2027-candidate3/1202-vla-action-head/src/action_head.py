"""A VLM action head that scores commanded trajectories in their executed geometry."""
from dataclasses import asdict, dataclass
from pathlib import Path
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from tracking_geometry import COARSE_STEPS, TrackingLookup, load_vocabulary


@dataclass
class HeadConfig:
    width: int = 192
    scene_slots: int = 16
    shortlist: int = 64
    geometry: str = 'executed'        # nominal, fixed, shuffled, executed
    selection: str = 'executed'       # topk, nominal, executed
    loss: str = 'joint'               # joint, factorized, imitation
    ego_only: bool = False
    dropout: float = 0.12
    imitation_weight: float = 0.025


def mlp(inp, width, out, drop=0.):
    return nn.Sequential(nn.Linear(inp,width), nn.GELU(), nn.Dropout(drop), nn.Linear(width,out))


def utility_labels(subscores):
    """Historical training surrogates. Shapes [...,8]; the full native results include other terms."""
    nc, da, ttc, ep, direction, lane, light, comfort = subscores.unbind(-1)
    v1 = nc*da*(5*ttc+5*ep+2*comfort)/12.
    v2 = nc*da*direction*light*(5*ttc+5*ep+2*lane+2*comfort)/14.
    return torch.stack([v1,v2],dim=-1)


class ActionHead(nn.Module):
    def __init__(self, cfg, cells, table, device):
        super().__init__()
        self.cfg = cfg
        width = cfg.width
        self.register_buffer('commands', torch.from_numpy(load_vocabulary().copy()),persistent=False)
        self.register_buffer('poses',self.commands[:,COARSE_STEPS].clone(),persistent=False)
        self.n_actions = len(self.poses)
        with np.load(cells) as z:
            self.register_buffer('nominal_cells',torch.from_numpy(z['nominal'].astype(np.int64)),persistent=False)
            self.register_buffer('exec_cells',torch.from_numpy(z['tracked'].astype(np.int64)),persistent=False)
            self.register_buffer('cell_speeds',torch.from_numpy(z['speeds']),persistent=False)
            self.cell_count=int(z['cells'])
        self.tracker = None if cfg.geometry=='nominal' else TrackingLookup(Path(table)).as_torch(device)
        self.register_buffer('state_scale',torch.tensor([12.,3.,0.3]*4+[1.]*4+[10.,3.,3.,3.]+[1.]*4),persistent=False)
        self.project_visual = nn.Sequential(nn.LayerNorm(1536),nn.Linear(1536,width),nn.LayerNorm(width))
        self.position = nn.Parameter(torch.randn(1,67,width)*.02)
        self.project_state = mlp(24,width,width)
        self.slot = nn.Parameter(torch.randn(1,cfg.scene_slots,width)*.02)
        self.compress = nn.MultiheadAttention(width,4,batch_first=True)
        self.slot_mlp = nn.Sequential(nn.LayerNorm(width),mlp(width,width*3,width,cfg.dropout))
        self.scene_norm = nn.LayerNorm(width)
        self.scene_summary = nn.Sequential(nn.LayerNorm(width*4),mlp(width*4,width*3,width*2,cfg.dropout),nn.LayerNorm(width*2))
        self.coarse = nn.Linear(width*2, self.n_actions*3)
        self.action_embed = nn.Sequential(mlp(8*10,width*2,width), nn.LayerNorm(width))
        self.cross1 = nn.MultiheadAttention(width,4,batch_first=True)
        self.norm1 = nn.LayerNorm(width)
        self.fine = nn.Sequential(mlp(width*3,width*2,width,cfg.dropout),nn.LayerNorm(width),nn.Linear(width,10))
        self.to(device)

    def scene(self, prefix, aux):
        scene = self.project_visual(prefix.to(self.project_visual[1].weight.dtype))
        if self.cfg.ego_only:
            scene = torch.zeros_like(scene)
        scene = scene + self.position
        state = self.project_state((aux/self.state_scale).clamp(-12.,12.))
        tokens = torch.cat([scene,state[:,None]],dim=1)
        queries = self.slot+state[:,None]
        slots = self.compress(queries,tokens,tokens,need_weights=False)[0] + queries
        slots = self.scene_norm(slots+self.slot_mlp(slots))
        summary = self.scene_summary(torch.cat([slots.mean(1), scene[:,64], scene[:,66], state],-1))
        return slots, summary, self.coarse(summary).reshape(len(aux),self.n_actions,3)

    @staticmethod
    def geometry_features(poses):
        # Normalize displacement by horizon rather than mixing early and late poses in metres.
        t = torch.arange(1,9,device=poses.device,dtype=poses.dtype)*.5
        x, y, heading = poses.unbind(-1)
        return torch.stack([x/(10*t),y/(1.+t),heading.sin(),heading.cos(),y/(1+x.abs())],dim=-1)

    def fine_scores(self, slots, summary, aux, ids):
        commands = self.poses[ids]
        cfg=self.cfg
        if cfg.geometry=='nominal':
            executed = commands
        else:
            vx, ax = aux[:,16], aux[:,18]
            if cfg.geometry=='fixed':
                vx, ax = torch.full_like(vx,6.0),torch.zeros_like(ax)
            elif cfg.geometry=='shuffled':
                vx, ax = vx.roll(1),ax.roll(1)
            executed = self.tracker(vx,ax,ids)
        x = torch.cat([self.geometry_features(commands),self.geometry_features(executed)],dim=-1).flatten(2)
        action = self.action_embed(x)
        attended = self.norm1(action+self.cross1(action,slots,slots,need_weights=False)[0])
        return self.fine(torch.cat([attended,summary[:,None].expand(-1,ids.shape[1],-1)],dim=-1))

    def coarse_value(self, coarse, prior_weight=None):
        if self.cfg.loss=='imitation':
            return coarse[:,:,0].float()
        weight=self.cfg.imitation_weight if prior_weight is None else prior_weight
        return coarse[:,:,1:].float().sigmoid().mean(-1) + weight*F.log_softmax(coarse[:,:,0].float(),dim=-1)

    def shortlist(self,scores,aux,k):
        # One high-valued member per distinct cell before fine scoring. Use command index to resolve ties.
        if self.cfg.selection=='topk' or k>=self.cell_count:
            return scores.topk(k,dim=1).indices
        if self.cfg.selection=='nominal':
            labels=self.nominal_cells[None].expand(len(scores),-1)
        else:
            speed_bin=(aux[:,16:17]-self.cell_speeds[None]).abs().argmin(dim=1)
            labels=self.exec_cells[speed_bin]
        cell_scores=scores.new_full((len(scores),self.cell_count),-float('inf'))
        cell_scores.scatter_reduce_(1,labels,scores,reduce='amax',include_self=True)
        candidate_ids=torch.arange(self.n_actions,device=scores.device).expand_as(labels)
        winners=torch.where(scores==cell_scores.gather(1,labels),candidate_ids,self.n_actions)
        best_idx=torch.full_like(cell_scores,self.n_actions,dtype=torch.long)
        best_idx.scatter_reduce_(1,labels,winners,reduce='amin',include_self=True)
        ids=best_idx.gather(1,cell_scores.topk(k,dim=1).indices)
        if k>1:
            # Handle an empty cell if an extreme control setting collapsed many bins.
            ids=torch.where(ids<self.n_actions,ids,scores.topk(k,dim=1).indices)
        return ids.clamp_max(self.n_actions-1)

    def losses(self,prefix,aux,targets,metrics):
        slots,summary,coarse=self.scene(prefix,aux)
        m=metrics.transpose(1,2).float()/250.
        uy=utility_labels(m)
        delta=self.poses[None,:,:,:2]-targets[:,None,:,:2]
        dist=delta.square().sum(-1).clamp_min(1e-9).sqrt().mean(-1)
        expert=F.softmax(-dist/.6,dim=1)
        ce=-(expert*F.log_softmax(coarse[:,:,0].float(),dim=1)).sum(1).mean()
        if self.cfg.loss=='imitation':
            return ce,{'imitation':ce.detach()}
        dense=F.binary_cross_entropy_with_logits(coarse[:,:,1:].float(),uy)
        with torch.no_grad():
            predicted=self.shortlist(self.coarse_value(coarse.detach()),aux,self.cfg.shortlist)
            # Uniform samples preserve global coverage. Policy shortlist and near-expert
            # samples focus the additional fine network on decisions made at inference.
            uniform=torch.randint(self.n_actions,(len(aux),96),device=aux.device)
            close=dist.topk(32,largest=False,dim=1).indices
            ids=torch.cat([predicted,uniform,close],dim=1)
        y=m.gather(1,ids[...,None].expand(-1,-1,8))
        true_u=uy.gather(1,ids[...,None].expand(-1,-1,2))
        fine=self.fine_scores(slots,summary,aux,ids).float()
        subloss=F.binary_cross_entropy_with_logits(fine[:,:,:8],y)
        joint=F.binary_cross_entropy_with_logits(fine[:,:,8:],true_u)
        loss=.5*ce+dense+subloss+joint
        return loss,{'imitation':ce.detach(),'coarse':dense.detach(),'subscores':subloss.detach(),'joint':joint.detach()}

    @torch.no_grad()
    def decide(self,prefix,aux,k=None,prior_weight=None,blend=.25):
        slots,summary,coarse=self.scene(prefix,aux)
        weight=self.cfg.imitation_weight if prior_weight is None else prior_weight
        priority=self.coarse_value(coarse,weight)
        if self.cfg.loss=='imitation':
            chosen=priority.argmax(1,keepdim=True)
            return chosen[:,0],chosen
        ids=self.shortlist(priority,aux,k or self.cfg.shortlist)
        fine=self.fine_scores(slots,summary,aux,ids).float().sigmoid()
        u=utility_labels(fine[:,:,:8]) if self.cfg.loss=='factorized' else fine[:,:,8:]
        fine_value=u.mean(-1)
        coarse_u=coarse[:,:,1:].float().sigmoid().mean(-1).gather(1,ids)
        prior=F.log_softmax(coarse[:,:,0].float(),dim=1).gather(1,ids)
        selected=((1-blend)*fine_value+blend*coarse_u+weight*prior).argmax(1,keepdim=True)
        return ids.gather(1,selected)[:,0],ids
