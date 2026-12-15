"""Compare four equally sized causal two-image action heads with the same current-scene channels."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

from action_head import mlp
from spatial_vlm_head import SpatialActionHead,SpatialFrame

MODES=('current','global','pixel','world')


@dataclass
class TemporalFrame:
    prefix:torch.Tensor
    grid:torch.Tensor
    calibration:torch.Tensor
    previous:torch.Tensor
    registered:torch.Tensor


class TemporalHead(SpatialActionHead):
    def __init__(self,cfg,cells,table,device,temporal):
        if temporal not in MODES:raise ValueError(temporal)
        super().__init__(cfg,cells,table,device,'projected')
        d=cfg.width;self.temporal=temporal
        self.history_norm=nn.LayerNorm(d)
        self.temporal_summary=nn.Sequential(mlp(3*d,3*d,2*d,.1),nn.LayerNorm(2*d))
        self.temporal_read=nn.Sequential(mlp(3*d,2*d,d,.1),nn.LayerNorm(d))
        self.to(device)

    def scene(self,f,aux):
        (slots,current,cam),base,_=super().scene(SpatialFrame(f.prefix,f.grid,f.calibration),aux)
        if self.temporal=='current':previous=current
        else:
            im=self.patch_project(f.previous.to(self.patch_project[1].weight.dtype))+self.patch_pos
            previous=im.permute(0,3,1,2).contiguous()
        pooled=F.avg_pool2d(previous,2,2).flatten(2).transpose(1,2)
        extra=self.global_attention(slots,pooled,pooled,need_weights=False)[0]
        slots=self.history_norm(slots+extra)
        context=self.temporal_summary(torch.cat([base,slots.mean(1)],-1))
        coarse=self.coarse(context).reshape(len(aux),self.n_actions,3)
        return (slots,current,cam,previous,f.registered),context,coarse

    def fine_scores(self,features,summary,aux,ids):
        slots,image,cam,old,reg=features
        cmd=self.poses[ids];exe=self.tracker(aux[:,16],aux[:,18],ids)
        trajectory=torch.cat((self.geometry_features(cmd),self.geometry_features(exe)),-1)
        query=self.action_embed(trajectory.flatten(2))
        query=self.norm1(query+self.cross1(query,slots,slots,need_weights=False)[0])
        now=self.spatial_read(query,image,cam,exe)
        if self.temporal=='global':
            locations=self.global_sample.expand(len(ids),ids.shape[1],-1,-1)
            patch=F.grid_sample(old,locations,align_corners=False).permute(0,2,3,1)
            keys=self.local_key(patch)
            weights=((self.local_query(query)[:,:,None]*keys).sum(-1).float()/keys.shape[-1]**.5).softmax(-1)
            past=(self.local_value(patch)*weights[...,None]).sum(2)
        else:
            camera=reg if self.temporal=='world' else cam
            past=self.spatial_read(query,old,camera,exe)
        visual=self.temporal_read(torch.cat((now,past,now-past),dim=-1))
        seen=self.local_norm(query+now+visual)
        return self.fine(torch.cat([seen,summary[:,None].expand(-1,ids.shape[1],-1)],-1))
