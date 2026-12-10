"""Observed-vehicle tokens for a supervised scorer with a frozen generator."""
from copy import deepcopy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class CurrentAgentTokens(nn.Module):
    def __init__(self,config,source_block,queries=32,stop_memory_gradient=False):
        super().__init__()
        if queries!=32:
            raise ValueError('The declared current-agent control uses32 vehicle queries')
        self.stop_memory_gradient=bool(stop_memory_gradient)
        self.queries=nn.Embedding(queries,config.hidden_dim)
        x,y=torch.meshgrid(torch.linspace(5.,75.,8),torch.linspace(-30.,30.,4),indexing='ij')
        self.register_buffer('anchor_xy',torch.stack((x.flatten(),y.flatten()),-1)/50.)
        self.anchor_embedding=nn.Linear(2,config.hidden_dim)
        self.memory_norm=deepcopy(source_block.norm_scene)
        self.decoder=nn.TransformerDecoderLayer(config.hidden_dim,config.num_heads,
            config.ff_dim,config.dropout,activation='gelu',batch_first=True,norm_first=True)
        self.decoder.multihead_attn.load_state_dict(source_block.cross.state_dict())
        self.decoder.linear1.load_state_dict(source_block.ff[0].state_dict())
        self.decoder.linear2.load_state_dict(source_block.ff[-1].state_dict())
        self.decoder.norm2.load_state_dict(source_block.norm_q.state_dict())
        self.decoder.norm3.load_state_dict(source_block.norm_ff.state_dict())
        self.state_head=nn.Sequential(nn.Linear(config.hidden_dim,config.hidden_dim),nn.GELU(),
                                      nn.Linear(config.hidden_dim,8))
        nn.init.zeros_(self.state_head[-1].weight);nn.init.zeros_(self.state_head[-1].bias)
        self.presence_head=nn.Linear(config.hidden_dim,1)
        nn.init.normal_(self.presence_head.weight,std=.01)
        nn.init.constant_(self.presence_head.bias,math.log(.1/.9))
        self.state_embedding=nn.Sequential(nn.Linear(9,config.hidden_dim),nn.GELU(),
                                           nn.Linear(config.hidden_dim,config.hidden_dim))
        self.fusion=deepcopy(source_block)
        nn.init.zeros_(self.fusion.cross.out_proj.weight);nn.init.zeros_(self.fusion.cross.out_proj.bias)
        nn.init.zeros_(self.fusion.ff[-1].weight);nn.init.zeros_(self.fusion.ff[-1].bias)

    def forward(self,trajectory_hidden,semantic,semantic_mask,visual):
        batch=len(trajectory_hidden)
        if self.stop_memory_gradient:
            semantic=semantic.detach();visual=visual.detach()
        memory=torch.cat((semantic,visual),dim=1)
        mask=torch.cat((semantic_mask,torch.ones(visual.shape[:2],device=visual.device,dtype=torch.bool)),dim=1)
        query=(self.queries.weight+self.anchor_embedding(self.anchor_xy))[None].expand(batch,-1,-1)
        agents=self.decoder(query,self.memory_norm(memory),memory_key_padding_mask=~mask)
        raw=self.state_head(agents).float()
        xy=self.anchor_xy[None]+.4*raw[...,:2]
        angle=raw[...,2:4]+raw.new_tensor([0.,1.])
        angle=angle/angle.norm(dim=-1,keepdim=True).clamp_min(1e-4)
        # Same normalizations as current_agent_targets; no future states.
        sizes=F.softplus(raw[...,4:6]+raw.new_tensor([4.4888284,1.8545865]))/10.
        states=torch.cat((xy,angle,sizes,raw[...,6:8]),dim=-1)
        presence=self.presence_head(agents).squeeze(-1).float()
        features=agents+self.state_embedding(torch.cat((states,presence.sigmoid()[...,None]),-1))
        refined=self.fusion(trajectory_hidden,features,
            torch.ones(features.shape[:2],device=features.device,dtype=torch.bool))
        return refined,dict(current_agent_states=states,current_agent_logits=presence)


def current_agent_loss(outputs,batch):
    """Hungarian current-vehicle presence and pose/velocity supervision."""
    from scipy.optimize import linear_sum_assignment
    predicted=outputs['current_agent_states'].float()
    logits=outputs['current_agent_logits'].float()
    target=batch['current_agent_target_states'].float()
    valid=batch['current_agent_target_valid'].bool()
    velocity_valid=batch['current_agent_target_velocity_valid'].bool()
    scene_valid=batch.get('current_agent_target_scene_valid',
        torch.ones(len(predicted),device=predicted.device,dtype=torch.bool)).bool()
    with torch.no_grad():
        # Padded background slots participate in assignment, as in the
        # released NAVSIM TransFuser agent set loss. No reward labels enter it.
        classification=F.softplus(logits)[:,:,None]-logits[:,:,None]*valid[:,None,:].float()
        position=(predicted[:,:,None,:2]-target[:,None,:,:2]).abs().sum(-1)
        cost=(classification+5.*position*valid[:,None,:]).cpu().numpy()
        matches=[linear_sum_assignment(row) for row in cost]
    rows=torch.arange(len(predicted),device=predicted.device)[:,None].expand(-1,predicted.shape[1])
    pi=torch.as_tensor(np.stack([p for p,_ in matches]),device=predicted.device)
    ti=torch.as_tensor(np.stack([t for _,t in matches]),device=predicted.device)
    truth=target[rows,ti];positive=valid[rows,ti]&scene_valid[:,None];velocity=velocity_valid[rows,ti]&positive
    selected=predicted[rows,pi];selected_logits=logits[rows,pi]
    if bool(scene_valid.all()):
        # Preserve the existing reduction exactly for complete-label runs and resumes.
        cls=F.binary_cross_entropy_with_logits(selected_logits,positive.float())
    else:
        per_scene_cls=F.binary_cross_entropy_with_logits(selected_logits,positive.float(),reduction='none').mean(-1)
        cls=(per_scene_cls*scene_valid).sum()/scene_valid.sum().clamp_min(1)
    absolute=(selected-truth).abs()
    weights=absolute.new_tensor([5.,5.,1.,1.,1.,1.,1.,1.])
    observed=positive[...,None].expand_as(absolute).clone();observed[...,6:]=velocity[...,None]
    regression=(absolute*weights*observed).sum()/positive.sum().clamp_min(1)
    xy_error=((selected[...,:2]-truth[...,:2]).norm(dim=-1)*positive).sum()/positive.sum().clamp_min(1)*50.
    return cls+regression,dict(current_agent_BCE=cls.detach(),
        current_agent_box_L1=regression.detach(),current_agent_XY_error_m=xy_error.detach(),
        current_agent_positive_labels=int(positive.sum()),current_agent_velocity_labels=int(velocity.sum()))
