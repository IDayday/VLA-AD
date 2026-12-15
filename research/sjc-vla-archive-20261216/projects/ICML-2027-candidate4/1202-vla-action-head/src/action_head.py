"""A trajectory decoder with separate kinematic and image-conditioned utilities."""
import math

import torch
from torch import nn
from torch.nn import functional as F


V2_COLUMNS = slice(0, 8)
V1_COLUMNS = slice(8, 13)
V2_VALUE, V1_VALUE, IMITATION = 13, 14, 15
OUTPUTS = 16


def mlp(in_dim, hidden_dim, out_dim):
    return nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, out_dim))


def motion_features(poses):
    xy = poses[..., :2]
    yaw = poses[..., 2]
    velocity = 2 * xy.diff(dim=-2, prepend=torch.zeros_like(xy[..., :1, :]))
    yaw_velocity = 2 * yaw.diff(dim=-1, prepend=torch.zeros_like(yaw[..., :1]))
    acceleration = 2 * velocity.diff(dim=-2, prepend=velocity[..., :1, :])
    return torch.cat((xy[..., :1]/30, xy[..., 1:2]/8, yaw.sin().unsqueeze(-1), (yaw.cos()-1).unsqueeze(-1),
                      velocity[..., :1]/12, velocity[..., 1:2]/4, acceleration[..., :1]/5,
                      acceleration[..., 1:2]/4, yaw_velocity.unsqueeze(-1)), dim=-1).flatten(-2)


class ActionHead(nn.Module):
    def __init__(self, width=128, slots=12, ego_only=False, use_prompt=False):
        super().__init__()
        self.width = width
        self.slots = slots
        self.ego_only = ego_only
        self.use_prompt = use_prompt
        self.register_buffer('state_scale', torch.tensor([12.,3.,.5,8.,2.,.4,5.,1.,.2,1.,1.,1.,
                                                         1.,1.,1.,1.,10.,2.,3.,3.,1.,1.,1.,1.]))
        self.state = mlp(24,width,width)
        self.motion = nn.Sequential(mlp(8*9,2*width,width),nn.LayerNorm(width))
        self.prior = mlp(3*width,2*width,OUTPUTS)
        self.image = nn.Sequential(nn.LayerNorm(384),nn.Linear(384,width))
        self.position = nn.Parameter(torch.zeros(1,64,width))
        self.slot_queries = nn.Parameter(torch.randn(1,slots,width) / math.sqrt(width))
        self.pool = nn.MultiheadAttention(width,4,batch_first=True,dropout=0.)
        self.slot_norm = nn.LayerNorm(width)
        self.slot_ff = nn.Sequential(mlp(width,2*width,width),nn.LayerNorm(width))
        self.query = nn.Linear(width,width,bias=False)
        self.key = nn.Linear(width,width,bias=False)
        self.correction = mlp(3*width,2*width,OUTPUTS)
        nn.init.normal_(self.position,std=.02)

    def encode_image(self,z,mask):
        # The first 52 positions summarize the native image tokens preceding the ego prompt.
        # Their causal VLM activations cannot see the later textual motion history.
        n = 64 if self.use_prompt else 52
        tokens = self.image(z[:,:n]) + self.position[:,:n]
        queries = self.slot_queries.expand(len(z),-1,-1)
        values = self.pool(queries,tokens,tokens,key_padding_mask=~mask[:,:n],need_weights=False)[0]
        values = self.slot_norm(values + queries)
        return self.slot_ff(values) + values

    def encode_state(self,aux):
        return self.state((aux/self.state_scale).clamp(-8,8))

    def actions(self,poses):
        return self.motion(motion_features(poses))

    def visual(self,scene,state,act):
        if self.ego_only:
            return act.new_zeros((*act.shape[:-1],OUTPUTS))
        weights = torch.matmul(self.query(act + state[:,None]), self.key(scene).transpose(-2,-1)) / math.sqrt(self.width)
        retrieved = weights.softmax(-1) @ scene
        # Candidate geometry defines the query, while ego history conditions the interpretation of visual tokens.
        return self.correction(torch.cat((act, retrieved, act*retrieved + state[:,None]*retrieved),dim=-1))

    def decode(self,scene,state,act):
        ego = state[:,None].expand_as(act)
        prior = self.prior(torch.cat((act,ego,act*ego),dim=-1))
        return prior + self.visual(scene,state,act)

    def forward(self,z,mask,aux,poses):
        scene = self.encode_image(z,mask)
        act = self.actions(poses)
        return self.decode(scene,self.encode_state(aux),act)


def composite(scores,protocol):
    if protocol == 'v2':
        nc,dac,ttc,ep,ddc,lk,tlc,hc = scores[...,V2_COLUMNS].sigmoid().unbind(-1)
        return nc*dac*ddc*tlc*(5*ep+5*ttc+2*lk+2*hc)/14
    nc,dac,ep,ttc,c = scores[...,V1_COLUMNS].sigmoid().unbind(-1)
    return nc*dac*(5*ep+5*ttc+2*c)/12


def ordinal_loss(gap,target_gap,temp=.12):
    # A soft target retains small-gap ties and the physical reward scale.
    return F.binary_cross_entropy_with_logits(gap/temp, (target_gap/temp).sigmoid())


def selected_edges(q,limits,count):
    """Select a fixed number of edges from the observed four cells, shared by all matched arms."""
    d=q.unsqueeze(-1)-q.unsqueeze(-2)                       # [pairs,world,action,action]
    material=d.abs().amin(dim=1)
    reversed_order=(d[:,0]*d[:,1]<0)
    pair_best=torch.maximum(q.unsqueeze(-1),q.unsqueeze(-2)).amin(dim=1)
    strength=material + 1.2*reversed_order + .2*(pair_best>.6)
    # Only local, no-outcome candidate slots may enter crossover comparisons.
    n=min(limits,q.shape[-1]);x,y=torch.triu_indices(n,n,offset=1,device=q.device)
    ids=strength[:,x,y].topk(min(count,len(x)),dim=-1).indices
    return x[ids],y[ids]


def edge_gaps(q,left,right):
    left=left[:,None].expand(-1,q.shape[1],-1)
    right=right[:,None].expand(-1,q.shape[1],-1)
    return q.gather(-1,left)-q.gather(-1,right)
