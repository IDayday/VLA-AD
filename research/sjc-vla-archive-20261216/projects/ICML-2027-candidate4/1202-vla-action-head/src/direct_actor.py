"""Single-shot trajectory decoder and projected preference supervision."""
import math
import torch
from torch import nn
from torch.nn import functional as F

from action_head import mlp, selected_edges, edge_gaps, ordinal_loss


class DirectActor(nn.Module):
    def __init__(self,width=192,ego_only=False,depth=2):
        super().__init__()
        self.width=width;self.ego_only=ego_only
        self.register_buffer('state_scale',torch.tensor([12.,3.,.5,8.,2.,.4,5.,1.,.2,1.,1.,1.,1.,1.,1.,1.,10.,2.,3.,3.,1.,1.,1.,1.]))
        self.state=nn.Sequential(mlp(24,width,width),nn.LayerNorm(width))
        self.image=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,width))
        self.image_pos=nn.Parameter(torch.randn(1,52,width)*.02)
        self.time=nn.Parameter(torch.randn(1,8,width)*.1)
        self.read=nn.MultiheadAttention(width,4,batch_first=True,dropout=0.)
        self.read_norm=nn.LayerNorm(width)
        self.layers=nn.ModuleList(nn.TransformerEncoderLayer(width,4,3*width,dropout=0.,activation='gelu',batch_first=True,norm_first=True) for _ in range(depth))
        self.control=nn.Sequential(nn.LayerNorm(width),mlp(width,width,2))
        nn.init.normal_(self.control[-1][-1].weight,std=.005);nn.init.zeros_(self.control[-1][-1].bias)

    def image_tokens(self,z):
        return self.image(z[:,:52])+self.image_pos

    def from_encoded(self,visual,mask,aux):
        state=self.state((aux/self.state_scale).clamp(-8,8))
        q=state[:,None]+self.time
        if not self.ego_only:
            read=self.read(q,visual,visual,key_padding_mask=~mask[:,:52],need_weights=False)[0]
            q=self.read_norm(q+read)
        for layer in self.layers:q=layer(q)
        controls=self.control(q).float()
        return self.integrate(aux,controls)

    @staticmethod
    def integrate(aux,controls):
        # Trapezoidal distance integration and mid-arc heading. The actor emits acceleration and curvature.
        speed=aux[:,16].clamp(min=0,max=35)
        previous_yaw_rate=-2*aux[:,8]
        previous_curvature=(previous_yaw_rate/(speed+1)).clamp(-.18,.18)
        time=torch.arange(1,9,device=controls.device,dtype=controls.dtype)
        acceleration=6*controls[...,0].tanh()
        curvature=.26*controls[...,1].tanh()+previous_curvature[:,None]*torch.exp(-time[None]/2)
        terminal=(speed[:,None]+.5*acceleration.cumsum(1)).clamp(min=0,max=38)
        initial=torch.cat((speed[:,None],terminal[:,:-1]),dim=1)
        distance=.25*(initial+terminal)
        change=(curvature*distance).clamp(-.8,.8)
        yaw=change.cumsum(1);mid=yaw-.5*change
        return torch.stack(((distance*mid.cos()).cumsum(1),(distance*mid.sin()).cumsum(1),torch.atan2(yaw.sin(),yaw.cos())),dim=-1)

    def forward(self,z,mask,aux):
        return self.from_encoded(self.image_tokens(z),mask,aux)


def coordinates(trajectory):
    # Fixed meter/radian-to-feature conversion. Using the same coordinates on all four cells makes the identity exact.
    x,y,yaw=trajectory.float().unbind(-1)
    return torch.stack((x/5,y/2,1.5*yaw.sin(),1.5*(yaw.cos()-1)),dim=-1).flatten(-2)/math.sqrt(8)


def difference_projection(plans, left, right):
    direction=coordinates(left)-coordinates(right)
    norm=direction.square().sum(-1).clamp_min(.01).sqrt()
    pa,pb=coordinates(plans[:,0]),coordinates(plans[:,1])
    return ((pa-pb)[:,None]*direction).sum(-1)/norm


def individual_gaps(plans,left,right):
    a,b=coordinates(left),coordinates(right)
    direction=a-b;norm=direction.square().sum(-1).clamp_min(.01).sqrt()
    midpoint=(a+b)/2
    return ((coordinates(plans)[:,:,None]-midpoint[:,None])*direction[:,None]).sum(-1)/norm[:,None]


def bounded_supervision(prediction,target,scale,margin=.15):
    # Robust regression plus a soft sign term. Both are defined on identical exposed cells for all arms.
    return F.smooth_l1_loss(prediction,scale*target,beta=.25) + .25*F.binary_cross_entropy_with_logits(prediction/(scale*margin),(target/margin).sigmoid())


def scene_ridge_loss(plans, reference, left, right, target_gap, scale):
    """Distill the independently fitted regularized ideal point of each scene."""
    with torch.no_grad():
        a, b = coordinates(left), coordinates(right)
        direction = a - b
        direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(.1)
        mid = (a+b) / 2
        ref = coordinates(reference)
        current_gap = ((ref[:,:,None] - mid[:,None])*direction[:,None]).sum(-1)
        residual = scale*target_gap - current_gap
        matrix = direction @ direction.transpose(-2,-1)
        identity = torch.eye(matrix.shape[-1], device=matrix.device)
        # Solve the smaller edge-by-edge system. The ridge coefficient stays fixed across all scenes.
        weights = torch.linalg.solve((matrix + .25*identity).float(), residual.transpose(-2,-1).float())
        target = ref + weights.transpose(-2,-1) @ direction
    return F.smooth_l1_loss(coordinates(plans), target, beta=.10)


def trajectory_loss(pred,target):
    xy=F.smooth_l1_loss(pred[...,:2]/torch.tensor([3.,1.5], device=pred.device),target[...,:2]/torch.tensor([3.,1.5],device=pred.device),beta=.4)
    yaw=(1-(pred[...,2]-target[...,2]).cos()).mean()
    return xy+1.5*yaw
