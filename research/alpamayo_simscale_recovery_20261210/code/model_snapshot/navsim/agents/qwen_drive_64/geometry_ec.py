"""Learn plan compatibility from observed ego state and proposed motion only."""
import torch
from torch import nn
from torch.nn import functional as F


THRESHOLDS = (.7, .5, .1, .1)
FEATURE_DIM = 304


def wrap(value):
    return torch.atan2(value.sin(), value.cos())


def profile(poses, ego, origin):
    xy = torch.cat([torch.zeros_like(poses[:, :1, :2]), poses[..., :2]], 1)
    yaw = torch.cat([torch.zeros_like(poses[:, :1, 2]), poses[..., 2]], 1)
    yaw = torch.cat([yaw[:, :1], wrap(torch.diff(yaw, dim=1)).cumsum(1)], 1)
    c, s = origin[:, 2].cos(), origin[:, 2].sin()
    def rotate(v):
        return torch.stack([c[:, None]*v[..., 0]-s[:, None]*v[..., 1],
                            s[:, None]*v[..., 0]+c[:, None]*v[..., 1]], -1)
    velocity = torch.cat([ego[:, None, :2], torch.diff(xy, dim=1)/.5], 1)
    acceleration = torch.cat([ego[:, None, 2:4], torch.diff(velocity, dim=1)/.5], 1)
    jerk = torch.cat([torch.zeros_like(acceleration[:, :1]), torch.diff(acceleration, dim=1)/.5], 1)
    initial_rate = (ego[:, 3]/(ego[:, :2].norm(dim=-1)+.1)).clamp(-2,2)
    yaw_rate = torch.cat([initial_rate[:, None], torch.diff(yaw, dim=1)/.5], 1)
    yaw_acceleration = torch.cat([torch.zeros_like(yaw_rate[:, :1]), torch.diff(yaw_rate, dim=1)/.5], 1)
    xy = rotate(xy)+origin[:, None, :2]
    yaw = yaw+origin[:, None, 2]
    return torch.cat([xy/50., yaw.sin()[..., None], yaw.cos()[..., None],
        rotate(velocity)/20., rotate(acceleration)/5., rotate(jerk)/10.,
        yaw_rate[..., None], yaw_acceleration[..., None]/2.], -1)


def motion_pair_features(current, previous, current_ego, previous_ego, origin, delta):
    current = profile(current, current_ego, torch.zeros_like(origin))[:, :8]
    old = profile(previous, previous_ego, origin)
    u = (torch.arange(8, device=delta.device)[None]*.5+delta[:, None])/.5
    index = u.floor().long().clamp(0,7)
    alpha = (u-index).clamp(0,1)[..., None]
    lo = torch.gather(old,1,index[..., None].expand(-1,-1,12))
    hi = torch.gather(old,1,(index+1)[..., None].expand(-1,-1,12))
    old = lo+(hi-lo)*alpha
    rms = torch.stack([
        ((current[..., 6:8].norm(dim=-1)-old[..., 6:8].norm(dim=-1))*5.).square().mean(-1).sqrt()/.7,
        ((current[..., 8:10].norm(dim=-1)-old[..., 8:10].norm(dim=-1))*10.).square().mean(-1).sqrt()/.5,
        (current[..., 10]-old[..., 10]).square().mean(-1).sqrt()/.1,
        ((current[..., 11]-old[..., 11])*2.).square().mean(-1).sqrt()/.1],-1)
    scale = torch.tensor([20.,20.,5.,5.],device=current.device)
    return torch.cat([current.flatten(1),old.flatten(1),(current-old).flatten(1),
        rms.log1p().clamp(max=8),current_ego/scale,previous_ego/scale,
        origin/torch.tensor([50.,50.,1.],device=origin.device),delta[:,None]],-1)


class GeometryECExpert(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.LayerNorm(FEATURE_DIM),nn.Linear(FEATURE_DIM,512),
            nn.GELU(),nn.Linear(512,256),nn.GELU(),nn.Linear(256,128),nn.GELU(),nn.Linear(128,5))

    def forward(self, features):
        out = self.network(features.float())
        return dict(ec_logits=out[...,0],normalized_log_RMS=F.softplus(out[...,1:]))
