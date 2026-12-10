"""Within-scene local static correspondence, excluding unverified boxes."""
import torch
from torch.nn import functional as F

def paired_static_local_loss(memory,indices,mask,projector,temperature=.2):
    if memory.ndim!=3 or indices.ndim!=3 or indices.shape[-1]!=3 or mask.shape!=indices.shape[:2] or memory.shape[0]!=2*indices.shape[0]:raise ValueError('invalid paired shapes')
    if temperature<=0 or indices.dtype!=torch.long or bool((indices<0).any()) or bool((indices>=memory.shape[1]).any()):raise ValueError('invalid correspondence')
    n=indices.shape[0];row=torch.arange(n,device=memory.device)[:,None]
    syn=F.normalize(projector(memory[:n][row,indices[:,:,0]].float()),dim=-1)
    pos=F.normalize(projector(memory[n:][row,indices[:,:,1]].float()),dim=-1)
    neg=F.normalize(projector(memory[n:][row,indices[:,:,2]].float()),dim=-1)
    good=(syn*pos).sum(-1);bad=(syn*neg).sum(-1);m=mask.float();counts=m.sum(-1);valid=counts>0
    loss=(F.softplus((bad-good)/temperature)*m).sum(-1)/counts.clamp_min(1)
    accuracy=(((good>bad).float()+.5*(good==bad).float())*m).sum(-1)/counts.clamp_min(1)
    return (loss*valid).sum()/valid.float().sum().clamp_min(1),(accuracy*valid).sum()/valid.float().sum().clamp_min(1)
