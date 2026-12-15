"""Add a matched 32-token camera read to the fixed spatial proposal representations."""
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from action_head import mlp
from residual_panel import ROOT,read,sha

MODES=('front','sides','panorama','swapped')
SEEDS=(1202,1203,1204,1205)


class CameraBank:
    def __init__(self,split,tokens,device,mode):
        origin=ROOT/'cache'/('corpus-v1' if mode=='front' else 'multiview-corpus')/split
        proof=origin/'complete.json'
        if read(proof)['status']!='PASS':raise ValueError('Incomplete frozen VLA camera features')
        token=np.load(origin/'tokens.npy');idx={t:i for i,t in enumerate(token)};order=[idx[t] for t in tokens]
        source=np.load(origin/'prefix.npy',mmap_mode='r')
        self.array=torch.empty((len(order),32,1536),device=device,dtype=torch.float16)
        for start in range(0,len(order),384):
            ix=order[start:start+384];grid=torch.as_tensor(source[ix,:64],device=device).reshape(-1,8,8,1536)
            if mode in ('front','panorama'):patches=grid.reshape(-1,8,4,2,1536).float().mean(3).half()
            else:
                patches=torch.cat((grid[:,:,:2],grid[:,:,6:]),dim=2)
                if mode=='swapped':
                    # Reorder within this observed panorama using a fixed hash of its VLM content.
                    # The ordering is independent of simulator labels and includes no recording identifier.
                    fingerprints=grid[:,0,0,:16].detach().cpu().contiguous().numpy()
                    perm=[np.random.default_rng(int.from_bytes(hashlib.blake2b(row.tobytes(),digest_size=8).digest(),'little')).permutation(32) for row in fingerprints]
                    pos=torch.as_tensor(np.stack(perm),device=device)
                    patches=patches.reshape(-1,32,1536).gather(1,pos[:,:,None].expand(-1,-1,1536))
            self.array[start:start+len(ix)]=patches.reshape(-1,32,1536)
        self.proof=sha(proof)


class SideHead(nn.Module):
    def __init__(self):
        super().__init__()
        w=128
        self.visual=nn.Sequential(nn.LayerNorm(576),nn.Linear(576,w),nn.LayerNorm(w))
        self.motion=nn.Sequential(mlp(52,w,w),nn.LayerNorm(w))
        self.camera=nn.Sequential(nn.LayerNorm(1536),nn.Linear(1536,w))
        self.position=nn.Parameter(torch.randn(1,32,w)*.02)
        self.cross=nn.MultiheadAttention(w,4,batch_first=True)
        self.ag=nn.LayerNorm(w)
        self.mix=nn.Sequential(mlp(3*w,2*w,w,.1),nn.LayerNorm(w))
        self.delta=nn.Linear(w,1);nn.init.zeros_(self.delta.weight);nn.init.zeros_(self.delta.bias)
        self.native=nn.Linear(w,10)

    def forward(self,feature,motion,camera):
        visual=self.visual(feature[:,:,:576].float())
        factors=feature[:,:,576:].float().clone();factors[:,:,10]/=10
        physical=self.motion(torch.cat([motion,factors],-1))
        field=self.camera(camera.float())+self.position
        z=visual+physical
        grounded=self.ag(z+self.cross(z,field,field,need_weights=False)[0])
        hidden=self.mix(torch.cat((visual,physical,grounded-grounded.mean(1,keepdim=True)),dim=-1))
        return .18*self.delta(hidden).float().tanh().squeeze(-1),self.native(hidden).float()
