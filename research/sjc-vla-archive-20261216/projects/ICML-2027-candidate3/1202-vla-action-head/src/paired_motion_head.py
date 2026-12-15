"""Predict original scores and baseline-relative failures for alternative continuous commands."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from action_head import mlp
from residual_motion import controls,deform
from tracking_geometry import load_vocabulary


def geometry(commands):
    """Physical features at eight half-second instants in the current ego frame."""
    trajectories=np.asarray(commands)[...,4::5,:]
    times=np.arange(1,9)*.5
    x,y,h=np.moveaxis(trajectories,-1,0)
    return np.stack([x/(10*times),y/(1+times),np.sin(h),np.cos(h),y/(1+np.abs(x))],axis=-1).astype(np.float32)


def physical_bank(ids):
    words=load_vocabulary()
    unique,locations=np.unique(ids,return_inverse=True)
    features=np.stack([geometry(deform(words[i],controls())).reshape(169,-1) for i in unique])
    return features,locations


def grid_edges():
    nodes=np.arange(169).reshape(13,13)
    left=np.r_[nodes[:-1,:].ravel(),nodes[:,:-1].ravel()]
    right=np.r_[nodes[1:,:].ravel(),nodes[:,1:].ravel()]
    incidence=np.zeros((len(left),169))
    incidence[np.arange(len(left)),left]=-1
    incidence[np.arange(len(right)),right]=1
    # Centered potentials solve min ||Dq-d||; pinning a chosen base costs only a shift.
    inverse=np.linalg.pinv(incidence).T
    return torch.from_numpy(left),torch.from_numpy(right),torch.from_numpy(inverse.astype(np.float32))


def picked(a,index):
    return a[torch.arange(len(a),device=a.device),index]


def joint_nll(values,base_gate,endpoint_gate,mask):
    bb=base_gate[:,None].long()
    category=(2*bb+endpoint_gate.long()).unsqueeze(-1)
    loss=-torch.log(values.clamp_min(1e-6)).gather(-1,category).squeeze(-1)
    return (loss*mask).sum()/mask.sum().clamp_min(1)


def joint_table(pb,pa,harm):
    both=pb-harm
    return torch.stack((1-pa-harm,pa-both,harm,both),dim=-1)


class PairedMotionHead(nn.Module):
    def __init__(self,components=16,width=96,worlds=12):
        super().__init__()
        self.width=width
        self.visual=nn.Sequential(nn.LayerNorm(1536),nn.Linear(1536,width),nn.LayerNorm(width))
        self.position=nn.Parameter(torch.randn(1,67,width)*.015)
        self.state=mlp(24,width,width)
        self.register_buffer('scale',torch.tensor([12.,3.,.3]*4+[1.]*4+[10.,3.,3.,3.]+[1.]*4))
        self.slot=nn.Parameter(torch.randn(1,8,width)*.03)
        self.compress=nn.MultiheadAttention(width,4,batch_first=True)
        self.snorm=nn.LayerNorm(width)
        self.global_state=nn.Sequential(mlp(4*width,2*width,width,.1),nn.LayerNorm(width))
        self.motion=nn.Sequential(mlp(40,2*width,width),nn.LayerNorm(width))
        self.attend=nn.MultiheadAttention(width,4,batch_first=True)
        self.merge=nn.Sequential(mlp(3*width,2*width,width,.1),nn.LayerNorm(width))
        self.node=nn.Linear(width,components+3)
        self.component_gate=nn.Linear(width,worlds)
        self.world_weight=nn.Linear(width,worlds)
        self.pair=nn.Sequential(mlp(3*width,width,3),nn.Linear(3,1))
        self.free_pair=mlp(3*width,width,4)
        self.edge=mlp(3*width,width,4)
        left,right,inverse=grid_edges()
        self.register_buffer('left',left);self.register_buffer('right',right);self.register_buffer('inverse',inverse)
        self.components=components

    def encode(self,prefix,aux,trajectories):
        tokens=self.visual(prefix.to(self.visual[1].weight.dtype))+self.position
        state=self.state((aux/self.scale).clamp(-12,12))
        slots=self.slot+state[:,None]
        keys=torch.cat((tokens,state[:,None]),1)
        slots=self.snorm(slots+self.compress(slots,keys,keys,need_weights=False)[0])
        scene=self.global_state(torch.cat((slots.mean(1),tokens[:,64],tokens[:,66],state),-1))
        motion=self.motion(trajectories)
        attended=self.attend(motion,slots,slots,need_weights=False)[0]
        nodes=self.merge(torch.cat((motion,attended,scene[:,None].expand_as(motion)),-1))
        node=self.node(nodes).float()
        return {'z':nodes,'raw':node[:,:,:self.components],'gate':node[:,:,self.components].sigmoid(),
                'expert':node[:,:,self.components+1],'best':node[:,:,self.components+2],
                's':self.component_gate(nodes).float().sigmoid(),'w':self.world_weight(scene).float().softmax(-1)}

    def risk(self,pred,b,graph=True):
        z=pred['z'];ref=picked(z,b)[:,None].expand_as(z)
        val=pred['gate'];pb=picked(val,b)[:,None]
        # The probability of harm at b itself is exactly zero for every estimator.
        mask=torch.ones_like(val).scatter_(1,b[:,None],0)
        lo=(pb-val).clamp_min(0)
        hi=torch.minimum(pb,1-val)
        symmetric=torch.cat([ref+z,(ref-z).abs(),ref*z],-1)
        h=lo+(hi-lo)*self.pair(symmetric).squeeze(-1).float().sigmoid()
        direct=joint_table(pb,val,h)
        jointfree=self.free_pair(torch.cat([ref,z,ref-z],-1)).float().softmax(-1)
        gates=pred['s'];mix=pred['w'][:,None]
        gb=picked(gates,b)[:,None]
        marginal=(gates*mix).sum(-1)
        pc=picked(marginal,b)[:,None]
        cut=((gb-gates).clamp_min(0)*mix).sum(-1)
        bern=(gb*(1-gates)*mix).sum(-1)
        risk={'absolute':1-val,'independent':pb*(1-val),'upper':hi,'lower':lo,
              'joint':h,'free':jointfree[:,:,2],'cut':cut,'bern':bern}
        answer={'table':direct,'free_table':jointfree,'cut_table':joint_table(pc,marginal,cut),
                'bern_table':joint_table(pc,marginal,bern),'mixture_marginal':marginal,'mask':mask}
        if graph:
            zl=z[:,self.left];zr=z[:,self.right]
            re=picked(z,b)[:,None].expand_as(zl)
            edge=self.edge(torch.cat([re,(zl+zr)*.5,zr-zl],-1)).float()
            prob=edge[:,:,:3].softmax(-1)
            signed=prob[:,:,2]-prob[:,:,0]
            plain=edge[:,:,3].tanh()
            with torch.autocast(device_type=z.device.type,enabled=False):
                integrated=signed@self.inverse
                unrestricted=plain@self.inverse
            for k,y in [('flow',integrated),('plain_flow',unrestricted)]:
                risk[k]=(y-picked(y,b)[:,None]).clamp(0.,1.)
            answer.update(edge=edge,plain=plain,signed=signed)
        answer['risk']={k:v*mask for k,v in risk.items()}
        return answer

    def losses(self,pred,risk,b,native,g,fitgate,expert,cols,recipe):
        out=pred['raw']
        mask=risk['mask']
        base=picked(fitgate,b)
        qtrue=native[:,:,cols].mean(-1)
        dist=expert-expert.min(-1,keepdim=True).values
        expert_prob=(-dist/.45).softmax(-1)
        best_prob=(qtrue/.055).softmax(-1)
        common=F.binary_cross_entropy_with_logits(out,native)+F.binary_cross_entropy(pred['gate'],g)
        common+=.3*(-expert_prob*pred['expert'].log_softmax(-1)).sum(-1).mean()
        common+=.3*(-best_prob*pred['best'].log_softmax(-1)).sum(-1).mean()
        # Every readout shares the same score, measured outcome, and neighboring finite differences.
        qnode=out.sigmoid()[:,:,cols].mean(-1)
        common+=2*F.mse_loss(qnode[:,self.right]-qnode[:,self.left],qtrue[:,self.right]-qtrue[:,self.left])
        harm=base[:,None]*(1-g)
        target=(base[:,None]*(g[:,self.left]-g[:,self.right]))
        categorical=target.long()+1
        edge=risk['edge']
        auxiliary=F.cross_entropy(edge[:,:,:3].reshape(-1,3),categorical.reshape(-1))
        auxiliary+=2*F.mse_loss(risk['plain'],target)
        auxiliary+=.6*F.mse_loss(risk['risk']['flow'],harm*mask)
        paired=joint_nll(risk['table'],base,g,mask)+joint_nll(risk['free_table'],base,g,mask)
        key='bern_table' if recipe=='bern' else 'cut_table'
        world=joint_nll(risk['free_table'] if recipe=='endpoint' else risk[key],base,g,mask)
        return common+.5*paired+.5*auxiliary+.7*world
