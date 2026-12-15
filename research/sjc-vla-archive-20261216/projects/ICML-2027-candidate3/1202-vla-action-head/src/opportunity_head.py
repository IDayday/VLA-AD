"""A visual planning head trained on joint safety, available progress, and realized progress."""
from dataclasses import asdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from action_head import mlp
from clean_head import CleanConfig,CleanHead

SCALES=(.5,.8,1.,1.3,2.)
OPPORTUNITIES=(2.,5.,10.)
R_EDGES=(0.,2.,5.,10.,20.,40.)
Z_KNOTS=(0.,.25,.5,.8,1.,1.3,2.,3.,6.)
READOUTS=('direct','free','joint','hist','independent','plugin','survival')
WEIGHTS=(5/12,5/14)


def native_targets(D,raw_gate,gate,R,rest,scale=1.,opportunity=5.):
    # Tensor convention [scene, action, version]. The threshold in the diagnostic
    # scoring rule is scale * opportunity, in metres.
    effective=torch.stack((D[:,:,0]*raw_gate[:,:,0],D[:,:,1]),dim=2)
    z=effective/R[:,None].clamp_min(1.e-7)
    ep=torch.where(R[:,None]<=opportunity,1.,(z/scale).clamp(max=1))
    weight=R.new_tensor(WEIGHTS)
    return rest+weight*gate*ep


class OpportunityHead(CleanHead):
    def __init__(self,geometry_file,device,width=128):
        cfg=CleanConfig(geometry='executed',readout='dense',probe_selection='topk',width=width)
        super().__init__(cfg,geometry_file,device)
        # Retain the ordinary VLM, history and physical-trajectory encoder used in the paired controls.
        del self.cheap,self.expert,self.gate,self.log_range,self.log_scale
        self.fuse=nn.Sequential(nn.LayerNorm(3*width),mlp(3*width,2*width,width,.12),nn.LayerNorm(width))
        self.register_buffer('r_edges',torch.tensor(R_EDGES),persistent=False)
        self.register_buffer('z_knots',torch.tensor(Z_KNOTS),persistent=False)
        self.register_buffer('metric_weight',torch.tensor(WEIGHTS),persistent=False)
        self.nr=len(R_EDGES)+1
        self.nz=len(Z_KNOTS)
        self.direct=nn.Sequential(mlp(width,4*width,width,.12),nn.LayerNorm(width),nn.Linear(width,2))
        self.rest=nn.Linear(width,2)
        self.free=nn.Sequential(mlp(width,2*width,width,.1),nn.Linear(width,2*len(SCALES)*len(OPPORTUNITIES)))
        self.scene_R=nn.Linear(width,2*self.nr)
        self.mean_R=nn.Linear(width,2)
        self.physical=nn.Linear(width,2*3)
        self.joint=nn.Linear(width,2*self.nr*(self.nz+1))
        self.hist=nn.Linear(width,2*(self.nr*self.nz+1))
        self.survival=nn.Linear(width,2*(len(SCALES)+2))
        self.to(device)

    def encode(self,prefix,aux,ids):
        visual,scene=self.context(prefix,aux)
        cmd,tracked=self.geometry(aux,ids)
        motion=self.motion(torch.cat([self.affine_features(cmd),self.affine_features(tracked)],dim=-1))
        view=self.cross(motion,visual,visual,need_weights=False)[0]
        return self.fuse(torch.cat([motion,view,scene[:,None].expand_as(view)],dim=-1)),scene

    def outputs(self,prefix,aux,ids,all_heads=True):
        h,scene=self.encode(prefix,aux,ids)
        b,n,d=h.shape
        out={'direct':self.direct(h).float(),'prior':self.prior(scene).float()}
        if not all_heads:return out
        out.update(rest=self.rest(h).float(),free=self.free(h).float().reshape(b,n,2,len(SCALES),len(OPPORTUNITIES)),
            scene_R=self.scene_R(scene).float().reshape(b,2,self.nr),mean_R=F.softplus(self.mean_R(scene).float())*20.,
            physical=self.physical(h).float().reshape(b,n,2,3),
            joint=self.joint(h).float().reshape(b,n,2,self.nr,self.nz+1),
            hist=self.hist(h).float().reshape(b,n,2,self.nr*self.nz+1),
            survival=self.survival(h).float().reshape(b,n,2,len(SCALES)+2))
        return out

    def masses(self,out):
        # The final category holds the complement of the safety-weighted mass.
        conditional=out['joint'].softmax(-1)[...,:self.nz]
        pr=out['scene_R'].softmax(-1)[:,None,:,:,None]
        shared=pr*conditional
        free=out['hist'].softmax(-1)[...,:-1].reshape_as(shared)
        independent=pr*shared.sum(-2,keepdim=True)
        return {'joint':shared,'hist':free,'independent':independent}

    def curve(self,mass,scale,u):
        if u not in R_EDGES:
            raise ValueError('The discrete head only resolves registered opportunity intervals')
        exempt=self.r_edges.new_tensor([e<=u for e in (*R_EDGES,float('inf'))],dtype=torch.bool)
        values=torch.where(exempt[:,None],1.,(self.z_knots/scale).clamp(max=1)[None])
        return (mass*values).sum((-1,-2))

    def decisions(self,out,scale=1.,u=5.):
        result={'direct':out['direct'].sigmoid()}
        if 'rest' not in out:return result
        rest=out['rest'].sigmoid()*(1-self.metric_weight)
        # The generic direct baseline has one output per training scale and cutoff.
        if u in OPPORTUNITIES:
            j=OPPORTUNITIES.index(u)
            k=np.searchsorted(SCALES,scale)
            if k<len(SCALES) and SCALES[k]==scale:
                result['free']=out['free'][...,k,j].sigmoid()
            elif 0<k<len(SCALES):
                t=(scale-SCALES[k-1])/(SCALES[k]-SCALES[k-1])
                result['free']=(1-t)*out['free'][...,k-1,j].sigmoid()+t*out['free'][...,k,j].sigmoid()
        for name,prob in self.masses(out).items():
            result[name]=rest+self.metric_weight*self.curve(prob,scale,u)
        physics=out['physical']
        dist=F.softplus(physics[...,0])*20.
        graw,G=physics[...,1:].sigmoid().unbind(-1)
        numerator=torch.stack((graw[:,:,0]*dist[:,:,0],dist[:,:,1]),dim=-1)
        R=out['mean_R'][:,None]
        ep=torch.where(R<=u,1.,(numerator/(R*scale).clamp_min(1.e-5)).clamp(max=1))
        result['plugin']=rest+self.metric_weight*G*ep
        if scale in SCALES and abs(u*scale-5.)<1.e-6:
            i=SCALES.index(scale)
            result['survival']=rest+self.metric_weight*out['survival'].softmax(-1)[...,i+2:].sum(-1)
        return result

    def fit_loss(self,prefix,aux,ids,gt,data,recipe):
        full=recipe.startswith('all')
        out=self.outputs(prefix,aux,ids,full)
        D,raw_gate,G,R,rest,native=(data[k] for k in ('D','raw_gate','gate','R','rest','native'))
        errors=(self.poses[None,:,:,:2]-gt[:,None,:,:2]).square().sum(-1).clamp_min(1.e-9).sqrt().mean(-1)
        expert=F.softmax(-errors/.6,-1)
        logprior=F.log_softmax(out['prior'],-1)
        imitation=-(expert*logprior).sum(-1).mean()
        loss=.45*imitation+F.binary_cross_entropy_with_logits(out['direct'],native)
        if full:
            true_free=torch.stack([torch.stack([native_targets(D,raw_gate,G,R,rest,s,u) for u in OPPORTUNITIES],dim=-1) for s in SCALES],dim=-2)
            loss=loss+F.binary_cross_entropy_with_logits(out['free'],true_free)
            norm_rest=(rest/(1-self.metric_weight)).clamp(0,1)
            loss=loss+.5*F.binary_cross_entropy_with_logits(out['rest'],norm_rest)
            rb=torch.bucketize(R.contiguous(),self.r_edges)
            loss=loss+.35*F.cross_entropy(out['scene_R'].flatten(0,1),rb.flatten())
            graw=out['physical'][...,1]
            gpost=out['physical'][...,2]
            loss=loss+.12*(F.mse_loss(out['mean_R']/20,R/20)+F.mse_loss(F.softplus(out['physical'][...,0]),D/20)
                           +F.binary_cross_entropy_with_logits(graw,raw_gate)+F.binary_cross_entropy_with_logits(gpost,G))
            effective=torch.stack((D[:,:,0]*raw_gate[:,:,0],D[:,:,1]),dim=-1)
            z=(effective/R[:,None].clamp_min(1.e-7)).clamp(0,Z_KNOTS[-1])
            z=torch.where(R[:,None]>0,z,0.)
            upper=torch.searchsorted(self.z_knots,z.contiguous(),right=True).clamp(1,self.nz-1)
            lower=upper-1
            wu=(z-self.z_knots[lower])/(self.z_knots[upper]-self.z_knots[lower])
            def sparse_loss(logp,k,offset):
                idx=(offset+lower).unsqueeze(-1)
                left=logp.gather(-1,idx).squeeze(-1)
                right=logp.gather(-1,(offset+upper).unsqueeze(-1)).squeeze(-1)
                return -(G*((1-wu)*left+wu*right)+(1-G)*logp[...,k]).mean()
            rslot=rb[:,None].expand_as(G).long()
            bins=rslot[...,None,None].expand(-1,-1,-1,1,self.nz+1)
            conditional=out['joint'].gather(-2,bins).squeeze(-2).log_softmax(-1)
            loss=loss+.45*sparse_loss(conditional,self.nz,0)
            loss=loss+.35*sparse_loss(out['hist'].log_softmax(-1),self.nr*self.nz,rslot*self.nz)
            # A fully general one-dimensional survival distribution uses the same
            # privileged rollouts and the fixed 5-m cutoff across all scale factors.
            one_dim=[]
            for s in SCALES:
                val=native_targets(D,raw_gate,G,R,rest,s,5./s)
                one_dim.append(((val-rest)/self.metric_weight).clamp(0,1))
            mass=[1-G,G-one_dim[0],*[a-b for a,b in zip(one_dim,one_dim[1:])],one_dim[-1]]
            soft=torch.stack(mass,-1).clamp_min(0)
            loss=loss-.3*(soft*out['survival'].log_softmax(-1)).sum(-1).mean()
            decisions=self.decisions(out)
            aux_curve=torch.stack([decisions[k] for k in ('joint','hist','survival')])
            loss=loss+.4*F.mse_loss(aux_curve,native[None].expand_as(aux_curve))
        if recipe.endswith('focused'):
            decisions=self.decisions(out)
            values=[v.mean(-1)+.025*logprior.gather(1,ids) for v in decisions.values()]
            policy=torch.stack([F.softmax(v/.06,-1) for v in values])
            realized=native.mean(-1)
            regret=realized.amax(-1)[None]-(policy*realized).sum(-1)
            loss=loss+2.5*regret.mean()
        return loss
