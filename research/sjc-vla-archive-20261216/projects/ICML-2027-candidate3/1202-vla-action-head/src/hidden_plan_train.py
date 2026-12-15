"""Distil policy-conditioned incoming plan consequences into a frame-local driving readout."""
import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from action_head import mlp
from pack_labels import atomic_json
from policy_credit_panel import BASE
from policy_credit_train import Observed,Truth
from residual_panel import ROOT,read,sha
from train_head import atomic_checkpoint,seeded

MODES=('teacher_row','base_row','diagonal','soft_row','self_row','teacher_action','self_return','unary_return')
SEEDS=(1202,1203,1204,1205)
GRID=[(m,s) for s in SEEDS for m in MODES]
STRENGTH=.01*math.log(100.)


class Head(nn.Module):
    def __init__(self):
        super().__init__();w=128
        self.image=nn.Sequential(nn.LayerNorm(576),nn.Linear(576,w),nn.LayerNorm(w))
        self.action=nn.Sequential(mlp(52,w,w),nn.LayerNorm(w))
        self.state=nn.Sequential(mlp(24,w,w),nn.LayerNorm(w))
        self.score=nn.Sequential(mlp(3*w,2*w,w,.1),nn.Linear(w,1))
        nn.init.zeros_(self.score[-1].weight);nn.init.zeros_(self.score[-1].bias)
        self.register_buffer('scale',torch.tensor([24.,8.,1.]*4+[1.]*4+[12.,4.,4.,4.]+[1.]*4),persistent=False)

    def forward(self,feature,motion,aux):
        phys=feature[:,:,576:].float().clone();phys[:,:,10]/=10.
        p=self.action(torch.cat([motion,phys],-1));x=self.image(feature[:,:,:576].float())
        st=self.state((aux/self.scale).clamp(-12,12))[:,None]
        local=x+p+st
        return self.score(torch.cat((x,p+st,local-local.mean(1,keepdim=True)),-1)).squeeze(-1).float()


def load_aux(obs,split,device):
    data=ROOT/'cache/corpus-v1'/split
    ix={t:i for i,t in enumerate(np.load(data/'tokens.npy'))}
    src=np.load(data/'aux.npy',mmap_mode='r')[[ix[t] for t in obs.tokens]]
    return torch.as_tensor(src,device=device)


@torch.inference_mode()
def estimates(net,obs,aux,indices):
    net.eval();result=[]
    for j in range(0,len(indices),64):
        i=indices[j:j+64]
        with torch.autocast('cuda',dtype=torch.bfloat16):z=net(obs.feature[i],obs.motion[obs.ids[i]],aux[i])
        result.append(z.sigmoid())
    return torch.cat(result)


def legacy_actions(base,pairs,ec):
    q=base.detach().cpu().numpy().astype(np.float64);e=pairs.cpu().numpy();actions=q.argmax(1)
    for start in range(0,len(e),256):
        part=e[start:start+256];m=ec[start:start+len(part)].cpu().numpy()
        mapping=(q[part[:,1],None,:]+STRENGTH*m).argmax(2)
        for (a,b),r in zip(part,mapping,strict=True):actions[b]=r[actions[a]]
    return torch.as_tensor(actions,device=base.device)


def train(a):
    mode,seed=GRID[16*(a.wave-1)+a.rank];dev=torch.device('cuda:0')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    obs=Observed(BASE/('fixture' if a.fixture else 'TRAIN'),dev);aux=load_aux(obs,'TRAIN',dev)
    truth=Truth(BASE/('learning-fixture' if a.fixture else 'learning'),obs,dev,a.fixture)
    indices=torch.as_tensor(truth.fit,device=dev);src=obs.base[indices];edges=truth.pair
    stateful=legacy_actions(src,edges,truth.ec);plain=src.argmax(1)
    family=a.out/f'{mode}-s{seed}';family.mkdir(parents=True,exist_ok=True)
    ident={'mode':mode,'seed':seed,'source':obs.proof,'native':truth.proof,'fit':len(indices),'edges':len(edges),
           'epochs':a.epochs,'batch':a.batch,'strength':STRENGTH,'code':sha(Path(__file__))}
    if (family/'PASS.json').exists():
        if read(family/'PASS.json')['identity']!=ident:raise ValueError('Training grid modified')
        return
    seeded(seed);net=Head().to(dev);opt=torch.optim.AdamW(net.parameters(),lr=4e-4,weight_decay=.03)
    steps=math.ceil(len(edges)/a.batch)*a.epochs;warm=max(1,min(160,steps//14))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:(1+k)/warm if k<warm else .12+.88*(1+math.cos(math.pi*(k-warm)/max(1,steps-warm)))/2)
    hist=[];refresh=[];first=0;resume=family/'resume.pt'
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=False)
        if state['identity']!=ident:raise ValueError('Incompatible history target on resume')
        net.load_state_dict(state['model']);opt.load_state_dict(state['opt']);sched.load_state_dict(state['sched'])
        hist=state['hist'];refresh=state['refresh'];first=state['epoch']
    for e in range(first,a.epochs):
        # Self-generated targets are discrete deterministic actions of the last complete snapshot.
        # No held source or future frame is an input to the single-frame policy.
        if mode in ('self_row','self_return'):
            before=(src+STRENGTH*estimates(net,obs,aux,indices)).argmax(1)
        else:before=plain
        refresh.append(float((before[edges[:,0]]!=stateful[edges[:,0]]).float().mean()))
        seeded(seed+7919*e);net.train();tally=torch.zeros((),device=dev);tau=.04-.02*e/max(1,a.epochs-1)
        for pick in torch.randperm(len(edges),device=dev).split(a.batch):
            pair=edges[pick];left,right=pair[:,0],pair[:,1];r=indices[right];bidx=torch.arange(len(pick),device=dev)
            with torch.autocast('cuda',dtype=torch.bfloat16):logit=net(obs.feature[r],obs.motion[obs.ids[r]],aux[r])
            ref=src[right];table=truth.ec[pick]
            if mode=='diagonal':wanted=table.diagonal(dim1=1,dim2=2).float()
            elif mode=='soft_row':wanted=((src[left]/.025).softmax(-1)[:,None,:]@table.float())[:,0]
            elif mode in ('teacher_row','teacher_action'):wanted=table[bidx,stateful[left]].float()
            else:wanted=table[bidx,before[left]].float()
            if mode in ('teacher_action','self_return','unary_return'):
                pred=((ref+STRENGTH*logit.sigmoid())/tau).log_softmax(1)
                if mode=='teacher_action':
                    teacher=((ref+STRENGTH*wanted)/tau).softmax(1)
                    loss=-(teacher*pred).sum(1).mean()
                else:
                    u=truth.y[right,:,1]
                    dest=u if mode=='unary_return' else .875*u+.125*truth.g[right]*wanted
                    prob=pred.exp();kl=(prob*(pred-(ref/tau).log_softmax(1))).sum(1)
                    loss=-(prob*dest).sum(1).mean()+.008*kl.mean()
            else:loss=F.binary_cross_entropy_with_logits(logit,wanted)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.0)
            opt.step();sched.step();tally+=loss.detach()*len(pick)
        val=float(tally/len(edges))
        if not np.isfinite(val):raise FloatingPointError('Invalid latent-history objective')
        hist.append(val);print(mode,seed,e+1,val,refresh[-1],flush=True)
        if (e+1)%8==0:atomic_checkpoint(resume,{'model':net.state_dict(),'opt':opt.state_dict(),'sched':sched.state_dict(),'epoch':e+1,
                                   'hist':hist,'refresh':refresh,'identity':ident})
    ck=family/'head.pt';atomic_checkpoint(ck,{'model':net.state_dict(),'identity':ident})
    ev=torch.as_tensor(truth.evaluation,device=dev);prob=estimates(net,obs,aux,ev).cpu().numpy()
    out=family/'evaluation.npz';np.savez_compressed(out,index=truth.evaluation,token=obs.tokens[truth.evaluation],probability=prob)
    atomic_json(family/'PASS.json',{'status':'PASS','identity':ident,'weights_sha':sha(ck),'pred_sha':sha(out),'loss':hist,'prior_disagreement':refresh})


def launch(a):
    slots=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(slots)!=16 or len(set(slots))!=16:raise ValueError('16 actual GPU ranks required')
    jobs=[]
    for rank,slot in enumerate(slots):
        log=(a.out/f'wave-{a.wave}-rank-{rank:02d}.log').open('a')
        jobs.append((subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(rank)],
                    env={**os.environ,'CUDA_VISIBLE_DEVICES':slot},stdout=log,stderr=subprocess.STDOUT),log))
    codes=[]
    for job,log in jobs:codes.append(job.wait());log.close()
    if any(codes):raise RuntimeError(f'History distillation failed {codes}')
    assigned=GRID[16*(a.wave-1):16*a.wave]
    atomic_json(a.out/f'wave-{a.wave}-PASS.json',{'status':'PASS','physical_ranks':16,'fits':{f'{m}-s{s}':sha(a.out/f'{m}-s{s}'/'PASS.json') for m,s in assigned}})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--wave',type=int,default=1,choices=(1,2))
    p.add_argument('--fixture',action='store_true');p.add_argument('--rank',type=int);p.add_argument('--epochs',type=int,default=32)
    p.add_argument('--batch',type=int,default=96);a=p.parse_args();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    train(a) if a.rank is not None else launch(a)
