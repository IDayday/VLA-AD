"""Train a frame-local VLA readout against singleton and cross-frame driving returns."""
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
from policy_credit_panel import BASE,PANEL
from residual_panel import ROOT,read,sha
from tracking_geometry import load_vocabulary
from train_head import atomic_checkpoint,seeded

RECIPES=('noec','slot','matched','random','frozen_in','frozen_both','incoming','incoming2','outgoing','joint')
SEEDS=(1202,1203,1204)
GRID=[(recipe,seed) for seed in SEEDS for recipe in RECIPES]+[('incoming',1205),('joint',1205)]


class CreditHead(nn.Module):
    def __init__(self):
        super().__init__()
        w=128
        self.visual=nn.Sequential(nn.LayerNorm(576),nn.Linear(576,w),nn.LayerNorm(w))
        self.action=nn.Sequential(mlp(52,w,w),nn.LayerNorm(w))
        self.context=nn.Sequential(mlp(w*3,w*2,w,.1),nn.LayerNorm(w))
        self.return_delta=nn.Linear(w,1)
        nn.init.zeros_(self.return_delta.weight);nn.init.zeros_(self.return_delta.bias)
        self.native=nn.Linear(w,10)

    def forward(self,features,motion):
        visual=self.visual(features[:,:,:576].float())
        factor=features[:,:,576:].float().clone()
        factor[:,:,10]=factor[:,:,10]/10.
        physical=self.action(torch.cat((motion,factor),-1))
        h=visual+physical
        center=h.mean(1,keepdim=True).expand_as(h)
        latent=self.context(torch.cat((visual,physical,h-center),-1))
        delta=.18*self.return_delta(latent).float().tanh().squeeze(-1)
        return delta,self.native(latent).float()


def motion_features():
    p=load_vocabulary()[:,4::5]
    x,y,h=np.moveaxis(p,-1,0);t=np.arange(1,9)*.5
    return np.stack([x/(10*t),y/(1+t),np.sin(h),np.cos(h),y/(1+np.abs(x))],-1).reshape(len(p),40).astype(np.float32)


class Observed:
    def __init__(self,folder,device):
        proof=read(folder/'PASS.json')
        if proof['contains_outcomes'] or proof['menu_sha256']!=sha(folder/'menu.npz'):raise ValueError('Changed frozen candidate observations')
        with np.load(folder/'menu.npz') as z:self.tokens=z['token'];self.base=torch.as_tensor(z['base'],device=device);self.ids=torch.as_tensor(z['ids'].astype(np.int64),device=device)
        self.motion=torch.as_tensor(motion_features(),device=device)
        self.feature=torch.empty((len(self.tokens),64,588),dtype=torch.float16,device=device)
        found=set()
        for r in range(proof['world']):
            root=folder/f'rank-{r:02d}'
            rank=read(root/'PASS.json')
            if rank['menu_sha256']!=sha(root/'menu.npz'):raise ValueError('Invalid causal feature shard')
            with np.load(root/'menu.npz') as z:ix=z['indices']
            src=np.load(root/'features.npy',mmap_mode='c')
            if len(ix)!=len(src) or src.shape[1:]!=(64,588) or found.intersection(ix):raise ValueError('Feature destination mismatch')
            self.feature[torch.as_tensor(ix,device=device)]=torch.as_tensor(src,device=device);found.update(ix.tolist())
        if len(found)!=len(self.tokens):raise ValueError('Missing observations')
        self.proof=sha(folder/'PASS.json')

    def readout(self,net,index):
        return net(self.feature[index],self.motion[self.ids[index]])


class Truth:
    def __init__(self,source,obs,device,smoke=False):
        proof=read(source/'PASS.json')
        if proof['sha256']!=sha(source/'feedback.npz'):raise ValueError('Unverified training feedback')
        with np.load(source/'feedback.npz') as z:
            if not np.array_equal(obs.tokens,z['token']):raise ValueError('Training observations and native labels differ')
            self.fit=np.arange(len(obs.tokens)) if smoke else np.flatnonzero(z['role']=='fit')
            self.evaluation=np.arange(len(obs.tokens)) if smoke else np.flatnonzero(z['role']!='fit')
            use=np.isin(z['edges'][:,1],self.fit)
            inv=np.full(len(obs.tokens),-1,dtype=np.int64);inv[self.fit]=np.arange(len(self.fit))
            edge=inv[z['edges'][use]]
            if (edge<0).any():raise ValueError('An edge connects held and fitted source recordings')
            self.pair=torch.as_tensor(edge,device=device)
            self.ec=torch.as_tensor(np.unpackbits(z['bits'][use],axis=1).reshape(-1,64,64).astype(bool),device=device)
            self.align=torch.as_tensor(z['matched_previous'][use].astype(np.int64),device=device)
            self.y=torch.as_tensor(z['unary'][self.fit],device=device)
            self.factors=torch.as_tensor(z['fields'][self.fit],device=device)
            self.g=torch.as_tensor(z['gate'][self.fit],device=device)
            self.has=torch.as_tensor(z['incoming'][self.fit].astype(np.float32),device=device)
        self.proof=proof['sha256']


def temporal_credit(kind,ec,gate,left,right,ref_l,ref_r,alignment):
    # Include the actual current action's post-filter gate for every pair.
    table=ec.float()*gate[:,None,:]
    if kind=='slot':return (right*table.diagonal(dim1=1,dim2=2)).sum(-1)
    if kind=='matched':
        g=table.gather(1,alignment[:,None,:]).squeeze(1)
        return (right*g).sum(-1)
    if kind=='random':
        perm=torch.rand_like(right).argsort(1);listed=table.gather(2,perm[:,:,None])[:,:,0]
        return (left*right.gather(1,perm)*listed).sum(-1)*right.shape[1]
    def payoff(a,b):return (a[:,None,:]@table@b[:,:,None])[:,0,0]
    if kind=='frozen_in':return payoff(ref_l,right)
    if kind=='frozen_both':return payoff(left,ref_r)+payoff(ref_l,right)-payoff(ref_l,ref_r)
    if kind in ('incoming','incoming2'):
        value=payoff(left.detach(),right)
        return value if kind=='incoming' else 2*value-value.detach()
    if kind=='outgoing':return payoff(left,right.detach())
    if kind=='joint':return payoff(left,right)
    raise ValueError(kind)


@torch.inference_mode()
def responses(net,obs,indices,device):
    net.eval();parts=[]
    for start in range(0,len(indices),64):
        batch=torch.as_tensor(indices[start:start+64],device=device)
        with torch.autocast('cuda',dtype=torch.bfloat16):delta,_=obs.readout(net,batch)
        parts.append(delta.cpu().numpy())
    return np.concatenate(parts)


def fit(a,rank):
    recipe,seed=GRID[(a.wave-1)*16+rank];device=torch.device('cuda:0')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    source=BASE/('fixture' if a.smoke else 'TRAIN')
    obs=Observed(source,device)
    target=Truth(BASE/('learning-fixture' if a.smoke else 'learning'),obs,device,a.smoke)
    out=a.out/f'{recipe}-s{seed}';out.mkdir(parents=True,exist_ok=True)
    identity={'recipe':recipe,'seed':seed,'source':obs.proof,'native':target.proof,'implementation':sha(Path(__file__)),
              'epochs':a.epochs,'batch':a.batch,'fitted_nodes':len(target.fit),'fitted_edges':len(target.pair)}
    if (out/'PASS.json').is_file():
        if read(out/'PASS.json')['identity']!=identity:raise ValueError('Incompatible fit')
        return
    seeded(seed);net=CreditHead().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=4e-4,weight_decay=.03)
    fit_idx=torch.as_tensor(target.fit,device=device)
    steps=math.ceil(len(fit_idx)/a.batch);total=steps*a.epochs
    warm=max(1,min(160,total//14))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:(k+1)/warm if k<warm else .12+.88*(1+math.cos(math.pi*(k-warm)/max(1,total-warm)))/2)
    mratio=len(target.pair)/len(target.fit)
    history=[];resume=out/'resume.pt';start_epoch=0
    if resume.exists():
        x=torch.load(resume,map_location='cpu',weights_only=False)
        if x['identity']!=identity:raise ValueError('Changed parameters during resume')
        net.load_state_dict(x['model']);opt.load_state_dict(x['optimizer']);sched.load_state_dict(x['lr'])
        history=x['history'];start_epoch=x['epoch']
    for e in range(start_epoch,a.epochs):
        seeded(seed+e*7919);net.train();loss_sum=torch.zeros((),device=device)
        tau=.05+(.025-.05)*e/max(a.epochs-1,1)
        for ix in torch.randperm(len(fit_idx),device=device).split(a.batch):
            batch=fit_idx[ix];partner=torch.randint(len(target.pair),(len(ix),),device=device)
            edge=target.pair[partner];li=fit_idx[edge[:,0]];ri=fit_idx[edge[:,1]]
            # The same forward exposure is used in each recipe, including unary controls.
            all_rows=torch.cat((batch,li,ri))
            with torch.autocast('cuda',dtype=torch.bfloat16):d,aux=obs.readout(net,all_rows)
            dl,dp,dn=d.split(len(ix))
            ref=obs.base[batch]
            q=(ref+dl)/tau;logp=q.log_softmax(-1);prob=logp.exp()
            true=target.y[ix]
            utility=.4*true[:,:,0]+.6*true[:,:,1]
            if recipe!='noec':utility=utility-.075*target.has[ix,None]*true[:,:,1]
            objective=(prob*utility).sum(-1).mean()
            if recipe!='noec':
                al=(obs.base[li]+dp).div(tau).softmax(-1);ar=(obs.base[ri]+dn).div(tau).softmax(-1)
                default_l=obs.base[li].div(tau).softmax(-1);default_r=obs.base[ri].div(tau).softmax(-1)
                credit=temporal_credit(recipe,target.ec[partner],target.g[edge[:,1]],al,ar,default_l,default_r,target.align[partner])
                objective=objective+.075*mratio*credit.mean()
            kl=(prob*(logp-(ref/tau).log_softmax(-1))).sum(-1).mean()
            target_aux=torch.cat([target.factors[ix],true],-1)
            loss=-objective+.008*kl+.12*F.binary_cross_entropy_with_logits(aux[:len(ix)],target_aux)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step();sched.step();loss_sum+=loss.detach()*len(ix)
        val=float(loss_sum/len(fit_idx))
        if not math.isfinite(val):raise FloatingPointError('Nonfinite temporal policy objective')
        history.append(val);print(recipe,seed,e+1,val,flush=True)
        if (e+1)%8==0:
            atomic_checkpoint(resume,{'identity':identity,'model':net.state_dict(),'optimizer':opt.state_dict(),
                           'lr':sched.state_dict(),'history':history,'epoch':e+1})
    ckpt=out/'head.pt';atomic_checkpoint(ckpt,{'identity':identity,'model':net.state_dict()})
    pred=out/'evaluation.npz';delta=responses(net,obs,target.evaluation,device)
    np.savez_compressed(pred,token=obs.tokens[target.evaluation],index=target.evaluation,delta=delta)
    atomic_json(out/'PASS.json',{'status':'PASS','identity':identity,'weights_sha':sha(ckpt),'pred_sha':sha(pred),'history':history})


def launch(a):
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(devices)!=16 or len(set(devices))!=16:raise ValueError('A real 16-rank assignment is required')
    jobs=[]
    for r,dev in enumerate(devices):
        log=(a.out/f'wave-{a.wave}-rank-{r:02d}.log').open('a')
        cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),*sys.argv[1:],'--rank',str(r)]
        jobs.append((subprocess.Popen(cmd,env={**os.environ,'CUDA_VISIBLE_DEVICES':dev},stdout=log,stderr=subprocess.STDOUT),log))
    codes=[]
    for job,log in jobs:codes.append(job.wait());log.close()
    if any(codes):raise RuntimeError(f'Policy credit fits failed {codes}')
    assigned=GRID[(a.wave-1)*16:a.wave*16]
    atomic_json(a.out/f'wave-{a.wave}-PASS.json',{'status':'PASS','wave':a.wave,'fits':[(k,s,sha(a.out/f'{k}-s{s}'/'PASS.json')) for k,s in assigned]})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--rank',type=int)
    p.add_argument('--smoke',action='store_true');p.add_argument('--wave',default=1,type=int,choices=(1,2))
    p.add_argument('--epochs',type=int,default=32);p.add_argument('--batch',type=int,default=96)
    a=p.parse_args();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    launch(a) if a.rank is None else fit(a,a.rank)
