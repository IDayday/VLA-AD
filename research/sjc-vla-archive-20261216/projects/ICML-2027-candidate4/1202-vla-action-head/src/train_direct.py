"""Train single-plan policies with exactly matched four-cell feedback and save deployable checkpoints."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from action_head import selected_edges,edge_gaps
from direct_actor import DirectActor,trajectory_loss,coordinates,difference_projection,individual_gaps,bounded_supervision,scene_ridge_loss
from train_data import Corpus,utilities


def dump(path,data):
    tmp=path.with_name(path.name+'.pending');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def autocast(device,enabled):
    return torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=enabled and device.type=='cuda')


def one_step(model,batch,db,args):
    scenes,ids,labels=batch;pairs=len(scenes);flat=scenes.flatten()
    state=db.aux[flat];mask=db.mask[flat];gt=db.gt[flat];z=db.z[flat].float()
    image=model.image_tokens(z);plan=model.from_encoded(image,mask,state)
    q,_,_=utilities(labels,db.has_v1,args.v1_weight)
    paths=db.poses[ids]
    distance=(coordinates(paths)[:,None]-coordinates(gt).reshape(pairs,2,1,-1)).square().sum(-1).sqrt()
    # A near-expert tie-break anchors absolute behavior while the four-cell preference labels themselves use only simulated outcomes.
    winner=(q-args.teacher_regularization*distance).argmax(-1)
    teacher=paths[torch.arange(pairs,device=plan.device)[:,None],winner].reshape(-1,8,3)
    bc=trajectory_loss(plan,gt);distill=trajectory_loss(plan,teacher)
    base=bc if args.mode=='bc' else (1-args.teacher_weight)*bc+args.teacher_weight*distill
    if args.mode in ('bc','distill','ego_distill'):return base,(bc,distill,base*0)
    left,right=selected_edges(q,args.local_slots,args.edges)
    attr=torch.arange(pairs,device=plan.device)[:,None];a=paths[attr,left];b=paths[attr,right]
    target=edge_gaps(q,left,right)
    if args.mode=='ridge':
        # Keep the reference winner, observed directions, labels and the total number of scene exposures fixed.
        with torch.autocast(device_type=plan.device.type, enabled=False):
            ridge = scene_ridge_loss(plan.reshape(pairs,2,8,3),teacher.reshape(pairs,2,8,3),a,b,target,args.projection_scale)
        return base+args.pair_weight*ridge,(bc,distill,ridge)
    mean_ego=state.reshape(pairs,2,24).mean(1,keepdim=True).expand(-1,2,-1).reshape(-1,24)
    common=model.from_encoded(image,mask,mean_ego).reshape(pairs,2,8,3)
    local=bounded_supervision(individual_gaps(common,a,b),target,args.projection_scale)
    if args.mode=='within':return base+args.pair_weight*local,(bc,distill,local)
    if args.mode=='unmatched_vision':
        # Derange only the secondary right-end observation; the factual losses and the sampled labels stay identical.
        order=torch.arange(pairs,device=plan.device).roll(1)*2+1
        fake=model.from_encoded(image[order],mask[order],mean_ego[1::2]);common=torch.stack((common[:,0],fake),dim=1)
    if args.mode=='factual_cross':common=plan.reshape(pairs,2,8,3)
    cross=bounded_supervision(difference_projection(common,a,b),target[:,0]-target[:,1],args.projection_scale)
    pair_loss=(1-args.cross_fraction)*local+args.cross_fraction*cross
    return base+args.pair_weight*pair_loss,(bc,distill,pair_loss)


@torch.inference_mode()
def predict(model,db,batch_size,use_amp=True):
    model.eval();out=[]
    for l in range(0,db.size,batch_size):
        sl=slice(l,l+batch_size)
        with autocast(db.device,use_amp):plan=model(db.z[sl].float(),db.mask[sl],db.aux[sl])
        out.append(plan.float().cpu().numpy())
    return np.concatenate(out,axis=0)


def main():
    p=argparse.ArgumentParser();p.add_argument('--corpus',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--mode',choices=['bc','distill','within','matched','unmatched_vision','factual_cross','ego_distill','ridge'],required=True)
    p.add_argument('--steps',type=int,default=800);p.add_argument('--pairs',type=int,default=32);p.add_argument('--vocab',type=int,default=2048);p.add_argument('--width',type=int,default=128);p.add_argument('--depth',type=int,default=2);p.add_argument('--local-slots',type=int,default=64);p.add_argument('--global-slots',type=int,default=32);p.add_argument('--edges',type=int,default=16)
    p.add_argument('--seed',type=int,default=270404);p.add_argument('--pair-weight',type=float,default=.2);p.add_argument('--teacher-weight',type=float,default=.45);p.add_argument('--teacher-regularization',type=float,default=.1);p.add_argument('--v1-weight',type=float,default=.5);p.add_argument('--projection-scale',type=float,default=.75);p.add_argument('--cross-fraction',type=float,default=.65)
    p.add_argument('--lr',type=float,default=.0005);p.add_argument('--init',type=Path);p.add_argument('--no-amp',action='store_true');p.add_argument('--device',default='cuda');p.add_argument('--eval-interval',type=int,default=0)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1);torch.manual_seed(args.seed);device=torch.device(args.device)
    if device.type=='cuda':torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision('high');gpu= str(torch.cuda.get_device_name()) if device.type=='cuda' else str(device)
    train=Corpus(args.corpus,'TRAIN',device,action_count=args.vocab);dev=Corpus(args.corpus,'TUNE',device,with_labels=False)
    if args.v1_weight and not train.has_v1:raise ValueError('v1 training labels are required by this recipe')
    spec=dict(width=args.width,ego_only=args.mode=='ego_distill',depth=args.depth);model=DirectActor(**spec).to(device)
    if args.init is not None:
        parent=torch.load(args.init,map_location='cpu',weights_only=True);model.load_state_dict(parent['state_dict'],strict=True)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.015)
    rng=torch.Generator(device=device).manual_seed(args.seed+101)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    source_hash={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in ['action_head.py','direct_actor.py','train_direct.py','train_data.py']}
    info=dict(config=config,training=train.info,development=dev.info,device=gpu,torch=str(torch.__version__),sources=source_hash,parameter_count=sum(p.numel() for p in model.parameters()),v1_columns=train.has_v1)
    dump(args.output/'design.json',info);start=time.monotonic();history=[]
    checkpoints=set([args.steps]);
    if args.eval_interval:checkpoints.update(range(args.eval_interval,args.steps+1,args.eval_interval))
    for step in range(1,args.steps+1):
        model.train();warm=max(1,min(150,args.steps//12));factor=min(step/warm,1.)*(.15+.85*(1+math.cos(math.pi*max(0,step-warm)/max(1,args.steps-warm)))/2)
        for g in opt.param_groups:g['lr']=args.lr*factor
        sample=train.sample(args.pairs,args.local_slots,args.global_slots,rng)
        if step==1:
            digest=hashlib.sha256();[digest.update(x.detach().cpu().numpy().tobytes()) for x in sample];info['first_sample_sha256']=digest.hexdigest();dump(args.output/'design.json',info)
        with autocast(device,not args.no_amp):loss,parts=one_step(model,sample,train,args)
        opt.zero_grad(set_to_none=True);loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
        if step==1 or step%50==0 or step in checkpoints:
            vals=[float(v.detach()) for v in (loss,grad,*parts)]
            if not np.isfinite(vals).all():raise ArithmeticError(f'Nonfinite at step {step}: {vals}')
            rec=dict(step=step,loss=vals[0],grad_norm=vals[1],expert=vals[2],teacher=vals[3],preference=vals[4],elapsed_s=time.monotonic()-start);history.append(rec);print(json.dumps(rec),flush=True)
        if step in checkpoints:
            plans=predict(model,dev,256,not args.no_amp);gt=dev.gt.cpu().numpy();ade=np.linalg.norm(plans[:,:,:2]-gt[:,:,:2],axis=-1).mean();suffix='' if step==args.steps else f'-{step:06d}'
            dump(args.output/f'TUNE-plans{suffix}.json',dict(zip(map(str,dev.token),plans.tolist())))
            ckpt=args.output/f'weights{suffix}.pt';torch.save(dict(architecture='direct_actor',spec=spec,state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},step=step),ckpt)
            history[-1]['tune_ade_m']=float(ade);history[-1]['checkpoint_sha256']=hashlib.sha256(ckpt.read_bytes()).hexdigest();dump(args.output/'history.json',history)
    info.update(status='complete',steps=args.steps,scene_exposures=2*args.pairs*args.steps,elapsed_s=time.monotonic()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else 0)
    dump(args.output/'complete.json',info)


if __name__=='__main__':main()
