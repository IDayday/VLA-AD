"""Train physical preference constraints with matched sampling and separate deployment weights."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from continuous import ContinuousActor, TrainingOutcomeHead
from direct_actor import trajectory_loss, coordinates
from preferences import edge_data, cross_validate_direction, preference_loss
from train_direct import autocast, predict, dump
from train_data import Corpus, utilities


def optimization_step(model, critic, bank, batch, cfg, edge_rng):
    scenes, ids, labels=batch
    p=len(scenes)
    flat=scenes.flatten()
    z=bank.z[flat].float()
    mask=bank.mask[flat]
    aux=bank.aux[flat]
    gt=bank.gt[flat]
    actions=bank.poses[ids]
    returns,v1,v2=utilities(labels,bank.has_v1,cfg.v1_weight)
    image,latent,plans=model.observe(z,mask,aux)
    distance=(coordinates(actions)[:,None]-coordinates(gt).reshape(p,2,1,-1)).norm(dim=-1)
    teacher_id=(returns-cfg.teacher_regularization*distance).argmax(-1)
    teacher=actions[torch.arange(p,device=plans.device)[:,None],teacher_id].reshape(-1,8,3)
    cloning=trajectory_loss(plans,gt)
    distill=trajectory_loss(plans,teacher)
    base=(1-cfg.teacher_weight)*cloning+cfg.teacher_weight*distill
    zeros=base.detach()*0
    aux_loss=zeros
    if cfg.aux_weight:
        expanded=actions[:,None].expand(-1,2,-1,-1,-1).reshape(2*p,-1,8,3)
        logits=critic(latent,expanded).reshape(p,2,ids.shape[1],14).float()
        aux_loss=F.binary_cross_entropy_with_logits(logits,labels)
    if cfg.sampler=='none':
        return base+cfg.aux_weight*aux_loss,dict(bc=cloning,distill=distill,auxiliary=aux_loss,preference=zeros,rev=zeros,distance=zeros,reliable=zeros)
    k=cfg.local_slots
    valid_actions=actions[:,:k]
    # All modes draw one random edge matrix per optimizer step, using a distinct RNG from scene/action sampling.
    with torch.no_grad(),torch.autocast(device_type=plans.device.type,enabled=False):
        e=edge_data(valid_actions,returns[:,:,:k],ids[:,:k],cfg.edges,cfg.sampler,edge_rng)
        weights=None
        if cfg.constraint in ['reliable_cross','permuted_weight','reliable_within']:
            weights=cross_validate_direction(valid_actions,returns[:,:,:k],ids[:,:k])
    if cfg.constraint!='within' and cfg.sampler=='single_hard':
        raise ValueError('Cross-context constraints require physically identical directions')
    if cfg.tie_state:
        shared=aux.reshape(p,2,24).mean(1,keepdim=True).expand(-1,2,-1).reshape(-1,24)
        evaluated=model.from_encoded(image,mask,shared).reshape(p,2,8,3)
    else:
        evaluated=plans.reshape(p,2,8,3)
    pref=preference_loss(evaluated,e,cfg.constraint,cfg.projection_scale,cfg.extra_weight,weights)
    loss=base+cfg.aux_weight*aux_loss+cfg.pref_weight*pref
    stats=dict(bc=cloning,distill=distill,auxiliary=aux_loss,preference=pref,rev=e['reversal'].float().mean(),distance=e['distance'].mean(),reliable=weights.mean() if weights is not None else zeros)
    return loss,stats


def main(step_function=optimization_step, extra_sources=()):
    parser=argparse.ArgumentParser();parser.add_argument('--recipe',type=Path,required=True);parser.add_argument('--trial',required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--device',default='cuda');args=parser.parse_args()
    recipe=json.loads(args.recipe.read_text());matches=[r for r in recipe['trials'] if r['name']==args.trial]
    if len(matches)!=1:raise ValueError(args.trial)
    config={**recipe['common'],**matches[0]};cfg=argparse.Namespace(**config)
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(cfg.seed);torch.set_float32_matmul_precision('high')
    dev=torch.device(args.device)
    if dev.type=='cuda':torch.cuda.manual_seed_all(cfg.seed)
    training=Corpus(cfg.corpus,'TRAIN',dev,action_count=cfg.vocab);evaluation=Corpus(cfg.corpus,'TUNE',dev,with_labels=False)
    if not training.has_v1:raise ValueError('The two registered supervision sources are required')
    spec=dict(input_width=training.z.shape[-1],width=cfg.width,depth=cfg.depth,ego_only=getattr(cfg,'ego_only',False))
    if spec['input_width']!=cfg.input_width:raise ValueError('Unexpected VLM representation')
    model=ContinuousActor(**spec).to(dev);critic=TrainingOutcomeHead(cfg.width).to(dev)
    if getattr(cfg,'init',None):
        previous=torch.load(cfg.init,map_location='cpu',weights_only=True);model.load_state_dict(previous['state_dict'],strict=True)
    params=list(model.parameters())+(list(critic.parameters()) if cfg.aux_weight else [])
    optimizer=torch.optim.AdamW(params,lr=cfg.lr,weight_decay=.015)
    samples=torch.Generator(device=dev).manual_seed(cfg.seed+101);edge_rng=torch.Generator(device=dev).manual_seed(cfg.seed+435)
    hashes={n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest() for n in ['continuous_train.py','continuous.py','preferences.py','direct_actor.py','train_data.py',*extra_sources]}
    design=dict(config=config,spec=spec,source_sha256=hashes,train=training.info,tune=evaluation.info,parameters=sum(v.numel() for v in model.parameters()),training_only_parameters=sum(v.numel() for v in critic.parameters()) if cfg.aux_weight else 0,torch=str(torch.__version__))
    dump(args.out/'design.json',design);history=[];start=time.monotonic()
    checkpoints=set(getattr(cfg,'checkpoints',[])+[cfg.steps]);sums={};seen=0
    for step in range(1,cfg.steps+1):
        model.train();critic.train();warm=min(250,max(1,cfg.steps//16));lr_factor=min(1,step/warm)*(.12+.88*(1+math.cos(math.pi*max(0,step-warm)/max(1,cfg.steps-warm)))/2)
        for group in optimizer.param_groups:group['lr']=cfg.lr*lr_factor
        batch=training.sample(cfg.pairs,cfg.local_slots,cfg.global_slots,samples)
        if step==1:
            h=hashlib.sha256()
            for v in batch:h.update(v.detach().cpu().numpy().tobytes())
            design['first_exposure_sha256']=h.hexdigest();dump(args.out/'design.json',design)
        with autocast(dev,True):loss,parts=step_function(model,critic,training,batch,cfg,edge_rng)
        optimizer.zero_grad(set_to_none=True);loss.backward();grad=torch.nn.utils.clip_grad_norm_(params,5.);optimizer.step()
        for key,val in {**parts,'loss':loss,'gradient':grad}.items():
            if key not in sums:sums[key]=val.detach().float().clone()
            else:sums[key].add_(val.detach().float())
        seen+=1
        if step%200==0 or step==1 or step in checkpoints:
            record={k:float(value/seen) for k,value in sums.items()};sums={};seen=0
            if not np.isfinite(list(record.values())).all():raise ValueError('Nonfinite optimization metrics')
            record.update(step=step,elapsed_s=time.monotonic()-start);history.append(record);print(json.dumps(record),flush=True)
        if step in checkpoints:
            pred=predict(model,evaluation,256,True);suffix='' if step==cfg.steps else f'-{step:06d}';gt=evaluation.gt.cpu().numpy()
            dump(args.out/f'TUNE-plans{suffix}.json',dict(zip(map(str,evaluation.token),pred.tolist())))
            ckpt=args.out/f'weights{suffix}.pt';torch.save(dict(architecture='continuous_actor',spec=spec,state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},step=step),ckpt)
            history[-1]['tune_ade_m']=float(np.linalg.norm(pred[:,:,:2]-gt[:,:,:2],axis=-1).mean());history[-1]['weights_sha256']=hashlib.sha256(ckpt.read_bytes()).hexdigest();dump(args.out/'history.json',history)
    design.update(status='complete',steps=cfg.steps,scene_exposures=2*cfg.pairs*cfg.steps,elapsed_s=time.monotonic()-start,peak_device_bytes=torch.cuda.max_memory_allocated() if dev.type=='cuda' else 0);dump(args.out/'complete.json',design)


if __name__=='__main__':main()
