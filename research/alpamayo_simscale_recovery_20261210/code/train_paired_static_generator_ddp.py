#!/usr/bin/env python3
"""Multi-GPU recovery-G training with log-isolated manifest and epoch coverage."""
import argparse
import hashlib
import json
import math
import os
import signal
import time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.attention import SDPBackend,sdpa_kernel
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader,Dataset,DistributedSampler
from navsim.agents.qwen_drive_64.losses import GeneratorLossConfig,generator_loss,trajectory_distance
from tools.qwen_drive_64.inference import FrozenPlanner
from tools.qwen_drive_64.training_data import INPUT_KEYS
from paired_static_local_loss import paired_static_local_loss

R=Path(__file__).resolve().parent
BASE=Path('/mnt/project/DriveVLA-M0/artifacts/qwen_drive_64_wta_20261128/formal_Alpamayo2Edge_E_nativeAll64_waypointVisual_zero_fromS21912_fullPool_S1k_20261202/training/scorer_1k/checkpoints/step_022912.pt')
p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--pairs',type=Path,required=True);p.add_argument('--pair-weight',type=float,default=.5);p.add_argument('--pose-weight',type=float,default=.1);p.add_argument('--static-weight',type=float,default=0.);p.add_argument('--out',type=Path,required=True);p.add_argument('--epochs',type=int,default=3);p.add_argument('--recovery-per-rank',type=int,default=4);p.add_argument('--seed',type=int,default=42);p.add_argument('--workers',type=int,default=2);p.add_argument('--save-every',type=int,default=500);p.add_argument('--max-steps',type=int,default=0);p.add_argument('--resume',type=Path);p.add_argument('--allow-partial',action='store_true');p.add_argument('--minimum-recovery-scenes',type=int,default=50000);p.add_argument('--checkpoint',type=Path,default=BASE);p.add_argument('--generator-distill-weight',type=float,default=0.);a=p.parse_args()
assert a.static_weight>=0 and a.epochs>0 and a.recovery_per_rank>0 and a.workers>=0 and a.generator_distill_weight>=0
dist.init_process_group(backend='nccl');rank=dist.get_rank();world=dist.get_world_size();local=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local);device=torch.device('cuda',local);torch.set_num_threads(2)
manifest=json.loads(a.manifest.read_text());recovery=manifest['recovery_train'];replay=manifest['replay_train'];dev=manifest['recovery_dev'];assert recovery and replay
pairs_doc=json.loads(a.pairs.read_text());assert pairs_doc['schema']=='matched_simscale_recovery_v1';pairs=pairs_doc['pairs'];assert pairs and a.pair_weight>=0 and a.pose_weight>=0
train_tokens={x['token'] for x in recovery};real_tokens={x['token'] for x in replay}
assert all(x['synthetic']['token'] in train_tokens and x['real']['token'] in real_tokens and x['synthetic']['source_log']==x['real']['source_log'] and x['synthetic']['token'].rsplit('-',1)[0]==x['real']['token'] and x['timestamp_delta_us']<=100000 for x in pairs)
assert len({x['synthetic']['token'] for x in pairs})==len(pairs)
assert not manifest.get('navhard_used_in_training',False)
assert not ({x['source_log'] for x in recovery}&{x['source_log'] for x in dev})
if not a.max_steps:
 if manifest.get('schema')!='simscale_published_recovery_v1':raise RuntimeError('unexpected recovery manifest schema')
 if manifest.get('partial',True):
  if not a.allow_partial or len(recovery)<a.minimum_recovery_scenes:raise RuntimeError('partial training requires explicit authorization and minimum recovery count')
 else:
  if len(recovery)!=manifest['population_counts']['train'] or len(dev)!=manifest['population_counts']['dev']:raise RuntimeError('full train/dev recovery feature coverage is incomplete')
torch.manual_seed(a.seed+rank);np.random.seed(a.seed+rank)
planner=FrozenPlanner(a.checkpoint,device);model=planner.model;model.requires_grad_(False);dense=model.base.base;dense.set_generator_training()
reference=FrozenPlanner(a.checkpoint,device).model.base.base.eval().requires_grad_(False) if a.generator_distill_weight else None
cfg=GeneratorLossConfig(matching='nearest_wta',anchor_weight=.001,anchor_warmup_steps=2000,selective_proposal_quality_weight=0.)
class TrainNet(torch.nn.Module):
 def __init__(self,dense,reference):
  super().__init__();self.dense=dense;self.reference=reference;assert dense.generator_visual_fusion
  hidden=dense.heads.config.hidden_dim;self.projector=torch.nn.Sequential(torch.nn.LayerNorm(3*hidden),torch.nn.Linear(3*hidden,hidden),torch.nn.GELU(),torch.nn.Linear(hidden,4));self.static_projector=torch.nn.Sequential(torch.nn.LayerNorm(hidden),torch.nn.Linear(hidden,128,bias=False));self.memory=None
  self.hook=dense.generator_visual_scene.register_forward_hook(self.capture)
 def capture(self,module,inputs,output):self.memory=output
 def forward(self,batch,target,pose,source_ids,static_indices,static_mask,step):
  batch.update(targets=target[:,None],target_mask=torch.ones((len(target),1),device=device,dtype=torch.bool),imitation_target_mask=torch.ones((len(target),1),device=device,dtype=torch.bool))
  self.memory=None;output=self.dense.generate(batch);memory=self.memory;self.memory=None
  assert memory is not None and memory.shape[0]==2*pose.shape[0]
  losses=generator_loss(output,batch,self.dense.heads.anchors,step,cfg);distill=output['trajectories'].sum()*0.
  if self.reference is not None:
   with torch.no_grad():teacher=self.reference.generate(batch)['trajectories'].float()
   student=output['trajectories'].float();angle=student[...,2]-teacher[...,2];angle=torch.atan2(torch.sin(angle),torch.cos(angle))
   distill=F.smooth_l1_loss(student[...,:2]/10.,teacher[...,:2]/10.)+.2*F.smooth_l1_loss(angle,torch.zeros_like(angle))
  # Pair ordering is synthetic followed by recorded. Select each branch's own
  # closest expert mode; compare *changes*, not equality of the two plans.
  pred=output['trajectories'].float(); n=pose.shape[0]
  winners=torch.stack([trajectory_distance(pred[i].detach(),target[i:i+1].float(),cfg).argmin() for i in range(2*n)])
  chosen=pred[torch.arange(2*n,device=device),winners]; synp,realp=chosen[:n],chosen[n:]; synt,realt=target[:n].float(),target[n:].float()
  c=pose[:,2].cos()[:,None];s=pose[:,2].sin()[:,None]
  def to_real(t):
   x=t[...,0]*c-t[...,1]*s+pose[:,0,None];y=t[...,0]*s+t[...,1]*c+pose[:,1,None];return torch.stack((x,y),-1)
  delta_error=(to_real(synp)-realp[...,:2])-(to_real(synt)-realt[...,:2])
  angle=(synp[...,2]+pose[:,2,None]-realp[...,2])-(synt[...,2]+pose[:,2,None]-realt[...,2]);angle=torch.atan2(angle.sin(),angle.cos())
  pair=F.smooth_l1_loss(delta_error/10.,torch.zeros_like(delta_error))+.2*F.smooth_l1_loss(angle,torch.zeros_like(angle))
  # Predict measured relative pose from paired visual scene tokens; unlike
  # invariant alignment, the auxiliary target preserves viewpoint change.
  visual=memory.mean(dim=1).float();syn_visual,real_visual=visual[:n],visual[n:]
  pose_pred=self.projector(torch.cat((syn_visual,real_visual,syn_visual-real_visual),dim=-1)).float()
  pose_target=torch.stack((pose[:,0]/10.,pose[:,1]/3.,pose[:,2].sin(),pose[:,2].cos()),dim=-1)
  pose_loss=F.smooth_l1_loss(pose_pred,pose_target)
  static_loss,static_accuracy=paired_static_local_loss(memory,static_indices,static_mask,self.static_projector)
  return losses['loss']+a.generator_distill_weight*distill+a.pair_weight*pair+a.pose_weight*pose_loss+a.static_weight*static_loss,losses['match'].detach(),distill.detach(),pair.detach(),pose_loss.detach(),static_loss.detach(),static_accuracy.detach()
net=DDP(TrainNet(dense,reference).to(device),device_ids=[local],find_unused_parameters=True,broadcast_buffers=False);params=[v for v in net.parameters() if v.requires_grad];assert params
opt=torch.optim.AdamW(params,lr=1e-5,weight_decay=.01,betas=(.9,.95),fused=True)
class DatasetPairs(Dataset):
 def __init__(self):self.epoch=0
 def __len__(self):return len(pairs)
 @staticmethod
 def load(row):
  root=Path(row['feature_root']);token=row['token'];f=torch.load(root/'prefix'/f'{token}.pt',map_location='cpu',weights_only=False);v=torch.load(root/'dense'/f'{token}.pt',map_location='cpu',weights_only=False)
  if f['token']!=token or v['token']!=token:raise ValueError('feature token mismatch')
  return {k:f[k] for k in INPUT_KEYS}|{'dense_prefix':v['dense_prefix'],'target':torch.tensor(row['target'],dtype=torch.float32)}
 def __getitem__(self,index):
  pair=pairs[index]
  source=int.from_bytes(hashlib.blake2b(pair['real']['source_log'].encode(),digest_size=8).digest(),'little')%(2**63-1)
  indices=torch.zeros((32,3),dtype=torch.long);mask=torch.zeros(32,dtype=torch.bool);corr=pair['static_correspondences'];assert 0<len(corr)<=32
  indices[:len(corr)]=torch.tensor(corr,dtype=torch.long);mask[:len(corr)]=True
  return self.load(pair['synthetic']),self.load(pair['real']),torch.tensor(pair['synthetic_in_real_pose'],dtype=torch.float32),torch.tensor(source,dtype=torch.int64),indices,mask
dataset=DatasetPairs();sampler=DistributedSampler(dataset,num_replicas=world,rank=rank,shuffle=True,seed=a.seed,drop_last=False)
loader_rng=torch.Generator()
loader_args={'dataset':dataset,'batch_size':a.recovery_per_rank,'sampler':sampler,'num_workers':a.workers,'pin_memory':True,'drop_last':False,'generator':loader_rng}
if a.workers:loader_args.update(prefetch_factor=2,persistent_workers=False)
loader=DataLoader(**loader_args)
run={'manifest':str(a.manifest.resolve()),'pairs':str(a.pairs.resolve()),'pair_weight':a.pair_weight,'pose_weight':a.pose_weight,'static_weight':a.static_weight,'static_scope':'paired local static track correspondence; nominal projected bins with no visibility guarantee','source_checkpoint':str(a.checkpoint.resolve()),'recovery_scenes':len(recovery),'paired_recovery_scenes':len(pairs),'replay_scenes':len(replay),'world_size':world,'recovery_per_rank':a.recovery_per_rank,'real_per_rank':a.recovery_per_rank,'epochs':a.epochs,'seed':a.seed,'generator_only':True,'frozen_visual_prefix':True,'sampling':'distributed paired recorded and synthetic observations; measured relative pose auxiliary loss','partial_manifest':bool(manifest.get('partial',False))}
if a.generator_distill_weight:run['generator_distill_weight']=a.generator_distill_weight;run['distill_scope']='same-observation all64 trajectories from fixed source generator'
start_epoch=start_batch=step=0
if a.resume:
 saved=torch.load(a.resume,map_location=device,weights_only=False)
 if saved['run']!=run:raise ValueError('resume recipe differs')
 model.load_state_dict(saved['model']);net.module.projector.load_state_dict(saved['projector']);net.module.static_projector.load_state_dict(saved['static_projector']);opt.load_state_dict(saved['optimizer']);start_epoch=saved['epoch'];start_batch=saved['next_batch'];step=saved['step'];state=saved['rng_by_rank'][rank];torch.set_rng_state(state['cpu'].cpu());torch.cuda.set_rng_state(state['cuda'].cpu(),device)
if rank==0:a.out.mkdir(parents=True,exist_ok=True);(a.out/'run.json').write_text(json.dumps(run,indent=2)+'\n')
dist.barrier();stop={'value':False};signal.signal(signal.SIGTERM,lambda *_:stop.update(value=True));signal.signal(signal.SIGINT,lambda *_:stop.update(value=True))
log=(a.out/'metrics.jsonl').open('a',buffering=1) if rank==0 else None;started=time.time()
def save(epoch,next_batch,final_state):
 local_rng={'cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state(device)};rngs=[None]*world;dist.all_gather_object(rngs,local_rng)
 if rank==0:
  cpu_model={k:v.detach().cpu() for k,v in model.state_dict().items()};resume={'run':run,'model':cpu_model,'projector':net.module.projector.state_dict(),'static_projector':net.module.static_projector.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'next_batch':next_batch,'step':step,'rng_by_rank':rngs};tmp=a.out/'resume.tmp';torch.save(resume,tmp);tmp.replace(a.out/'resume.pt')
  checkpoint=dict(planner.checkpoint);checkpoint['model']=cpu_model;checkpoint['recipe']=dict(checkpoint['recipe'],full_recovery_generator=run);checkpoint['step']=int(planner.checkpoint['step'])+step;checkpoint['formal_training']=False;tmp=a.out/'checkpoint.tmp';torch.save(checkpoint,tmp);tmp.replace(a.out/'checkpoint.pt')
  if not a.max_steps and step%a.save_every==0:os.link(a.out/'checkpoint.pt',a.out/f'checkpoint_{step:04d}.pt')
  (a.out/'status.json').write_text(json.dumps({'state':final_state,'updates':step,'epoch':epoch,'next_batch':next_batch})+'\n')
 dist.barrier()
done=False
for epoch in range(start_epoch,a.epochs):
 sampler.set_epoch(epoch);dataset.epoch=epoch;loader_rng.manual_seed(a.seed+epoch*world+rank)
 if a.max_steps and step>=a.max_steps:break
 for batch_index,(syn,real,pose,source_ids,static_indices,static_mask) in enumerate(loader):
  if epoch==start_epoch and batch_index<start_batch:continue
  keys=INPUT_KEYS+('dense_prefix',);batch={k:torch.cat((syn[k],real[k]),0).to(device,non_blocking=True) for k in keys};target=torch.cat((syn['target'],real['target']),0).to(device,non_blocking=True);pose=pose.to(device,non_blocking=True);source_ids=source_ids.to(device,non_blocking=True);static_indices=static_indices.to(device,non_blocking=True);static_mask=static_mask.to(device,non_blocking=True);opt.zero_grad(set_to_none=True)
  with sdpa_kernel(SDPBackend.MATH):
   with torch.autocast('cuda',dtype=torch.bfloat16):loss,match,distill,pair,contrast,static_loss,static_accuracy=net(batch,target,pose,source_ids,static_indices,static_mask,step)
   if not torch.isfinite(loss):raise FloatingPointError('non-finite generator loss')
   loss.backward()
  norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step();step+=1
  if rank==0 and (step==1 or step%20==0):log.write(json.dumps({'step':step,'epoch':epoch,'batch':batch_index,'loss':float(loss.detach()),'match':float(match),'generator_distill':float(distill),'pair_loss':float(pair),'pose_loss':float(contrast),'static_loss':float(static_loss),'static_accuracy':float(static_accuracy),'grad_norm':float(norm),'seconds':time.time()-started})+'\n')
  stop_flag=torch.tensor([int(stop['value'])],device=device);dist.all_reduce(stop_flag,op=dist.ReduceOp.MAX)
  last_batch=batch_index+1==len(loader);next_epoch=epoch+1 if last_batch else epoch;next_batch=0 if last_batch else batch_index+1
  reached_limit=bool(a.max_steps and step>=a.max_steps)
  if step%a.save_every==0 or stop_flag.item() or reached_limit or (last_batch and epoch+1==a.epochs):
   state='stopped' if stop_flag.item() else ('smoke_complete' if reached_limit else ('complete' if last_batch and epoch+1==a.epochs else 'running'));save(next_epoch,next_batch,state)
  if stop_flag.item() or reached_limit:done=True;break
 if done:break
dist.destroy_process_group()
