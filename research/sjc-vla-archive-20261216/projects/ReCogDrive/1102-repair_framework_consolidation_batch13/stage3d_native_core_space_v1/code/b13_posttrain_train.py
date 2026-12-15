"""Critical-synthetic strong-RL posttraining with declared safe learning rate and native loss."""
from b13_common import *
import argparse,concurrent.futures,multiprocessing,socket,math
BASE=ROOT/'stage5_synthetic_rl/posttrain_critical_v1'

def prepare():
 check_code();selected=read(ROOT/'stage5_synthetic_rl/critical_screen_v1/SELECTION.json');source=read(ROOT/'stage5_synthetic_rl/native_recipe/DATA.json');real=[r for r in source['rows'] if r['domain']=='REAL_REPLAY'];lookup={r['sample_id']:r for r in source['rows'] if r['domain']=='SYNTHETIC'};synthetic=[dict(lookup[r['sample_id']],screen_tier=r['screen_tier'],screen_PDMS=r['screen_PDMS']) for r in selected['rows']];rows=real+synthetic;n=len(rows);per_epoch=math.ceil(math.ceil(n/16)/4);epochs=max(3,math.ceil(3072/per_epoch));segments=[];start=0
 assert len({r['identity'] for r in rows})==n and len(synthetic)>0
 atomic(BASE/'DATA.json',dict(status='READY_B13_POSTTRAIN_CRITICAL_EXPANDED_DATA',time=stamp(),rows=rows,real_scenes=len(real),synthetic_scenes=len(synthetic),critical_selection=ref(ROOT/'stage5_synthetic_rl/critical_screen_v1/SELECTION.json'),sampling='equal probability per concatenated real or selected synthetic scene; no hidden50/50 balancing',source_sessions_shared_across_domains=True),True)
 for epoch in range(epochs):
  for first in range(0,per_epoch,256):
   steps=min(256,per_epoch-first);segments.append(dict(segment=len(segments),epoch=epoch,first_batch=first,steps=steps,begin_update=start,end_update=start+steps,last_of_epoch=first+steps==per_epoch));start+=steps
 atomic(BASE/'COURSE.json',dict(status='FROZEN_B13_POSTTRAIN_CRITICAL_RL_COURSE',time=stamp(),data=ref(BASE/'DATA.json'),source=ref(ROOT/'stage5_synthetic_rl/native_recipe/reference/COMPLETE.json'),segments=segments,epochs=epochs,total_updates=start,global_batch=64,world=16,local_batch=4,epoch_steps=per_epoch,epoch_exposures=per_epoch*64,epoch_padding=per_epoch*64-n,seed=0,optimizer=dict(name='AdamW',lr=1e-5,weight_decay=1e-4,betas=[.9,.95]),minimum_lr=1e-6,scheduler='original WarmupCosLR, zero warmup, adapted3orMoreepochs and1e-5to1e-6 for strongRL continuation',precision='16-mixed',native_projector_trainable=True,training_reward='PDMS5:5:2, synthetic observed4s support',reference='same originalRL as initial actor',full_TUNE_every_segment=True,not_pure_real_control=True,not_the_cancelled_strict_native_recipe=True),True)

def root(scope,segment):return BASE/'runs'/scope/f'segment{segment:03d}'

def course_gate():
 environment('posttrain_course_math_gate');check_code();import torch,numpy as np
 from model.utils.lr_scheduler import WarmupCosLR
 from b13_native_core import global_order
 course=read(BASE/'COURSE.json');rows=read(BASE/'DATA.json')['rows'];assert course['epochs']>=3 and course['total_updates']>=3072 and course['optimizer']['lr']==1e-5 and course['minimum_lr']==1e-6;counts=np.zeros(len(rows),np.int32)
 for epoch in range(course['epochs']):
  order=global_order(epoch,16,BASE/'DATA.json',global_batch=64);assert len(order)==course['epoch_exposures'];np.add.at(counts,order,1)
 assert counts.min()>=course['epochs'];parameter=torch.nn.Parameter(torch.ones(1));optimizer=torch.optim.AdamW([parameter],lr=1e-5);scheduler=WarmupCosLR(optimizer,min_lr=1e-6,lr=1e-5,warmup_epochs=0,epochs=course['epochs']);rates=[optimizer.param_groups[0]['lr']]
 for epoch in range(course['epochs']):optimizer.step();scheduler.step();rates.append(optimizer.param_groups[0]['lr'])
 assert abs(rates[-1]-1e-6)<1e-15 and all(a>=b for a,b in zip(rates,rates[1:]));assert read(BASE/'engineering/CORE_DSW_GATE.json')['status']=='PASS_B13_PDMS_ALIGNED_POSTTRAIN_CORE_DSW';objective=read(BASE/'REWARD_OBJECTIVE.json');assert objective['weights']==[5.,5.,2.]
 atomic(BASE/'engineering/COURSE_GATE.json',dict(status='PASS_B13_POSTTRAIN_CURRICULUM_AND_REUSED_CORE_DSW',time=stamp(),source_core_DSW=ref(BASE/'engineering/CORE_DSW_GATE.json'),scenes=len(rows),real=sum(r['domain']=='REAL_REPLAY' for r in rows),synthetic=sum(r['domain']=='SYNTHETIC' for r in rows),learning_rates=rates,minimum_exposures_per_scene=int(counts.min()),only_declared_DDP_padding_repeats=True),True)

def torch_save(path,value):
 import torch
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);assert not path.exists();tmp=path.with_suffix('.'+uuid.uuid4().hex+'.tmp');torch.save(value,tmp);os.link(tmp,path);tmp.unlink();return ref(path)

def train(a):
 environment(f'posttrain_RL/{a.scope}/{a.segment}/{a.rank}');check_code();import torch,numpy as np,torch.distributed as dist
 from torch import nn
 from torch.nn.parallel import DistributedDataParallel as DDP
 from model.utils.lr_scheduler import WarmupCosLR
 from b13_native_core import load_batch,global_order,digest
 from b13_posttrain_core import Learner
 from b13_rl_long import score_init
 objective=read(BASE/'REWARD_OBJECTIVE.json');assert objective['weights']==[5.,5.,2.];torch.set_num_threads(1);torch.cuda.set_device(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0);torch.backends.cuda.matmul.allow_tf32=False;course=read(BASE/'COURSE.json');rows=read(BASE/'DATA.json')['rows'];spec=course['segments'][a.segment] if a.scope=='formal' else dict(segment=0,epoch=0,first_batch=0,steps=2,begin_update=0,end_update=2,last_of_epoch=False);folder=root(a.scope,a.segment);folder.mkdir(parents=True,exist_ok=True)
 if a.world>1:dist.init_process_group('nccl',rank=a.rank,world_size=a.world)
 with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=score_init) as scoring:
  learner=Learner(scoring)
  class Objective(nn.Module):
   def __init__(self):super().__init__();self.head=learner.head
   def forward(self,h,aux,batch):return learner.loss(h,aux,batch)
  model=Objective();params=[p for p in model.parameters() if p.requires_grad];optimizer=torch.optim.AdamW(params,lr=course['optimizer']['lr'],weight_decay=1e-4,betas=(.9,.95));scheduler=WarmupCosLR(optimizer,min_lr=course['minimum_lr'],lr=course['optimizer']['lr'],warmup_epochs=0,epochs=course['epochs']);scaler=torch.cuda.amp.GradScaler();counts=np.zeros(len(rows),np.int32);initial_projection=learner.head.feature_encoder.weight.detach().clone();optimizer_updates=0;amp_skips=0
  if a.scope=='formal' and a.segment:
   previous=root('formal',a.segment-1);old=torch.load(previous/'weights.pt',map_location='cuda',weights_only=False);learner.head.load_state_dict(old['head'],strict=False);assert set(learner.head.state_dict())-set(old['head'])=={k for k in learner.head.state_dict() if k.startswith('old_policy.')};optimizer.load_state_dict(old['optimizer']);scheduler.load_state_dict(old['scheduler']);scaler.load_state_dict(old['scaler']);counts=old['exposure_counts'].cpu().numpy().copy();optimizer_updates=old['optimizer_updates'];rng=torch.load(previous/f'rank{a.rank:02d}_RNG.pt',map_location='cpu',weights_only=False);torch.set_rng_state(rng['CPU']);torch.cuda.set_rng_state(rng['CUDA']);assert old['completed_updates']==spec['begin_update']
  ddp=DDP(model,device_ids=[0],broadcast_buffers=False) if a.world>1 else model;order=global_order(spec['epoch'],a.world,BASE/'DATA.json',global_batch=64);trace=[];started=time.monotonic();batch64=[]
  if a.scope!='formal':
   real=[i for i,r in enumerate(rows) if r['domain']=='REAL_REPLAY'][:48];syn=[i for i,r in enumerate(rows) if r['domain']=='SYNTHETIC'][:16];batch64=np.array([v for j in range(16) for v in [real[j],real[16+j],real[32+j],syn[j]]]).reshape(16,4).T.reshape(-1)
  def batch_indices(step):return batch64 if a.scope!='formal' else order[(spec['first_batch']+step)*64:(spec['first_batch']+step+1)*64]
  def fetch(step):
   indices=batch_indices(step);assert len(indices)==64;local=indices[a.rank::a.world];batch=[rows[int(i)] for i in local];h,aux=load_batch(batch);return batch,h,aux,indices
  with concurrent.futures.ThreadPoolExecutor(1) as reader:
   pending=reader.submit(fetch,0)
   for step in range(spec['steps']):
    batch,h,aux,global_ids=pending.result()
    if step+1<spec['steps']:pending=reader.submit(fetch,step+1)
    optimizer.zero_grad(set_to_none=True)
    with torch.cuda.amp.autocast(dtype=torch.float16):loss,details=ddp(h.cuda(non_blocking=True),aux.cuda(non_blocking=True),batch)
    assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.unscale_(optimizer);gradient=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=False);pgrad=float(learner.head.feature_encoder.weight.grad.norm());old_scale=scaler.get_scale();scaler.step(optimizer);scaler.update();applied=scaler.get_scale()>=old_scale;optimizer_updates+=int(applied);amp_skips+=int(not applied);gradient=float(gradient) if torch.isfinite(gradient) else None;pgrad=pgrad if math.isfinite(pgrad) else None
    if a.rank==0:np.add.at(counts,global_ids,1)
    if step==0:atomic(folder/f'rank{a.rank:02d}_FIRST_UPDATE.json',dict(time=stamp(),loss=float(loss.detach()),gradient=gradient,projector_gradient=pgrad,optimizer_update_applied=applied,identities=[r['identity'] for r in batch],global_indices=global_ids.tolist(),local_batch=len(batch),learning_rate=optimizer.param_groups[0]['lr'],**details),True)
    if step%10==0 or step+1==spec['steps']:
     names=['reward','reward_std','constant_group_fraction','policy_loss','reference_BC'];values=torch.tensor([details[k] for k in names],device='cuda',dtype=torch.float32)
     if a.world>1:dist.all_reduce(values);values/=a.world
     if a.rank==0:
      row=dict(time=stamp(),step=spec['begin_update']+step+1,total_in_segment=spec['steps'],epoch=spec['epoch']+1,loss=float(loss.detach()),gradient=gradient,projector_gradient=pgrad,optimizer_update_applied=applied,optimizer_updates=optimizer_updates,AMP_skips_in_segment=amp_skips,seconds=time.monotonic()-started,learning_rate=optimizer.param_groups[0]['lr'],global_metrics={k:float(v) for k,v in zip(names,values.cpu())});trace.append(row);atomic(folder/'LIVE.json',row)
  if spec['last_of_epoch']:scheduler.step()
  learner.verify();change=float((initial_projection-learner.head.feature_encoder.weight).abs().max());assert change>0;actor=learner.actor_state();actor_hash=hashlib.sha256()
  for k,v in sorted(actor.items()):actor_hash.update(k.encode());actor_hash.update(v.numpy().tobytes())
  atomic(folder/f'rank{a.rank:02d}_FINAL.json',dict(status='COMPLETE_B13_POSTTRAIN_RL_RANK',time=stamp(),weights_sha256=actor_hash.hexdigest(),reference_hash=learner.reference_hash,eta_hash=learner.eta_hash,projector_changed_maximum=change,completed_updates=spec['end_update']),True);torch_save(folder/f'rank{a.rank:02d}_RNG.pt',dict(CPU=torch.get_rng_state(),CUDA=torch.cuda.get_rng_state()))
  if a.world>1:dist.barrier()
  if a.rank==0:
   last=[read(folder/f'rank{r:02d}_FINAL.json') for r in range(a.world)];assert len({r['weights_sha256'] for r in last})==1 and all(r['projector_changed_maximum']>0 for r in last);weights=torch_save(folder/'weights.pt',dict(head=actor,optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),exposure_counts=torch.from_numpy(counts),completed_updates=spec['end_update'],optimizer_updates=optimizer_updates,source_course=ref(BASE/'COURSE.json')));exposure=npz(folder/'EXPOSURE.npz',counts=counts)
   atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_POSTTRAIN_EXPANDED_RL_SEGMENT',time=stamp(),engineering_only=a.scope!='formal',segment=a.segment,specification=spec,completed_updates=spec['end_update'],optimizer_updates=optimizer_updates,AMP_skips_in_segment=amp_skips,exposed_in_segment=spec['steps']*64,learning_rate_next=optimizer.param_groups[0]['lr'],trace=trace,weights=weights,exposure=exposure,original_projector_trainable=True,reference_and_native_eta_frozen=True,all16_rank_weights_identical=True,source_course=ref(BASE/'COURSE.json'),reward_objective=ref(BASE/'REWARD_OBJECTIVE.json')),True)
  if a.world>1:dist.barrier()
 if a.world>1:dist.destroy_process_group()

def pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;folder=BASE/f'launches/{a.scope}/segment{a.segment:03d}';folder.mkdir(parents=True,exist_ok=True)
 with socket.socket() as listener:listener.bind(('127.0.0.1',0));port=listener.getsockname()[1]
 children=[]
 for rank,device in enumerate(devices):
  log=(folder/f'rank{rank:02d}.log').open('x');p=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'train','--scope',a.scope,'--rank',str(rank),'--world','16','--segment',str(a.segment)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port)),stdout=log,stderr=subprocess.STDOUT);children.append((p,log,rank))
 pending=children;errors=[]
 while pending:
  alive=[]
  for p,log,rank in pending:
   code=p.poll()
   if code is None:alive.append((p,log,rank))
   else:log.close();errors.extend([dict(rank=rank,returncode=code)] if code else [])
  if errors:
   for p,log,rank in alive:
    p.terminate()
    try:p.wait(timeout=30)
    except subprocess.TimeoutExpired:p.kill();p.wait()
    log.close()
   atomic(folder/'FAILED.json',dict(status='FAILED_B13_POSTTRAIN_RL_POOL',time=stamp(),ranks=errors),True);raise RuntimeError(errors)
  pending=alive;time.sleep(2)
 atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_POSTTRAIN_RL_POOL',time=stamp(),segment=a.segment,scope=a.scope),True)

def gate(scope='real16'):
 check_code();d=read(root(scope,0)/'COMPLETE.json');assert d['engineering_only'] and d['completed_updates']==2;first=[read(root(scope,0)/f'rank{r:02d}_FIRST_UPDATE.json') for r in range(16)];assert all(r['projector_gradient']>0 and r['gradient']>0 and r['local_batch']==4 for r in first);assert len({i for r in first for i in r['identities']})==64
 atomic(BASE/'engineering/REAL16_GATE.json',dict(status='PASS_B13_POSTTRAIN_RL_ORIGINAL_PROJECTOR_AND_LOSS_REAL16',time=stamp(),run_scope=scope,actual_ranks=16,global_batch=64,two_updates=True,all_rank_projector_gradients=True,all_rank_final_weights_equal=True,reference_unchanged=True,precision='16-mixed',not_formal_budget=True),True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','train','pool','gate','course_gate']);p.add_argument('--scope',default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=16);p.add_argument('--segment',type=int,default=0);a=p.parse_args();{'prepare':prepare,'train':lambda:train(a),'pool':lambda:pool(a),'gate':lambda:gate('real16' if a.scope=='formal' else a.scope),'course_gate':course_gate}[a.action]()
