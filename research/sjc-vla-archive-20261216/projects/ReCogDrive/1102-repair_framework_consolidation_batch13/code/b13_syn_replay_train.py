"""Single authorized replay continuation after measured real-TUNE regression; original GRPO unchanged."""
from b13_common import *
import argparse,concurrent.futures,multiprocessing,math,socket
BASE=ROOT/'stage5_synthetic_rl'
def score_init():
 os.environ['CUDA_VISIBLE_DEVICES']='';environment('syn_RL_score/'+str(os.getpid()))
def train(a):
 environment('syn_RL/'+a.scope+'/'+str(a.rank));check_code();import torch,numpy as np,torch.distributed as dist
 from torch import nn
 from torch.nn.parallel import DistributedDataParallel as DDP
 from b13_syn_rl_core import Learner,digest
 from b13_syn_rl_input import case_folder
 torch.cuda.set_device(0);torch.set_num_threads(1);torch.manual_seed(20261113);data=read(BASE/'resources/REPLAY25.json');rows=data['rows'];run=BASE/'runs'/a.scope/f'segment{a.segment:02d}';run.mkdir(parents=True,exist_ok=True)
 if a.world>1:dist.init_process_group('nccl',rank=a.rank,world_size=a.world)
 with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=score_init) as scorer:
  learner=Learner(scorer)
  class Objective(nn.Module):
   def __init__(self):super().__init__();self.head=learner.head
   def forward(self,z,aux,batch):return learner.loss(z,aux,batch)
  model=Objective();params=[p for p in model.parameters() if p.requires_grad];optimizer=torch.optim.AdamW(params,lr=1e-5,weight_decay=1e-4,betas=(.9,.95));begin_step=a.segment*256;assert a.segment>=1
  if a.segment:
   source=BASE/'runs'/('formal' if a.segment==1 else 'replay25')/f'segment{a.segment-1:02d}/weights.pt';saved=torch.load(source,map_location='cuda',weights_only=False);learner.head.load_state_dict(saved['head']);optimizer.load_state_dict(saved['optimizer']);assert saved['completed_updates']==begin_step
  ddp=DDP(model,device_ids=[0],broadcast_buffers=False) if a.world>1 else model;order=np.arange(len(rows));steps=2 if a.scope=='real16_replay25' else a.steps;trace=[];start=time.monotonic()
  if a.rank==0 and not (BASE/'runs'/a.scope/'INITIALIZATION.json').exists():atomic(BASE/'runs'/a.scope/'INITIALIZATION.json',dict(status='B13_ORIGINAL_RL_GRPO_INITIALIZATION',time=stamp(),head_source=ref(W/'1031-latent_selection_bottleneck_batch10/shared_assets/driver_head/COMPLETE.json'),training_data=ref(BASE/'resources/REPLAY25.json'),group_size=8,global_scene_batch=32,gradient_clip=1.,learning_rate=1e-5,AdamW_betas=[.9,.95],reference_BC=.1,trainable=[k for k,p in model.named_parameters() if p.requires_grad],reference_hash=learner.reference_hash,frozen_projector_hash=learner.frozen_hash,benchmark_reward=False,maximum_parallel_RL_nodes=1),True)
  from b13_syn_replay_prepare import load_mixed
  def load(indices):
   batch=[rows[int(i)] for i in indices];values=[load_mixed(row) for row in batch];return batch,torch.tensor(np.stack([v['z'] for v in values])).pin_memory(),torch.tensor(np.stack([v['aux'] for v in values])).pin_memory()
  def indices(step):
   if a.scope=='real16_replay25':return np.arange(32)[a.rank::a.world]
   return order[((a.segment-1)*256+step)*32:((a.segment-1)*256+step+1)*32][a.rank::a.world]
  with concurrent.futures.ThreadPoolExecutor(1) as reader:
   pending=reader.submit(load,indices(0))
   for step in range(steps):
    batch,z,aux=pending.result()
    if step+1<steps:pending=reader.submit(load,indices(step+1))
    torch.manual_seed(20261113+(begin_step+step)*1009+a.rank);optimizer.zero_grad(set_to_none=True);loss,details=ddp(z.cuda(non_blocking=True),aux.cuda(non_blocking=True),batch);assert torch.isfinite(loss);loss.backward();gradient=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);optimizer.step()
    if step==0:atomic(run/f'rank{a.rank:02d}_FIRST_UPDATE.json',dict(time=stamp(),loss=float(loss.detach()),gradient=float(gradient),global_data_indices=indices(step).tolist(),**details),True)
    if a.rank==0 and (step%10==0 or step+1==steps):
     trace.append(dict(time=stamp(),step=begin_step+step+1,total_in_segment=steps,loss=float(loss.detach()),gradient=float(gradient),seconds=time.monotonic()-start,**details));atomic(run/'LIVE.json',trace[-1])
  learner.verify();final_hash=digest(learner.head);atomic(run/f'rank{a.rank:02d}_FINAL.json',dict(status='COMPLETE_B13_SYN_GRPO_RANK',time=stamp(),weights_sha256=final_hash,reference_hash=learner.reference_hash,frozen_projector_hash=learner.frozen_hash,completed_updates=begin_step+steps),True)
  if a.world>1:dist.barrier()
  if a.rank==0:
   assert len({read(run/f'rank{k:02d}_FINAL.json')['weights_sha256'] for k in range(a.world)})==1
   target=run/'weights.pt';assert not target.exists();tmp=target.with_suffix('.tmp');torch.save(dict(head={k:v.detach().cpu() for k,v in learner.head.state_dict().items()},optimizer=optimizer.state_dict(),completed_updates=begin_step+steps,initial_reference='original RL Base',frozen_projector=True),tmp);os.link(tmp,target);tmp.unlink();atomic(run/'COMPLETE.json',dict(status='COMPLETE_B13_SYN_GRPO_SEGMENT',time=stamp(),engineering_only=a.scope=='real16_replay25',completed_updates=begin_step+steps,exposed_scenes=32*steps,weights=ref(target),trace=trace,changed_original_file=False,reference_and_projector_frozen=True),True)
  if a.world>1:dist.barrier()
 if a.world>1:dist.destroy_process_group()
def pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;out=BASE/'launches'/a.scope/f'segment{a.segment:02d}';out.mkdir(parents=True,exist_ok=True)
 with socket.socket() as listener:listener.bind(('127.0.0.1',0));port=listener.getsockname()[1]
 children=[]
 for rank,device in enumerate(devices):
  log=(out/f'rank{rank:02d}.log').open('x');cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'train','--scope',a.scope,'--rank',str(rank),'--world','16','--segment',str(a.segment),'--steps',str(a.steps)];child=subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port)),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,rank))
 running=children;errors=[]
 while running:
  remaining=[]
  for child,log,rank in running:
   rc=child.poll()
   if rc is None:remaining.append((child,log,rank))
   else:log.close();errors.extend([dict(rank=rank,returncode=rc)] if rc else [])
  if errors:
   for child,log,rank in remaining:
    child.terminate()
    try:child.wait(timeout=30)
    except subprocess.TimeoutExpired:child.kill();child.wait()
    log.close()
   atomic(out/'FAILED.json',dict(status='FAILED_B13_SYN_GRPO_GROUP',time=stamp(),ranks=errors),True);raise RuntimeError(errors)
  running=remaining;time.sleep(2)
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_B13_SYN_GRPO_POOL',time=stamp(),scope=a.scope,segment=a.segment),True)
def gate():
 check_code();run=BASE/'runs/real16_replay25/segment01';d=read(run/'COMPLETE.json');assert d['engineering_only'];rows=[read(run/f'rank{k:02d}_FIRST_UPDATE.json') for k in range(16)];assert all(r['gradient']>0 for r in rows);atomic(BASE/'engineering/GRPO16_REPLAY25_GATE.json',dict(status='PASS_B13_SYN_REAL25_GRPO_REAL16',time=stamp(),actual_16_rank_gradients=True,weights_identical_all_ranks=True,reference_and_projector_frozen=True,reward_has_contrast=any(r['reward_std']>1e-6 for r in rows)),True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['train','pool','gate']);p.add_argument('--scope',default='replay25');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=16);p.add_argument('--segment',type=int,default=0);p.add_argument('--steps',type=int,default=256);a=p.parse_args();{'train':lambda:train(a),'pool':lambda:pool(a),'gate':gate}[a.action]()
