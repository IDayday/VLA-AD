"""Matched DIRECT3 vs TWO_TO_THREE from native G; checkpoint/recovery inside batch13 only."""
from b21_native_setup_v1 import native_setup
native_setup('A_training/'+str(__import__('os').getpid()))
from b13_common import *
import resource
import argparse,math
def main(a):
 cfg=read(a.config);environment('v1_train/'+cfg['name']+'/'+a.scope+'/'+str(a.rank));check_code()
 import torch,numpy as np,torch.distributed as dist
 from torch.nn.parallel import DistributedDataParallel as DDP
 from concurrent.futures import ThreadPoolExecutor
 from b13_v1_core import Data,make_model
 run=Path(cfg.get('workflow_root',ROOT/'stage1_workflow'))/'runs'/cfg['name']/a.scope
 if (run/'COMPLETE.json').exists():assert read(run/'COMPLETE.json')['status']=='COMPLETE_B13_CORE_COURSE';return
 measured_start=time.perf_counter();measured_cpu=time.process_time();actual_updates=0;actual_local_scene_exposures=0;actual_executed_scene_exposures=0;epoch_metrics=[]
 torch.cuda.set_device(0);torch.set_num_threads(1);torch.manual_seed(cfg['seed']);data=Data(cfg);model=make_model(cfg).cuda();run.mkdir(parents=True,exist_ok=True)
 updated_parameter_count=sum(p.numel() for p in model.bridge.parameters() if p.requires_grad);assert updated_parameter_count==33742467
 total_parameter_count=sum(p.numel() for p in model.parameters());frozen_parameter_count=total_parameter_count-updated_parameter_count
 if a.world>1:dist.init_process_group('nccl',rank=a.rank,world_size=a.world)
 ddp=DDP(model,device_ids=[0],broadcast_buffers=False) if a.world>1 else model;params=[p for p in model.bridge.parameters() if p.requires_grad];optimizer=None
 def save(path,payload):
  assert not path.exists();tmp=path.with_suffix('.tmp');torch.save(payload,tmp);os.link(tmp,path);tmp.unlink()
 latest=max([0]+[n for n in range(1,5) if (run/f'epoch{n}/COMPLETE.json').exists()])
 if latest:
  saved=torch.load(run/f'epoch{latest}/weights.pt',map_location='cuda',weights_only=False);model.bridge.load_state_dict(saved['bridge'])
 for epoch in range(1,5):
  calls=3 if cfg['course']=='DIRECT3' or epoch>2 else 2;model.set_calls(calls)
  if epoch in (1,3):optimizer=torch.optim.AdamW(params,lr=cfg['learning_rate'],weight_decay=.0001)
  if epoch<=latest:
   if epoch==latest and latest not in (2,4):optimizer.load_state_dict(saved['optimizer'])
   continue
  folder=run/f'epoch{epoch}';folder.mkdir(parents=True,exist_ok=True);before=model.frozen_hash();order=np.random.default_rng(cfg['seed']+epoch).permutation(data.ids);batch=cfg['global_batch'];order=order[:a.steps*batch] if a.steps else order;chunks=[order[j:j+batch] for j in range(0,len(order),batch)];start=time.monotonic();trace=[]
  def fetch(ids):
   n=math.ceil(len(ids)/a.world)*a.world;local=np.r_[ids,np.repeat(ids[0],n-len(ids))][a.rank::a.world];valid=np.arange(len(local))*a.world+a.rank<len(ids);return local,valid,{k:v.pin_memory() for k,v in data.batch(local).items()}
  loop_start=time.perf_counter();epoch_update_start=actual_updates;epoch_valid_start=actual_local_scene_exposures;epoch_executed_start=actual_executed_scene_exposures
  with ThreadPoolExecutor(1) as pool:
   pending=pool.submit(fetch,chunks[0])
   for step,ids in enumerate(chunks):
    local,valid,e=pending.result()
    if step+1<len(chunks):pending=pool.submit(fetch,chunks[step+1])
    e={k:v.cuda(non_blocking=True) for k,v in e.items()};optimizer.zero_grad(set_to_none=True);o=ddp(e);loss=16*(o['endpoints'][:,:,-1]-e['target']).square().mean((1,2,3));weight=torch.tensor(valid,device='cuda');(loss*weight*a.world/len(ids)).sum().backward();grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    position=((epoch-1)%2)*math.ceil(len(data.ids)/batch)+step;total=2*math.ceil(len(data.ids)/batch);lr=cfg['learning_rate']*(.1+.9*.5*(1+math.cos(math.pi*position/total)))
    for group in optimizer.param_groups:group['lr']=lr
    optimizer.step();actual_updates+=1;actual_local_scene_exposures+=int(sum(valid));actual_executed_scene_exposures+=len(local)
    if step==0:atomic(folder/f'rank{a.rank:02d}_EXPOSURE.json',dict(indices=local.tolist(),valid=valid.tolist(),calls=calls,epoch=epoch),True)
    if a.rank==0 and (step==0 or (step+1)%20==0):
     v=dict(time=stamp(),epoch=epoch,calls=calls,step=step+1,total=len(chunks),loss=float(loss.mean()),gradient=float(grad),learning_rate=lr,seconds=time.monotonic()-start);trace.append(v);atomic(folder/'LIVE.json',v)
  torch.cuda.synchronize();loop_seconds=time.perf_counter()-loop_start
  epoch_metrics.append(dict(epoch=epoch,loop_wall_seconds=loop_seconds,global_valid_scene_exposures=len(order),
   local_valid_scene_exposures=actual_local_scene_exposures-epoch_valid_start,
   local_executed_scene_exposures=actual_executed_scene_exposures-epoch_executed_start,
   global_optimizer_updates=actual_updates-epoch_update_start,
   mean_step_seconds=loop_seconds/max(actual_updates-epoch_update_start,1),
   global_valid_scenes_per_second=len(order)/max(loop_seconds,1e-12)))
  assert model.frozen_hash()==before
  digest=hashlib.sha256()
  for k,v in sorted(model.bridge.state_dict().items()):digest.update(k.encode());digest.update(v.detach().cpu().numpy().tobytes())
  atomic(folder/f'rank{a.rank:02d}_FINAL.json',dict(status='COMPLETE_B13_CORE_RANK',time=stamp(),weights_sha256=digest.hexdigest(),frozen_hash=before,exposed=len(order)),True)
  if a.world>1:dist.barrier()
  if a.rank==0:
   assert len({read(folder/f'rank{r:02d}_FINAL.json')['weights_sha256'] for r in range(a.world)})==1
   save(folder/'weights.pt',dict(bridge={k:v.detach().cpu() for k,v in model.bridge.state_dict().items()},optimizer=optimizer.state_dict(),config=cfg,epoch=epoch));atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_CORE_EPOCH',time=stamp(),epoch=epoch,calls=calls,exposed=len(order),trace=trace,weights=ref(folder/'weights.pt'),engineering_only=bool(a.steps)),True)
  if a.world>1:dist.barrier()
 if a.rank==0:atomic(run/'COMPLETE.json',dict(status='COMPLETE_B13_CORE_COURSE',time=stamp(),course=cfg['course'],epochs=4,engineering_only=bool(a.steps),no_historical_learned_init=True),True)
 measured=dict(status='COMPLETE_B21_A_RANK_COST',time=stamp(),rank=a.rank,world=a.world,scope=a.scope,
  wall_seconds=time.perf_counter()-measured_start,CPU_seconds=time.process_time()-measured_cpu,
  peak_GPU_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),
  total_resident_parameters=total_parameter_count,frozen_parameters=frozen_parameter_count,
  unique_training_scenes=len(data.ids),completed_epochs=len(epoch_metrics),epoch_metrics=epoch_metrics,
  training_loop_wall_seconds=sum(x['loop_wall_seconds'] for x in epoch_metrics),
  actual_local_executed_scene_exposures=actual_executed_scene_exposures,
  peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
  actual_optimizer_updates=actual_updates,actual_local_valid_scene_exposures=actual_local_scene_exposures,
  candidate_exposures=actual_local_scene_exposures*data.candidates,updated_parameters=updated_parameter_count,
  calls_per_auxiliary=3,forward_candidate_A3=actual_local_scene_exposures*data.candidates,
  source_frozen_kernel='b13_v1_train.py',only_low_cost_integer_counters_in_hot_loop=True,
  formal_no_dispatch_or_profiler=True,engineering_only=bool(a.steps))
 atomic(run/f'rank{a.rank:02d}_COST.json',measured,True)
 if a.world>1:dist.destroy_process_group()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--scope',default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1);p.add_argument('--steps',type=int,default=0);main(p.parse_args())
