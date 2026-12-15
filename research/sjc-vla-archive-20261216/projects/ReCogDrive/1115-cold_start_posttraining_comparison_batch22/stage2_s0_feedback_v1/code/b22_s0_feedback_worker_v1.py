"""Actual IL G feedback for four K and three fixed doses; raw v2 policy evidence retained."""
from b21_native_setup_v1 import *
native_setup('feedback_entry/'+str(os.getpid()))
sys.path.insert(0,str(ROOT/'frozen/feedback_v1'))
from b13_common import *
import resource

import argparse,collections,concurrent.futures,multiprocessing
LIBRARY_PATH=Path(os.environ['B21_LIBRARY_PATH']);LIBRARY=read(LIBRARY_PATH);PHYSICAL=read(os.environ['B21_PHYSICAL_INPUTS'])
BASE=TASKROOT/'REPAIR_S0/feedback/v1'
DOSES=[float(LIBRARY['dose'])]
def baseline_plans(case):
 import numpy as np
 if PHYSICAL['source_scope'] in ['B21_measured_TRAIN_TUNE_raw_prefix','B22_S0_NEW_RAW_AND_BASE']:
  global BASE_MAPPING,BASE_OPENED
  if 'BASE_MAPPING' not in globals():
   proof=read(PHYSICAL['driver_conditions']['path']);BASE_MAPPING=np.load(proof['mapping'],mmap_mode='r');BASE_OPENED={};globals()['BASE_PATHS']=proof['shards']
  shard,offset=map(int,BASE_MAPPING[case['global_index']]);assert shard>=0 and case['population']=='TRAIN'
  if shard not in BASE_OPENED:BASE_OPENED[shard]=np.load(Path(BASE_PATHS[shard])/'trajectories.npy',mmap_mode='r')
  return np.array(BASE_OPENED[shard][offset][:1],np.float32)
 p=IL/'predictions'/case['population']/case['token']/'COMPLETE.json'
 if p.exists():
  d=read(p);assert d['original_unmodified_IL'] and d['token']==case['token'];return np.array(np.load(d['artifact']['path'])['trajectories'],np.float32)
 # Independent TEST acceptance reused five seed-specific original records.
 d=read(IL/'scores'/case['population']/case['token']/'COMPLETE.json');model=read(IL/'resources/MODEL.json');paths=d['trajectory_sources'];assert len(paths)==5
 result=[]
 for n,p in enumerate(paths):
  assert sha(p['path'])==p['sha256'];row=read(p['path']);assert row['valid'] and row['token']==case['token'] and row['seed_index']==n and row['seed']==seed(case['token'],n);assert row['checkpoint_sha256']==model['checkpoint']['sha256'] and row['inference_protocol_sha256']==model['old_protocol']['sha256'];result.append(row['trajectory'])
 result=np.asarray(result,np.float32);assert result.shape==(5,8,3) and np.isfinite(result).all();return result

def root(K,scope):return BASE/f'K{K}'/scope

def worker(a):
 environment(f'IL_full_feedback/{a.scope}/K{a.K}/{a.rank}');check_code();import numpy as np,torch
 entire_start=time.perf_counter();cpu_start=time.process_time();sample_calls=0
 from b13_il_library import Inputs,head
 from b10_driver_teacher import sample_chain
 from b22_s0_metric_v1 import initialize,score_bundle
 torch.set_num_threads(1);assert torch.cuda.device_count()==1;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 manifest=read(PHYSICAL['cases']['path']);cases=manifest['cases'];teacher_ids=set(manifest['teacher32']);assert a.K==LIBRARY['K'];slots=list(range(a.K+1));inputs=Inputs(PHYSICAL['driver_conditions']['path']);model=head();destination=root(a.K,a.scope);unit=np.load(LIBRARY['artifact']['path'])['delta'];assert unit.shape==(a.K+1,384)
 assert read(PHYSICAL['native_head_source']['path'])['weights']['sha256']==read(RUN/'behavior_teacher/COMPLETE.json')['weights']['sha256']
 from b16_cross_kv import CrossKV
 cache=CrossKV(model);original_sample_chain=sample_chain
 def cached_sample(*args,**kwargs):
  nonlocal sample_calls
  sample_calls+=1
  cache.begin(True)
  try:return original_sample_chain(*args,**kwargs)
  finally:cache.end()
 sample_chain=cached_sample
 if a.scope=='formal':
  assert LIBRARY['status']=='FROZEN_B21_FIXED_DIRECTION_K32_LIBRARY' and LIBRARY['K']==32 and LIBRARY['dose']==1.
  assert LIBRARY_PATH.resolve()==W/'1113-minimal_repair_workflow_cost_batch21/G1_FULL_REFERENCE/library/v1/COMPLETE.json'
  assert PHYSICAL['source_scope']=='B22_S0_NEW_RAW_AND_BASE'
  assert read(TASKROOT/'shared_prefix/Base_S0/formal/COMPLETE.json')['status']=='PASS_B22_S0_FULL_BASE_AND_FIXED_NEIGHBOR_CONTEXT'
 if a.scope=='test16':
  indices=read(NV/'resources/DATA.json')['indices']['TEST'][:64]
 elif a.scope in ['DSW','real16','fast16']:
  indices=manifest['teacher32'][:1 if a.scope=='DSW' else 128]
 elif a.scope.startswith('panel'):
  indices=manifest['teacher32'][:a.panel_scenes]
 else:indices=read(NV/'resources/DATA.json')['indices']['TRAIN']
 indices=indices[a.rank::a.world];begin=time.monotonic();parity=[]
 with concurrent.futures.ProcessPoolExecutor(2,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) as scorer,concurrent.futures.ThreadPoolExecutor(1) as writer:
  pending=[]
  def commit(case,plans,delta,target,future):
   output=future.result(timeout=3600);baseline=output['Base'];first=baseline[0];states=np.zeros((len(DOSES),a.K+1,1,*first['states'].shape),np.float64);terms=np.zeros((len(DOSES),a.K+1,1,3),np.float64);components=np.zeros((len(DOSES),a.K+1,1,6),np.float64);weighted=np.zeros((len(DOSES),a.K+1,1,len(first['weighted_metrics'])),np.float64);weights=np.zeros_like(weighted);multiplicative=np.zeros((len(DOSES),a.K+1,1),np.float64);own=np.zeros_like(multiplicative);marginal=np.zeros_like(multiplicative)
   def place(l,k,n,p):
    states[l,k,n]=p['states'];terms[l,k,n]=p['terms'];components[l,k,n]=p['components'];weighted[l,k,n]=p['weighted_metrics'];weights[l,k,n]=p['weighted_weights'];multiplicative[l,k,n]=p['multiplicative']
   for n,p in enumerate(baseline):
    assert abs(p['conditional_ePDMS']-case['base_own'][n])<1e-8
    for l in range(len(DOSES)):place(l,0,n,p);own[l,0,n]=case['base_own'][n]
   for r in output['records']:
    l,k=map(int,r['arm'].split(':'));n=r['noise'];place(l,k,n,r['policy']);own[l,k,n]=r['conditional_ePDMS'];marginal[l,k,n]=r['population_marginal_scaled'];assert abs(r['baseline_ePDMS']-case['base_own'][n])<1e-8
   arrays=dict(trajectories=plans,delta=delta,states=states,terms=terms,components=components,weighted_metrics=weighted,weighted_weights=weights,multiplicative=multiplicative,conditional_own=own,conditional_marginal=marginal)
   if target is not None:arrays['teacher_final']=target
   artifact=npz(destination/'cases'/case['token']/'OUTPUTS.npz',**arrays);atomic(destination/'cases'/case['token']/'COMPLETE.json',dict(status='COMPLETE_B22_S0_TRAIN_CANDIDATE_FEEDBACK',time=stamp(),index=case['global_index'],token=case['token'],population=case['population'],previous=case['previous'],following=case['following'],start_time=first['start_time'],log_name=first['log_name'],frame_type=first['frame_type'],K=a.K,doses=DOSES,slots=slots,arrays=artifact,teacher32=target is not None,library=ref(LIBRARY_PATH),Base_feedback_reused=True,conditional_scores_not_joint_policy=True),True)
  for j,i in enumerate(indices):
   case=dict(cases[i])
   case['baseline_root']=PHYSICAL['baseline_root']
   if (destination/'cases'/case['token']/'COMPLETE.json').exists():continue
   data=inputs.one(i);z=torch.tensor(data['z'],device='cuda')[None];mask=torch.tensor(data['mask'],device='cuda');aux=torch.tensor(data['aux'],device='cuda')[None];delta=unit[None].copy();assert np.array_equal(delta[:,0],np.zeros((len(DOSES),384),np.float32));plans=np.zeros((len(DOSES),a.K+1,1,8,3),np.float32);target=np.zeros((len(DOSES),a.K+1,8,3),np.float32) if i in teacher_ids else None
   plans[:,0]=baseline_plans(case)[None]
   with torch.no_grad():
    if target is not None:
     endpoint,native=sample_chain(model,z,aux,case['token'],noise=0);err=float(np.max(abs(native.cpu().numpy()-plans[0,0,0])));assert err<2e-4,(i,err)
     target[:,0]=endpoint[2].cpu().numpy()
    for l in range(len(DOSES)):
     for k in range(1,a.K+1):
      edited=z+mask[None,:,None].float()*torch.tensor(delta[l,k],device='cuda')[None,None]
      for n in range(1):
       endpoint,plan=sample_chain(model,edited,aux,case['token'],noise=n);plans[l,k,n]=plan.cpu().numpy()
       if a.scope=='DSW' and n==0 and k in [1,a.K]:
        e0,p0=original_sample_chain(model,edited,aux,case['token'],noise=n);err=float((p0-plan).abs().max());ee=float((e0-endpoint).abs().max());assert err<2e-4 and ee<1e-6;parity.append(dict(candidate=k,maximum_trajectory_error=err,maximum_endpoint_error=ee))
       if target is not None and n==0:target[l,k]=endpoint[2].cpu().numpy()
   job=dict(case=case,engineering_reference_S0=(PHYSICAL['source_scope']!='B22_S0_NEW_RAW_AND_BASE'),records=[dict(arm=f'{l}:{k}',noise=n,trajectory=plans[l,k,n]) for l in range(len(DOSES)) for k in range(1,a.K+1) for n in range(1)])
   pending.append(writer.submit(commit,case,plans,delta,target,scorer.submit(score_bundle,job)))
   if len(pending)>=4:pending.pop(0).result()
   if j%5==0:atomic(destination/f'workers/rank{a.rank:03d}/LIVE.json',dict(time=stamp(),done=j+1,total=len(indices),seconds=time.monotonic()-begin,actual_G=True,one_dose=True,sampler='unchanged_scalar_native_five_steps_with_exact_KV_reuse'))
  for future in pending:future.result()
 marker=destination/f'workers/rank{a.rank:03d}/COMPLETE.json'
 if not marker.exists():atomic(marker,dict(status='COMPLETE_B22_S0_TRAIN_FEEDBACK_RANK',time=stamp(),K=a.K,scope=a.scope,scenes=len(indices),indices=indices,physical_device=os.getenv('K32_PHYSICAL_DEVICE','DSW'),device=torch.cuda.get_device_name(0),worker_wall_seconds=time.perf_counter()-entire_start,processing_wall_seconds=time.monotonic()-begin,worker_CPU_seconds=time.process_time()-cpu_start,scoring_children_CPU_seconds=resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime+resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime,original_G5_calls=sample_calls,new_scoring_candidate_trajectories=len(indices)*32,updated_parameters=0,total_resident_parameters=sum(p.numel() for p in model.parameters()),peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),memory_is_per_worker_process_not_device_sum=True),True)
 if a.scope=='DSW':atomic(BASE/f'K{a.K}/DSW_GATE.json',dict(status='PASS_B13_IL_FULL_FEEDBACK_DSW',time=stamp(),K=a.K,one_dose=True,TRAIN_feedback_S0_only=True,raw_policy_states_float64=True,exact_per_call_KV_parity=parity,head_identity=ref(PHYSICAL['native_head_source']['path'])),True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--scope',default='formal');p.add_argument('--panel-scenes',type=int,default=6);p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1);a=p.parse_args();a.K=LIBRARY['K'];a.fast=True;worker(a)
