"""L1.5 actual frozen-G trajectories and true v1 feedback; no fitted or interpolated plans."""
from b13_common import *
import argparse,concurrent.futures,multiprocessing
BASE=ROOT/'stage2_strength/L15';FIELDS=['score','no_at_fault_collisions','drivable_area_compliance','time_to_collision_within_bound','ego_progress','comfort','driving_direction_compliance']
def score_init():
 os.environ['CUDA_VISIBLE_DEVICES']='';environment('strength_score/'+str(os.getpid()))
def score(job):
 from repair_score import score_group
 return score_group(job)
def prepare():
 environment('strength_manifest');check_code();import numpy as np
 s8=W/'1028-drivor_trajectory_selection_batch8/stage2';meta=read(s8/'manifests/DATA.json');raw=np.load(s8.parent/'analysis/true_feedback/D_C8_original/COMPONENTS.npy',mmap_mode='r');train=np.array(meta['indices']['TRAIN']);v=np.array(raw[train,0,:,0]).mean(1)*100;groups=[train[v<70],train[(v>=70)&(v<=90)],train[v>90]];panel=[]
 for ids,n in zip(groups,[16,16,32]):panel+=sorted(ids.tolist(),key=lambda i:hashlib.sha256(('b13-L15-engineering|'+meta['tokens'][i]).encode()).hexdigest())[:n]
 assert len(panel)==64;atomic(BASE/'CASES.json',dict(status='READY_B13_L15_FIXED_EIGHT_EXPERT_CACHE',time=stamp(),lambda_fixed=1.5,scope='all115434 ordinary scenes; fitting/choice still TRAIN/TUNE only',indices=list(range(115434)),engineering_panel=panel,request_and_cap_both_scaled=True,source_program=read(ROOT/'stage0_sources/V1_CORE_SOURCE_AUDIT.json')['original_expert_program'],all_original_experts_and_Base=True,no_CEM=True),True)
def worker(a):
 environment('strength_collect/'+a.scope+'/'+str(a.rank));check_code();import torch,numpy as np
 from b13_v1_core import Data,B8,S8
 from b10_driver_teacher import load_head,sample_chain
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;data=Data();head=load_head().requires_grad_(False);manifest=read(BASE/'CASES.json');ids=manifest['engineering_panel'] if a.scope=='real16' else manifest['engineering_panel'][:1] if a.scope=='DSW' else manifest['indices'];ids=ids[a.rank::a.world];ordinary=read(B8/'manifests/ORDINARY.json')['rows'];raw=np.load(B8/'analysis/true_feedback/D_C8_original/COMPONENTS.npy',mmap_mode='r');out=BASE/'workers'/a.scope/f'rank{a.rank:03d}';count=0;begin=time.monotonic()
 def fetch(i):
  row=dict(ordinary[i]);assert row['global_index']==i;legacy='/mnt/sjc_workspace/ReCogDrive/'
  if row['metric_cache'].startswith(legacy):row['metric_cache']=str(W/row['metric_cache'][len(legacy):])
  return {k:v.pin_memory() for k,v in data.batch([i]).items()},row,sha(row['metric_cache'])
 def commit(i,plans,states,shifts,future,row):
  feedback=future.result(timeout=1800);scores=np.array(raw[i],copy=True)
  for k in range(1,9):
   for n in range(5):scores[k,n]=[feedback[(k-1)*5+n]['score'][f] for f in FIELDS]
  assert np.isfinite(scores).all() and np.isfinite(plans).all();folder=BASE/'cases'/f'{i:06d}';artifact=npz(folder/'OUTPUTS.npz',trajectories=plans,components=scores,final_states_S0=states,delta=shifts)
  atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_L15_NATIVE_CASE',time=stamp(),index=i,token=row['token'],arrays=artifact,noise_indices=list(range(5)),lambda_fixed=1.5,Base_reused_unchanged=True,all_eight_experts_actual_G=True,trajectory_interpolation=False),True)
 with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=score_init) as scoring,concurrent.futures.ThreadPoolExecutor(1) as reader,concurrent.futures.ThreadPoolExecutor(1) as writer:
  todo=[i for i in ids if not (BASE/f'cases/{i:06d}/COMPLETE.json').exists()];pending=reader.submit(fetch,todo[0]) if todo else None;writers=[]
  for j,i in enumerate(todo):
   e,row,metric_sha=pending.result()
   if j+1<len(todo):pending=reader.submit(fetch,todo[j+1])
   e={k:v.cuda(non_blocking=True) for k,v in e.items()};delta=e['delta']*1.5;plans=np.array(data.plans[i],copy=True);states=np.zeros((9,8,3),np.float32);states[0]=data.states[data.where[i],0,2] if i in data.where else head.norm_odo(torch.tensor(plans[0,0],device='cuda')).cpu().numpy()
   with torch.no_grad():
    for k in range(1,9):
     z=e['z']+e['mask'].float()[...,None]*delta[:,k,None]
     for n in range(5):
      chain,plan=sample_chain(head,z,e['aux'],row['token'],noise=n);plans[k,n]=plan.cpu().numpy()
      if n==0:states[k]=chain[2].cpu().numpy()
   records=[dict(arm=str(k),seed_index=n,trajectory=plans[k,n].tolist()) for k in range(1,9) for n in range(5)];job=dict(token=row['token'],metric_cache=row['metric_cache'],metric_sha256=metric_sha,scoring=read(B1/'configs/repair_final_baseline.json')['scoring'],records=records);future=scoring.submit(score,job);writers.append(writer.submit(commit,i,plans,states,delta[0].cpu().numpy(),future,row))
   if len(writers)>=2:writers.pop(0).result()
   count+=1
   if count%5==0:atomic(out/'LIVE.json',dict(time=stamp(),done=count,total=len(todo),seconds=time.monotonic()-begin))
  for future in writers:future.result()
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_B13_L15_COLLECT_RANK',time=stamp(),scenes=len(ids),new_scenes=count,rank=a.rank,world=a.world,requires_grad_false=True),True)
def pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;out=BASE/'pools'/a.scope/f'{a.pool:02d}';out.mkdir(parents=True,exist_ok=True);children=[];begin=time.monotonic()
 for j in range(64):
  rank=a.pool*64+j;log=(out/f'rank{rank:03d}.log').open('x');cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--scope',a.scope,'--rank',str(rank),'--world',str(a.world)];children.append((subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j%16]),stdout=log,stderr=subprocess.STDOUT),log,rank))
 errors=[]
 for child,log,rank in children:
  rc=child.wait();log.close()
  if rc:errors.append(dict(rank=rank,returncode=rc))
 assert not errors,errors
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_B13_L15_COLLECT_POOL',time=stamp(),pool=a.pool,scope=a.scope,devices=16,inference_processes_per_device=4,seconds=time.monotonic()-begin),True)
def gate():
 check_code();import numpy as np
 data=read(BASE/'CASES.json');rows=[]
 for rank in range(64):
  d=read(BASE/f'workers/real16/rank{rank:03d}/COMPLETE.json');assert d['scenes']==1
 for i in data['engineering_panel']:
  d=read(BASE/f'cases/{i:06d}/COMPLETE.json');z=np.load(d['arrays']['path']);assert z['trajectories'].shape==(9,5,8,3) and z['components'].shape==(9,5,7) and np.isfinite(z['components']).all();rows.append(i)
 atomic(BASE/'REAL16_GATE.json',dict(status='PASS_B13_L15_16GPU_FOUR_INFERENCE_PROCESSES',time=stamp(),scenes=len(rows),all_five_noises_and_true_feedback=True,training_stacking=False),True)
def accept(a):
 check_code();import numpy as np
 cases=read(BASE/'CASES.json');folder=BASE/'merged'/a.merge_name;folder.mkdir(parents=True,exist_ok=False);shape=(115434,9,5,8,3);trajs=np.lib.format.open_memmap(folder/'TRAJECTORIES.npy',mode='w+',dtype=np.float32,shape=shape);scores=np.lib.format.open_memmap(folder/'COMPONENTS.npy',mode='w+',dtype=np.float64,shape=(115434,9,5,7));teacher=read(W/'1101-repair_selection_integration_batch11/stage4/teacher32/COMPLETE.json');ids=np.load(teacher['result']['path'])['indices'];where={int(i):j for j,i in enumerate(ids)};targets=np.zeros((len(ids),9,8,3),np.float32)
 for i in cases['indices']:
  record=read(BASE/f'cases/{i:06d}/COMPLETE.json');z=np.load(record['arrays']['path']);assert record['lambda_fixed']==1.5 and np.isfinite(z['trajectories']).all() and np.isfinite(z['components']).all();trajs[i]=z['trajectories'];scores[i]=z['components']
  if i in where:targets[where[i]]=z['final_states_S0']
 trajs.flush();scores.flush();payload=npz(folder/'FINAL_TEACHER32.npz',indices=ids,final_states=targets);atomic(BASE/'merged/COMPLETE.json',dict(status='COMPLETE_B13_L15_ACTUAL_G_FULL_CACHE',time=stamp(),scenes=115434,trajectories=ref(folder/'TRAJECTORIES.npy'),components=ref(folder/'COMPONENTS.npy'),teacher_final=payload,actual_five_noise_feedback=True,TEST_not_used_to_select_configuration=True),True);print('B13_L15_FULL_CACHE_ACCEPTED',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker','pool','gate','accept']);p.add_argument('--scope',default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=256);p.add_argument('--pool',type=int,default=0);p.add_argument('--merge-name',default='v1');a=p.parse_args();{'prepare':prepare,'worker':lambda:worker(a),'pool':lambda:pool(a),'gate':gate,'accept':lambda:accept(a)}[a.action]()
