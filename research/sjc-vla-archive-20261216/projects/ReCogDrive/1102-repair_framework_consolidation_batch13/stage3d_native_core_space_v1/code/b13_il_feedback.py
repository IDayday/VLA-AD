"""Actual IL G feedback for four K and three fixed doses; raw v2 policy evidence retained."""
from b13_common import *
import argparse,collections,concurrent.futures,multiprocessing
BASE=RUN/'full_feedback/v1'
DOSES=[1.,1.5,2.]
def baseline_plans(case):
 import numpy as np
 p=IL/'predictions'/case['population']/case['token']/'COMPLETE.json'
 if p.exists():
  d=read(p);assert d['original_unmodified_IL'] and d['token']==case['token'];return np.array(np.load(d['artifact']['path'])['trajectories'],np.float32)
 # Independent TEST acceptance reused five seed-specific original records.
 d=read(IL/'scores'/case['population']/case['token']/'COMPLETE.json');model=read(IL/'resources/MODEL.json');paths=d['trajectory_sources'];assert len(paths)==5
 result=[]
 for n,p in enumerate(paths):
  assert sha(p['path'])==p['sha256'];row=read(p['path']);assert row['valid'] and row['token']==case['token'] and row['seed_index']==n and row['seed']==seed(case['token'],n);assert row['checkpoint_sha256']==model['checkpoint']['sha256'] and row['inference_protocol_sha256']==model['old_protocol']['sha256'];result.append(row['trajectory'])
 result=np.asarray(result,np.float32);assert result.shape==(5,8,3) and np.isfinite(result).all();return result
def prepare():
 environment('IL_full_feedback_prepare','v2');check_code();import pandas as pd,numpy as np
 from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping
 meta=read(NV/'resources/DATA.json');cases=[None]*115434
 for pop in ['TRAIN','TUNE','TEST']:
  summary=read(IL/f'summary/{pop}/COMPLETE.json');frames=[pd.read_csv(next(r for r in summary['rows'] if r['noise']==n)['CSV']['path'],float_precision='round_trip').set_index('index') for n in range(5)];mapping=infer_start_adjacent_mapping(frames[0].reset_index());following={v:k for k,v in mapping.items()}
  def one(i):
   c=dict(meta['rows'][i],population=pop);saved=read(IL/'scores'/pop/c['token']/'COMPLETE.json');c.update(cache=saved['cache'],previous=mapping.get(c['token']),following=following.get(c['token']),base_own=[float(f.loc[i,'score']*100) for f in frames]);return i,c
  with concurrent.futures.ThreadPoolExecutor(32) as pool:
   for i,c in pool.map(one,meta['indices'][pop]):cases[i]=c
 assert all(cases) and len({c['token'] for c in cases})==len(cases)
 teacher=read(W/'1101-repair_selection_integration_batch11/stage4/teacher32/COMPLETE.json');ids=np.load(teacher['result']['path'])['indices'].tolist();assert len(ids)==32768 and set(ids)<=set(meta['indices']['TRAIN'])
 atomic(BASE/'CASES.json',dict(status='READY_B13_IL_FULL_FEEDBACK_MANIFEST',time=stamp(),cases=cases,teacher32=ids,K_menu=[7,8,9,10],doses=DOSES,source=ref(IL/'resources/MODEL.json'),only_TRAIN_fitted=True),True)
def root(K,scope):return BASE/f'K{K}'/scope
def worker(a):
 environment(f'IL_full_feedback/{a.scope}/K{a.K}/{a.rank}');check_code();import numpy as np,torch
 from b13_il_library import Bank,Inputs,head
 from b10_driver_teacher import sample_chain
 if getattr(a,'fast',False):
  from b13_v2_fast_score import initialize,score_bundle
 else:
  from b13_v2_metric import initialize,score_bundle
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 manifest=read(BASE/'CASES.json');cases=manifest['cases'];teacher_ids=set(manifest['teacher32']);selection=read(RUN/f'library_search/v1/K{a.K}/BANK_SELECTION_CANONICAL.json');slots=selection['slots'];assert len(slots)==a.K+1 and slots[0]==0;bank=Bank(a.K,-1);inputs=Inputs();model=head();destination=root(a.K,a.scope)
 if a.scope=='test16':
  indices=read(NV/'resources/DATA.json')['indices']['TEST'][:64]
 elif a.scope in ['DSW','real16','fast16']:
  indices=manifest['teacher32'][:1 if a.scope=='DSW' else 64]
 else:indices=list(range(115434))
 indices=indices[a.rank::a.world];begin=time.monotonic()
 with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) as scorer,concurrent.futures.ThreadPoolExecutor(1) as writer:
  pending=[]
  def commit(case,plans,delta,target,future):
   output=future.result(timeout=3600);baseline=output['Base'];first=baseline[0];states=np.zeros((3,a.K+1,5,*first['states'].shape),np.float64);terms=np.zeros((3,a.K+1,5,3),np.float64);components=np.zeros((3,a.K+1,5,6),np.float64);weighted=np.zeros((3,a.K+1,5,len(first['weighted_metrics'])),np.float64);weights=np.zeros_like(weighted);multiplicative=np.zeros((3,a.K+1,5),np.float64);own=np.zeros_like(multiplicative);marginal=np.zeros_like(multiplicative)
   def place(l,k,n,p):
    states[l,k,n]=p['states'];terms[l,k,n]=p['terms'];components[l,k,n]=p['components'];weighted[l,k,n]=p['weighted_metrics'];weights[l,k,n]=p['weighted_weights'];multiplicative[l,k,n]=p['multiplicative']
   for n,p in enumerate(baseline):
    assert abs(p['conditional_ePDMS']-case['base_own'][n])<1e-8
    for l in range(3):place(l,0,n,p);own[l,0,n]=case['base_own'][n]
   for r in output['records']:
    l,k=map(int,r['arm'].split(':'));n=r['noise'];place(l,k,n,r['policy']);own[l,k,n]=r['conditional_ePDMS'];marginal[l,k,n]=r['population_marginal_scaled'];assert abs(r['baseline_ePDMS']-case['base_own'][n])<1e-8
   arrays=dict(trajectories=plans,delta=delta,states=states,terms=terms,components=components,weighted_metrics=weighted,weighted_weights=weights,multiplicative=multiplicative,conditional_own=own,conditional_marginal=marginal)
   if target is not None:arrays['teacher_final']=target
   artifact=npz(destination/'cases'/case['token']/'OUTPUTS.npz',**arrays);atomic(destination/'cases'/case['token']/'COMPLETE.json',dict(status='COMPLETE_B13_IL_FULL_CANDIDATE_FEEDBACK',time=stamp(),index=case['global_index'],token=case['token'],population=case['population'],previous=case['previous'],following=case['following'],start_time=first['start_time'],log_name=first['log_name'],frame_type=first['frame_type'],K=a.K,doses=DOSES,slots=slots,arrays=artifact,teacher32=target is not None,library=ref(RUN/f'library_search/v1/K{a.K}/BANK_SELECTION_CANONICAL.json'),Base_feedback_reused=True,conditional_scores_not_joint_policy=True),True)
  for j,i in enumerate(indices):
   case=cases[i]
   if (destination/'cases'/case['token']/'COMPLETE.json').exists():continue
   data=inputs.one(i);z=torch.tensor(data['z'],device='cuda')[None];mask=torch.tensor(data['mask'],device='cuda');aux=torch.tensor(data['aux'],device='cuda')[None];mean=z[0,mask].mean(0).cpu().numpy();unit=bank.shifts(mean,1.)[slots];delta=np.stack([np.float32(l)*unit for l in DOSES]);assert np.array_equal(delta[:,0],np.zeros((3,384),np.float32));plans=np.zeros((3,a.K+1,5,8,3),np.float32);target=np.zeros((3,a.K+1,8,3),np.float32) if i in teacher_ids else None
   plans[:,0]=baseline_plans(case)[None]
   with torch.no_grad():
    endpoint,native=sample_chain(model,z,aux,case['token'],noise=0);err=float(np.max(abs(native.cpu().numpy()-plans[0,0,0])));assert err<2e-4,(i,err)
    if target is not None:target[:,0]=endpoint[2].cpu().numpy()
    for l in range(3):
     for k in range(1,a.K+1):
      edited=z+mask[None,:,None].float()*torch.tensor(delta[l,k],device='cuda')[None,None]
      for n in range(5):
       endpoint,plan=sample_chain(model,edited,aux,case['token'],noise=n);plans[l,k,n]=plan.cpu().numpy()
       if target is not None and n==0:target[l,k]=endpoint[2].cpu().numpy()
   job=dict(case=case,records=[dict(arm=f'{l}:{k}',noise=n,trajectory=plans[l,k,n]) for l in range(3) for k in range(1,a.K+1) for n in range(5)])
   pending.append(writer.submit(commit,case,plans,delta,target,scorer.submit(score_bundle,job)))
   if len(pending)>=2:pending.pop(0).result()
   if j%5==0:atomic(destination/f'workers/rank{a.rank:03d}/LIVE.json',dict(time=stamp(),done=j+1,total=len(indices),seconds=time.monotonic()-begin,actual_G=True,three_doses=True))
  for future in pending:future.result()
 marker=destination/f'workers/rank{a.rank:03d}/COMPLETE.json'
 if not marker.exists():atomic(marker,dict(status='COMPLETE_B13_IL_FULL_FEEDBACK_RANK',time=stamp(),K=a.K,scope=a.scope,scenes=len(indices)),True)
 if a.scope=='DSW':atomic(BASE/'DSW_GATE.json',dict(status='PASS_B13_IL_FULL_FEEDBACK_DSW',time=stamp(),K=a.K,three_doses=True,five_noises=True,raw_policy_states_float64=True),True)
def pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;sub=getattr(a,'sub',-1);folder=root(a.K,a.scope)/f'pools/{a.pool:02d}';folder=folder if sub<0 else folder/f'slices/{sub:02d}';folder.mkdir(parents=True,exist_ok=True);children=[]
 logs=folder/'attempts'/os.environ.get('RECOG_POOL_TASK','manual');logs.mkdir(parents=True,exist_ok=False)
 for j in range(64):
  r=a.pool*64+j+(512*sub if sub>=0 else 0);world=2048 if sub>=0 else a.world;log=(logs/f'rank{r:03d}.log').open('x');command=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--K',str(a.K),'--scope',a.scope,'--rank',str(r),'--world',str(world)]
  if getattr(a,'fast',False):command.append('--fast')
  child=subprocess.Popen(command,env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[j%16]),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,r))
 failed=[]
 for child,log,r in children:
  rc=child.wait();log.close()
  if rc:failed.append(dict(rank=r,returncode=rc))
 assert not failed,failed
 atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_IL_FULL_FEEDBACK_POOL',time=stamp(),K=a.K,scope=a.scope,pool=a.pool),True)
def gate(a):
 check_code();import numpy as np
 m=read(BASE/'CASES.json');rows=[]
 for i in m['teacher32'][:64]:
  c=m['cases'][i];d=read(root(a.K,'real16')/'cases'/c['token']/'COMPLETE.json');z=np.load(d['arrays']['path']);assert z['delta'].shape==(3,a.K+1,384);assert z['terms'].shape==(3,a.K+1,5,3);assert z['states'].dtype==np.float64;assert z['teacher_final'].shape==(3,a.K+1,8,3);assert all(np.isfinite(z[k]).all() for k in z.files);assert np.array_equal(z['delta'][1],np.float32(1.5)*z['delta'][0]);assert np.array_equal(z['delta'][2],np.float32(2)*z['delta'][0]);rows.append(i)
 atomic(BASE/'REAL16_GATE.json',dict(status='PASS_B13_IL_FULL_FEEDBACK_REAL16',time=stamp(),scenes=len(rows),K=a.K,three_doses=True,five_noises=True,inference_processes_per_GPU=4,teacher_final_and_raw_v2_states_retained=True),True)
def fast_gate(a):
 check_code();import numpy as np
 manifest=read(BASE/'CASES.json');errors=[]
 for i in manifest['teacher32'][:64]:
  case=manifest['cases'][i];old=np.load(read(root(a.K,'real16')/'cases'/case['token']/'COMPLETE.json')['arrays']['path']);new=np.load(read(root(a.K,'fast16')/'cases'/case['token']/'COMPLETE.json')['arrays']['path']);assert set(old.files)==set(new.files)
  for name in old.files:
   assert old[name].dtype==new[name].dtype;error=float(np.max(abs(old[name]-new[name])));assert error<1e-10,(i,name,error);errors.append(error)
 atomic(BASE/'FAST16_GATE.json',dict(status='PASS_B13_IL_EXACT_SCORE_MEMO_REAL16',time=stamp(),scenes=64,candidate_trajectories=64*3*a.K*5,maximum_array_error=max(errors),all_raw_states_trajectories_and_scores_checked=True,original_full_jobs_unchanged=True),True)
def slice_join(a):
 check_code();folder=root(a.K,a.scope)/f'pools/{a.pool:02d}';rows=[read(folder/f'slices/{s:02d}/COMPLETE.json') for s in range(4)];assert all(r['status']=='COMPLETE_B13_IL_FULL_FEEDBACK_POOL' for r in rows);atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_IL_FULL_FEEDBACK_POOL',time=stamp(),K=a.K,scope=a.scope,pool=a.pool,split_into4_shorter_tasks=True,exact_metric_memoization=True),True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker','pool','gate','fast_gate','slice_join']);p.add_argument('--K',type=int,default=10);p.add_argument('--scope',default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=512);p.add_argument('--pool',type=int,default=0);p.add_argument('--sub',type=int,default=-1);p.add_argument('--fast',action='store_true');a=p.parse_args();{'prepare':prepare,'worker':lambda:worker(a),'pool':lambda:pool(a),'gate':lambda:gate(a),'fast_gate':lambda:fast_gate(a),'slice_join':lambda:slice_join(a)}[a.action]()
