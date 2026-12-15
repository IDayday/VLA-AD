"""A64: improve only initial IL/v2 failures still lacking a high-quality endpoint."""
from b13_common import *
import argparse,concurrent.futures,multiprocessing
BASE=RUN/'pair_strengthening/A64_WARM'
def prepare():
 check_code();import pandas as pd,numpy as np
 source=read(RUN/'pairs/FULL_ACCEPTANCE.json');old={r['token']:r for r in source['rows']};allcases=read(RUN/'pairs/CASES.json')['cases'];cases=[r for r in allcases if not old[r['token']]['S0_high']];assert len(cases)==1557
 rows=read(IL/'summary/TRAIN/COMPLETE.json')['rows'];frames=[]
 for n in range(5):
  rr=next(r for r in rows if r['noise']==n);df=pd.read_csv(rr['CSV']['path'],float_precision='round_trip').set_index('index').sort_index();frames.append(df['score'].to_numpy()*100)
 scores=np.stack(frames,1);coverage=dict(TRAIN_scenes=len(scores),S0_below70=int((scores[:,0]<70).sum()),mean5_below70=int((scores.mean(1)<70).sum()),any_noise_below70=int((scores.min(1)<70).sum()),mean5_failure_outside_S0=int(((scores.mean(1)<70)&(scores[:,0]>=70)).sum()),union_not_default_fitting_population=True)
 atomic(BASE/'CASES.json',dict(status='READY_B13_IL_A64_UNQUALIFIED_ONLY',time=stamp(),cases=cases,scenes=len(cases),source=ref(RUN/'pairs/FULL_ACCEPTANCE.json'),initial_qualified_reused=source['high_quality_S0'],coverage=coverage,profile=dict(caps=[.005,.02,.1],additional_updates=40,initial_updates=24,max_total_updates_per_cap=64,initialization='each cap starts from its original S0-best endpoint',learning_rate_factor=.125),no_expert_or_selector_fit=True),True);print('B13_A64_PREPARED',len(cases),coverage,flush=True)
def worker(a):
 environment('IL_A64/'+a.scope+'/'+str(a.rank));check_code();import torch,numpy as np
 from b13_il_model import Model
 from b13_pair_worker import optimize,transfer
 from b13_v2_metric import initialize
 torch.set_num_threads(1);assert torch.cuda.device_count()==1;model=Model();manifest=read(BASE/'CASES.json');cases=manifest['cases'];cases=cases[:16] if a.scope=='real16' else cases[:1] if a.scope=='DSW' else cases;cases=cases[a.rank::a.world];out=BASE/'workers'/a.scope/f'rank{a.rank:03d}';begin=time.monotonic();count=0
 with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) as pool:
  for case in cases:
   requests={};source=RUN/'pairs/cases'/case['token'];old=read(source/'COMPLETE.json')
   for cap in [.005,.02,.1]:
    c=read(source/f'cap{cap:g}/COMPLETE.json');requests[cap]=np.load(c['selected_artifact']['path'])['request_delta'].copy()
   folder=BASE/('cases' if a.scope=='formal' else 'engineering_'+a.scope)/case['token'];result=optimize(model,case,pool,folder,steps=40 if a.scope=='formal' else 4,initial_requests=requests,lr_factor=.125);transfer(case,pool,folder)
   for cap in [.005,.02,.1]:
    new=read(folder/f'cap{cap:g}/COMPLETE.json');prior=read(source/f'cap{cap:g}/COMPLETE.json');assert abs(new['scores'][0]['selection_objective']-prior['selected']['selection_objective'])<1e-8;assert new['selected']['selection_objective']>=prior['selected']['selection_objective']-1e-8
   count+=1;atomic(out/'LIVE.json',dict(time=stamp(),done=count,total=len(cases),seconds=time.monotonic()-begin,last=case['token']))
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_B13_IL_A64_RANK',time=stamp(),rank=a.rank,world=a.world,scenes=count,engineering_only=a.scope!='formal'),True)
def pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;out=BASE/'pool'/a.scope/f'{a.pool:02d}';out.mkdir(parents=True,exist_ok=True);children=[]
 for j,device in enumerate(devices):
  rank=a.pool*16+j;log=(out/f'rank{rank:03d}.log').open('x');cmd=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--scope',a.scope,'--rank',str(rank),'--world',str(a.world)];children.append((subprocess.Popen(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT),log,rank))
 failed=[]
 for child,log,rank in children:
  rc=child.wait();log.close()
  if rc:failed.append(dict(rank=rank,returncode=rc))
 assert not failed,failed
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_B13_IL_A64_POOL',time=stamp(),pool=a.pool,scope=a.scope),True)
def gate():
 check_code();rows=[read(BASE/f'workers/real16/rank{k:03d}/COMPLETE.json') for k in range(16)];assert all(x['scenes']==1 and x['engineering_only'] for x in rows);atomic(BASE/'REAL16_GATE.json',dict(status='PASS_B13_IL_A64_REAL16',time=stamp(),all_16_warm_start_and_scoring_checked=True,engineering_steps=4),True)
def accept():
 check_code();import numpy as np
 manifest=read(BASE/'CASES.json');rows=[];newcount=0;hours=0
 for case in manifest['cases']:
  folder=BASE/'cases'/case['token'];d=read(folder/'COMPLETE.json');t=read(folder/'TRANSFER.json');assert t['S0_selection_unchanged'];hours+=d['seconds']/3600
  for refcap in d['caps']:
   c=read(refcap['path']);assert c['steps']==40 and len(c['gradients'])==40 and np.isfinite(c['gradients']).all() and c['relative_edit']<=c['cap']+1e-7
  newcount+=d['high_quality_S0'];rows.append(dict(token=case['token'],index=case['global_index'],S0_high=d['high_quality_S0'],mean5_conditional=t['conditional_ePDMS_mean5'],mean5_marginal=t['marginal_mean5'],source=ref(folder/'COMPLETE.json'),transfer=ref(folder/'TRANSFER.json')))
 atomic(BASE/'ACCEPTANCE.json',dict(status='PASS_B13_IL_A64_INCREMENTAL_PAIRING',time=stamp(),attempted=len(rows),new_qualified=newcount,initial_qualified_reused=manifest['initial_qualified_reused'],total_qualified=manifest['initial_qualified_reused']+newcount,approx_GPU_worker_hours=hours,rows=rows,selector_curriculum_waits_for_v1=True,conditional_counterfactual_not_deployable=True),True);print('B13_A64_ACCEPTED',newcount,'/',len(rows),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker','pool','gate','accept']);p.add_argument('--scope',default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=96);p.add_argument('--pool',type=int,default=0);a=p.parse_args();{'prepare':prepare,'worker':lambda:worker(a),'pool':lambda:pool(a),'gate':gate,'accept':accept}[a.action]()
