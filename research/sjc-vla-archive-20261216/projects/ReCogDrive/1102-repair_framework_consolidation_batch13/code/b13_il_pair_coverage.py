"""Independent backfill: mean-five-noise IL/v2 failures outside the S0 cohort."""
from b13_common import *
import argparse,concurrent.futures,multiprocessing
BASE=RUN/'pair_coverage/MEAN5_OUTSIDE_S0'
def prepare():
 environment('IL_pair_coverage_prepare','v2');check_code();import pandas as pd,numpy as np
 from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping
 rows=read(IL/'summary/TRAIN/COMPLETE.json')['rows'];frames=[]
 for n in range(5):
  rr=next(r for r in rows if r['noise']==n);assert sha(rr['CSV']['path'])==rr['CSV']['sha256'];frames.append(pd.read_csv(rr['CSV']['path'],float_precision='round_trip').set_index('index').sort_index())
 ids=frames[0].index.to_numpy();assert all(np.array_equal(f.index,ids) for f in frames)
 scores=np.stack([f['score'].to_numpy()*100 for f in frames],1);take=ids[(scores.mean(1)<70)&(scores[:,0]>=70)];assert len(take)==706
 frame=frames[0].reset_index();mapping=infer_start_adjacent_mapping(frame);following={v:k for k,v in mapping.items()};meta=read(NV/'resources/DATA.json');old={r['token'] for r in read(RUN/'pairs/CASES.json')['cases']};cases=[]
 for i in take:
  case=dict(meta['rows'][int(i)],population='TRAIN');assert case['token'] not in old
  source=read(IL/'scores/TRAIN'/case['token']/'COMPLETE.json');case.update(cache=source['cache'],previous=mapping.get(case['token']),following=following.get(case['token']),baseline_ePDMS_S0=float(frames[0].loc[i,'score']*100));cases.append(case)
 cases.sort(key=lambda r:hashlib.sha256(('b13-mean5-backfill|'+r['token']).encode()).hexdigest())
 atomic(BASE/'CASES.json',dict(status='READY_B13_IL_MEAN5_COVERAGE',time=stamp(),cases=cases,scenes=len(cases),selection='TRAIN mean(S0:S4) ePDMS<70 AND S0>=70; disjoint from initial3926',optimization='original three caps .005/.02/.1 and 24 Adam updates; S0-fixed transfer, no ABC extension',no_expert_or_selector_fit=True),True)
def worker(a):
 environment('IL_mean5_coverage/'+str(a.rank));check_code();import torch
 from b13_il_model import Model
 from b13_pair_worker import optimize,transfer
 from b13_v2_metric import initialize
 torch.set_num_threads(1);assert torch.cuda.device_count()==1;model=Model();cases=read(BASE/'CASES.json')['cases'][a.rank::a.world];begin=time.monotonic()
 with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) as scoring:
  for j,case in enumerate(cases):
   folder=BASE/'cases'/case['token'];optimize(model,case,scoring,folder);transfer(case,scoring,folder);atomic(BASE/f'workers/rank{a.rank:03d}/LIVE.json',dict(time=stamp(),done=j+1,total=len(cases),seconds=time.monotonic()-begin))
 atomic(BASE/f'workers/rank{a.rank:03d}/COMPLETE.json',dict(status='COMPLETE_B13_IL_MEAN5_COVERAGE_RANK',time=stamp(),rank=a.rank,world=a.world,scenes=len(cases)),True)
def pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(devices)==16;out=BASE/f'pools/{a.pool:02d}';out.mkdir(parents=True,exist_ok=True);children=[]
 for j,device in enumerate(devices):
  rank=a.pool*16+j;log=(out/f'rank{rank:03d}.log').open('x');child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--rank',str(rank),'--world',str(a.world)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,rank))
 failed=[]
 for child,log,rank in children:
  rc=child.wait();log.close()
  if rc:failed.append(dict(rank=rank,returncode=rc))
 assert not failed,failed
 atomic(out/'COMPLETE.json',dict(status='COMPLETE_B13_IL_MEAN5_COVERAGE_POOL',time=stamp(),pool=a.pool),True)
def accept():
 check_code();rows=[];hours=0
 for case in read(BASE/'CASES.json')['cases']:
  folder=BASE/'cases'/case['token'];d=read(folder/'COMPLETE.json');t=read(folder/'TRANSFER.json');assert t['S0_selection_unchanged'];hours+=d['seconds']/3600;rows.append(dict(token=case['token'],index=case['global_index'],S0_high=d['high_quality_S0'],mean5_conditional=t['conditional_ePDMS_mean5'],mean5_marginal=t['marginal_mean5'],source=ref(folder/'COMPLETE.json'),transfer=ref(folder/'TRANSFER.json')))
 atomic(BASE/'ACCEPTANCE.json',dict(status='PASS_B13_IL_MEAN5_ADDITIONAL_PAIRS',time=stamp(),scenes=len(rows),qualified_S0=sum(r['S0_high'] for r in rows),GPU_worker_hours=hours,rows=rows,conditional_counterfactual_not_deployable=True,not_S0_failure_cohort=True),True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker','pool','accept']);p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=64);p.add_argument('--pool',type=int,default=0);a=p.parse_args();{'prepare':prepare,'worker':lambda:worker(a),'pool':lambda:pool(a),'accept':accept}[a.action]()
