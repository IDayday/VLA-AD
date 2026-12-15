"""Opportunistic PDMS GT backfill, strictly limited to scenes with no prior attempt."""
from b13_common import *
import argparse,concurrent.futures,multiprocessing
BASE=ROOT/'stage4_il_v1'

class Model:
 def __new__(cls):
  import numpy as np
  from b13_mixed_pairs import Model as Implementation
  from b13_il_library import head,Inputs
  model=object.__new__(Implementation);model.head=head();model.inputs=Inputs(RUN/'input_cache_post/v1/COMPLETE.json');model.cfg=read(B1/'configs/repair_final_baseline.json');model.behavior=read(BASE/'base/COMPLETE.json');model.plans=np.load(model.behavior['trajectory_path'],mmap_mode='r');model.versions={k:p._version for k,p in model.head.named_parameters()};return model

def prepare_dispatch():
 check_code();import numpy as np
 inventory=read(BASE/'pairs/REUSE_INVENTORY.json');baseline=read(BASE/'base/COMPLETE.json');values=np.load(baseline['components_path'],mmap_mode='r');covered={r['case']['token'] for r in inventory['cases'] if r['existing_optimization_records']};cases=[]
 for row in inventory['new_optimization_cases']:
  assert row['token'] not in covered;case=dict(row,domain='REAL_REPLAY',identity='REAL|'+row['token'],baseline_PDMS_S0=float(values[row['global_index'],0,0]*100));assert case['baseline_PDMS_S0']<70;old='/mnt/sjc_workspace/ReCogDrive/'
  if case['metric_cache'].startswith(old):case['metric_cache']=str(W/case['metric_cache'][len(old):])
  cases.append(case)
 np.random.default_rng(2026111371).shuffle(cases);assert len(cases)==inventory['no_prior_record'];atomic(BASE/'pairs/FRESH_CASES.json',dict(status='READY_B13_IL_V1_ONLY_PREVIOUSLY_UNOPTIMIZED_FAILURES',time=stamp(),cases=cases,scenes=len(cases),source=ref(BASE/'pairs/REUSE_INVENTORY.json'),caps=[.005,.02,.1],steps=24,source_model=ref(RUN/'behavior_teacher/COMPLETE.json'),score='official v1.1 PDMS',no_existing_GT_records_recomputed=True),True)
 if not cases:
  atomic(BASE/'pairs/FRESH_ACCEPTANCE.json',dict(status='COMPLETE_B13_IL_V1_FRESH_GT_BACKFILL',time=stamp(),scenes=0,all_failed_scenes_have_prior_optimization_records=True,no_new_GT_computation=True),True);return
 code=Path(__file__).resolve();tasks=[];prefix='b13_r071_IL_v1_fresh';tasks.append(submit(prefix+'_DSW',code,['worker','--scope','DSW','--world',1],gpu=1,cpu=8,needs=[need(BASE/'pairs/FRESH_CASES.json','READY_B13_IL_V1_ONLY_PREVIOUSLY_UNOPTIMIZED_FAILURES')],priority=92));tasks.append(submit(prefix+'_DSW_gate',code,['audit','--scope','DSW'],cpu=8,needs=[need(BASE/'pairs/fresh_DSW/workers/000/COMPLETE.json','COMPLETE_B13_IL_V1_FRESH_PAIR_RANK')],priority=91));width=min(16,len(cases));tasks.append(submit(prefix+'_parallel_gate',code,['pool','--scope','real16','--world',width],gpu=width,cpu=64,needs=[need(BASE/'pairs/fresh_DSW_ACCEPTANCE.json','PASS_B13_IL_V1_FRESH_PAIR_DSW')],priority=93));tasks.append(submit(prefix+'_parallel_gate_accept',code,['audit','--scope','real16'],cpu=12,needs=[need(BASE/'pairs/fresh_real16/pools/00/COMPLETE.json','COMPLETE_B13_IL_V1_FRESH_PAIR_POOL')],priority=91));parts=16 if len(cases)>=512 else 1;world=parts*width
 for q in range(parts):tasks.append(submit(prefix+f'_formal{q:02d}',code,['pool','--pool',q,'--world',world],gpu=width,cpu=96,needs=[need(BASE/'pairs/fresh_real16_ACCEPTANCE.json','PASS_B13_IL_V1_FRESH_PAIR_PARALLEL')],priority=94))
 tasks.append(submit(prefix+'_formal_acceptance',code,['audit'],cpu=24,needs=[need(BASE/f'pairs/fresh_formal/pools/{q:02d}/COMPLETE.json','COMPLETE_B13_IL_V1_FRESH_PAIR_POOL') for q in range(parts)],priority=91));atomic(ROOT/'resources/submissions/r071_IL_v1_fresh_dispatched.json',dict(time=stamp(),tasks=tasks,scope='Only unattempted IL/v1 failures. Low-priority short shards, no oldGT replay/rescore/reoptimization. Single-card and actual active-card gates precede formal.',scenes=len(cases),formal_shards=parts,world=world),True);print('IL_V1_NEW_GT_ONLY_DISPATCHED',len(cases),parts,flush=True)

def worker(a):
 environment(f'IL_v1_fresh_GT/{a.scope}/{a.rank}');check_code();import torch
 import b13_newbase_pairs as optimization
 from b13_strength_collect import score_init
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;optimization.S6=BASE;manifest=read(BASE/'pairs/FRESH_CASES.json');cases=manifest['cases'];cases=cases[:1] if a.scope=='DSW' else cases[:min(16,len(cases))] if a.scope=='real16' else cases;cases=cases[a.rank::a.world];model=Model();begin=time.monotonic()
 with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=score_init) as scoring:
  for j,case in enumerate(cases):
   dest=BASE/f'pairs/fresh_{a.scope}/cases/{case["global_index"]:06d}';optimization.optimize(model,case,scoring,dest,steps=4 if a.scope in ['DSW','real16'] else 24);atomic(BASE/f'pairs/fresh_{a.scope}/workers/{a.rank:03d}/LIVE.json',dict(time=stamp(),done=j+1,total=len(cases),seconds=time.monotonic()-begin))
 atomic(BASE/f'pairs/fresh_{a.scope}/workers/{a.rank:03d}/COMPLETE.json',dict(status='COMPLETE_B13_IL_V1_FRESH_PAIR_RANK',time=stamp(),scenes=len(cases),scope=a.scope,own_IL_G_source=ref(RUN/'behavior_teacher/COMPLETE.json')),True)

def pool(a):
 check_code();devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');width=len(devices);assert 1<=width<=16;folder=BASE/f'pairs/fresh_{a.scope}/pools/{a.pool:02d}';folder.mkdir(parents=True,exist_ok=True);children=[]
 for j,device in enumerate(devices):
  rank=a.pool*width+j;log=(folder/f'rank{rank:03d}.log').open('x');child=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'worker','--scope',a.scope,'--rank',str(rank),'--world',str(a.world)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT);children.append((child,log,rank))
 errors=[]
 for child,log,rank in children:
  rc=child.wait();log.close()
  if rc:errors.append(dict(rank=rank,returncode=rc))
 assert not errors,errors;atomic(folder/'COMPLETE.json',dict(status='COMPLETE_B13_IL_V1_FRESH_PAIR_POOL',time=stamp(),scope=a.scope,pool=a.pool,actual_cards=width),True)

def audit(a):
 check_code();import numpy as np
 manifest=read(BASE/'pairs/FRESH_CASES.json');cases=manifest['cases'];cases=cases[:1] if a.scope=='DSW' else cases[:min(16,len(cases))] if a.scope=='real16' else cases;rows=[]
 for case in cases:
  folder=BASE/f'pairs/fresh_{a.scope}/cases/{case["global_index"]:06d}';d=read(folder/'COMPLETE.json');assert d['index']==case['global_index'] and d['source']==ref(BASE/'base/COMPLETE.json') and len(d['transfer'])==5
  for cap in manifest['caps']:
   result=read(folder/f'cap{cap:g}/COMPLETE.json');assert result['base_native_error']<2e-4 and result['relative_edit']<=cap+1e-7 and len(result['gradients'])==(4 if a.scope in ['DSW','real16'] else 24) and np.isfinite(result['gradients']).all();assert result['selected_PDMS']>=case['baseline_PDMS_S0']-1e-8
  rows.append(dict(index=case['global_index'],token=case['token'],qualified_PDMS_S0=d['high_quality_S0'],source=ref(folder/'COMPLETE.json')))
 status={'DSW':'PASS_B13_IL_V1_FRESH_PAIR_DSW','real16':'PASS_B13_IL_V1_FRESH_PAIR_PARALLEL','formal':'COMPLETE_B13_IL_V1_FRESH_GT_BACKFILL'}[a.scope];p=BASE/('pairs/FRESH_ACCEPTANCE.json' if a.scope=='formal' else f'pairs/fresh_{a.scope}_ACCEPTANCE.json');atomic(p,dict(status=status,time=stamp(),scenes=len(rows),rows=rows,qualified_PDMS_S0=sum(r['qualified_PDMS_S0'] for r in rows),existing_GT_records_recomputed=0,source=ref(BASE/'pairs/FRESH_CASES.json'),not_ordinary_method_performance=True),True);print('IL_V1_FRESH_GT_ACCEPTED',a.scope,len(rows),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare_dispatch','worker','pool','audit']);p.add_argument('--scope',default='formal');p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=16);p.add_argument('--pool',type=int,default=0);a=p.parse_args();{'prepare_dispatch':prepare_dispatch,'worker':lambda:worker(a),'pool':lambda:pool(a),'audit':lambda:audit(a)}[a.action]()
