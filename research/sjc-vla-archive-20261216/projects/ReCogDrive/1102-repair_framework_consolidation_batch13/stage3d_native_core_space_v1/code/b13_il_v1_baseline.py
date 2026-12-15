"""Reuse original IL trajectories; fill only missing v1.1 score feedback, never infer IL again."""
from b13_common import *
import argparse,concurrent.futures,multiprocessing
BASE=ROOT/'stage4_il_v1'

def initialize():
 os.environ['CUDA_VISIBLE_DEVICES']='';environment('IL_v1_score/'+str(os.getpid()))
 global META,MODEL,CONFIG
 META=read(NV/'resources/DATA.json');MODEL=read(IL/'resources/MODEL.json');CONFIG=read(B1/'configs/repair_final_baseline.json')['scoring']

def old_record(case,n):
 import numpy as np
 cohort='navtest' if case['population']=='TEST' else 'navtrain';p=W/f'1010-il_baseline/results/official_il/{cohort}/S{n}/records/{case["token"]}.json'
 if not p.exists():return None
 d=read(p)
 if not d.get('valid',False):return None
 assert d['token']==case['token'] and d['seed_index']==n and d['seed']==seed(case['token'],n);assert d['checkpoint_sha256']==MODEL['checkpoint']['sha256'] and d['inference_protocol_sha256']==MODEL['old_protocol']['sha256'];assert all(np.isfinite(v) for v in d['score'].values());return d,p

def evaluate(i,force_all=False,write=True):
 import numpy as np
 from b13_il_feedback import baseline_plans
 from b13_strength_collect import score,FIELDS
 row=dict(META['rows'][i]);population=next(p for p in ['TRAIN','TUNE','TEST'] if i in SETS[p]);row['population']=population;folder=BASE/'base/cases'/row['token']
 if write and (folder/'COMPLETE.json').exists():return read(folder/'COMPLETE.json')
 plans=baseline_plans(row);values=np.empty((5,7),np.float64);reuse=[];records=[];sources=[]
 for n in range(5):
  old=old_record(row,n)
  if old is not None:
   d,path=old;assert np.max(abs(np.array(d['trajectory'],np.float32)-plans[n]))<2e-4;reuse.append(n);sources.append(ref(path))
   if not force_all:values[n]=[d['score'][f] for f in FIELDS]
  if force_all or old is None:records.append(dict(arm='original_IL',seed_index=n,trajectory=plans[n].tolist()))
 metric=row['metric_cache'];prefix='/mnt/sjc_workspace/ReCogDrive/'
 if metric.startswith(prefix):metric=str(W/metric[len(prefix):])
 if records:
  feedback=score(dict(token=row['token'],metric_cache=metric,metric_sha256=sha(metric),scoring=CONFIG,records=records))
  for spec,result in zip(records,feedback):
   n=spec['seed_index'];values[n]=[result['score'][f] for f in FIELDS]
   if force_all:
    old=old_record(row,n)
    if old is not None:assert np.max(abs(values[n]-np.array([old[0]['score'][f] for f in FIELDS])))<1e-8,(row['token'],n)
 assert values.shape==(5,7) and np.isfinite(values).all() and ((values>=0)&(values<=1)).all()
 if not write:return dict(index=i,token=row['token'],population=population,source_score_parity=True,reused_noise_indices=reuse,mean_PDMS=float(values[:,0].mean()*100))
 artifact=npz(folder/'RESULTS.npz',trajectories=plans,components=values);receipt=dict(status='COMPLETE_B13_ORIGINAL_IL_V1_BASE_CASE',time=stamp(),index=i,token=row['token'],population=population,result=artifact,old_score_reused_noises=reuse,old_records=sources,no_IL_generation=True,source_model=ref(IL/'resources/MODEL.json'),score_config=CONFIG)
 atomic(folder/'COMPLETE.json',receipt,True);return receipt

def init():
 initialize();global SETS;SETS={p:set(META['indices'][p]) for p in ['TRAIN','TUNE','TEST']}

def gate():
 init();check_code();ids=META['indices']['TRAIN'][:3]+META['indices']['TUNE'][:2]+META['indices']['TEST'][:3];checks=[evaluate(i,force_all=True,write=False) for i in ids];atomic(BASE/'base/DSW_GATE.json',dict(status='PASS_B13_IL_V1_SCORE_REUSE_DSW',time=stamp(),scenes=len(ids),all_five_noises_actually_rescored=True,legacy_score_error_below1e8=True,checks=checks,source_model=ref(IL/'resources/MODEL.json'),no_new_IL_inference=True),True);print('IL_V1_SCORE_REUSE_DSW_PASS',flush=True)

def run(a):
 check_code();cases=read(NV/'resources/DATA.json')['rows'];start=time.monotonic();done=0
 with concurrent.futures.ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context('spawn'),initializer=init) as pool:
  for _ in pool.map(evaluate,range(len(cases)),chunksize=8):
   done+=1
   if done%200==0:atomic(BASE/'base/LIVE.json',dict(time=stamp(),done=done,total=len(cases),seconds=time.monotonic()-start))
 atomic(BASE/'base/POOL_COMPLETE.json',dict(status='COMPLETE_B13_ORIGINAL_IL_V1_CPU_FEEDBACK',time=stamp(),scenes=done),True)

def merge():
 check_code();import numpy as np
 meta=read(NV/'resources/DATA.json');folder=BASE/'base/merged';folder.mkdir(parents=True,exist_ok=False);values=np.lib.format.open_memmap(folder/'COMPONENTS.npy',mode='w+',dtype=np.float64,shape=(115434,5,7));plans=np.lib.format.open_memmap(folder/'TRAJECTORIES.npy',mode='w+',dtype=np.float32,shape=(115434,5,8,3));old_reused=0
 for i,c in enumerate(meta['rows']):
  d=read(BASE/'base/cases'/c['token']/'COMPLETE.json');assert d['index']==i;z=np.load(d['result']['path']);values[i]=z['components'];plans[i]=z['trajectories'];old_reused+=len(d['old_score_reused_noises'])
 values.flush();plans.flush();rows=[]
 for pop in ['TRAIN','TUNE','TEST']:
  ids=np.array(meta['indices'][pop]);current=np.array(values[ids,:,0])*100;rows.append(dict(population=pop,scenes=len(ids),PDMS=float(current.mean()),per_noise_PDMS=current.mean(0).tolist()))
 failed=np.array([i for i in meta['indices']['TRAIN'] if values[i,0,0]*100<70],np.int64);failures=npz(folder/'TRAIN_FAILURES.npz',indices=failed);atomic(BASE/'base/COMPLETE.json',dict(status='PASS_B13_ORIGINAL_IL_V1_FULL_BASELINE',time=stamp(),rows=rows,components_path=str(folder/'COMPONENTS.npy'),trajectory_path=str(folder/'TRAJECTORIES.npy'),failures=failures,TRAIN_S0_failures=len(failed),old_noise_scores_reused=old_reused,missing_noise_scores_filled=115434*5-old_reused,source_model=ref(IL/'resources/MODEL.json'),no_new_IL_inference=True,metric='official v1.1 PDMS, five fixed noises'),True);print('IL_V1_BASE_ACCEPTED',len(failed),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['gate','run','merge']);p.add_argument('--workers',type=int,default=80);a=p.parse_args();{'gate':gate,'run':lambda:run(a),'merge':merge}[a.action]()
