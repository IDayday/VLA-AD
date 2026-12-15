"""Dedicated five-minute feedback and training reviews for the weighted synthetic bank."""
from s215_common_v1 import *
import math,numpy as np
Q=Path('/mnt/workspace/compute-pool/pools/main')
CP=B16/'configs/NEW/S216_REAL_PLUS_ENTERPRISE.json'
OUT=ROOT/'resources/s216_weighted_scientific_reviews_v1'

def main():
 cases=read(read(B16/'resources/PHYSICAL_INPUTS.json')['cases']['path'])['cases'];seen=set()
 while not (ROOT/'S216_targeted_build/ACCEPTANCE_V1.json').exists():
  if not CP.exists():time.sleep(60);continue
  cfg=read(CP);lp=Path(cfg['ablation_library']['path']);lib=read(lp)
  assert cfg['real_only_A3_and_F_training'] and cfg['K']==32 and cfg['epochs']==4 and cfg['teacher_count']==32768
  if 'feedback' not in seen:
   target=OUT/'FORMAL_FEEDBACK_EARLY_V1.json'
   starts=[Q/'claims'/f'b16_s216_bank_feedback_p{i:02d}_v2/STARTED.json' for i in range(16)]
   times=[datetime.datetime.fromisoformat(read(p)['time']).timestamp() for p in starts if p.exists()]
   if times and time.time()-min(times)>=300:
    elapsed=time.time()-min(times);folder=B16/'feedback'/lib['branch']/lib['variant']/f'K{lib["K"]}/formal/cases'
    with np.load(lib['artifact']['path']) as z:unit=z['delta'].copy()
    checks=[]
    for index,case in enumerate(cases[:128]):
     path=folder/case['token']/'COMPLETE.json'
     if not path.exists():continue
     d=read(path);assert d['index']==index and d['library']==ref(lp) and d['K']==32 and d['doses']==[1.]
     assert ref(d['arrays']['path'])==d['arrays']
     with np.load(d['arrays']['path']) as z:
      assert z['trajectories'].shape==(1,33,5,8,3) and np.array_equal(z['delta'][0],unit)
      assert z['states'].dtype==np.float64 and all(np.isfinite(z[k]).all() for k in z.files)
      assert abs(z['conditional_own'][0,0]-case['base_own']).max()<1e-8
      assert z['components'].min()>=-1e-8 and z['components'].max()<=1+1e-8
     checks.append(ref(path))
     if len(checks)==3:break
    assert checks or elapsed<900,('No actual weighted-bank real feedback commits',elapsed)
    if len(checks)==3:
     save(target,dict(status='PASS_S216_WEIGHTED_BANK_ACTUAL_FEEDBACK_EARLY',seconds_since_formal_start=elapsed,
      within_target_window=elapsed<=600,library=ref(lp),config=ref(CP),checks=checks,
      full_population_and_training_still_required=True));seen.add('feedback')
     print('S216_NEW_BANK_ACTUAL_REAL_FEEDBACK_EARLY_PASS',elapsed,flush=True)
  for kind in ['runs','scorers']:
   if kind in seen:continue
   run=Path(cfg['workflow_root'])/kind/cfg['name']/'formal';done=run/'COMPLETE.json'
   if kind=='runs':
    lives=[run/f'epoch{e}/LIVE.json' for e in range(1,5)];lives=[p for p in lives if p.exists()]
    if not lives:continue
    first,last=read(lives[0]),read(lives[-1]);elapsed=datetime.datetime.fromisoformat(last['time']).timestamp()-datetime.datetime.fromisoformat(first['time']).timestamp()+float(first.get('seconds',0))
   else:
    path=run/'LIVE.json'
    if not path.exists():continue
    last=read(path);elapsed=float(last.get('seconds',0));init=read(run/'INITIALIZATION.json')
    if init.get('time'):elapsed=max(elapsed,datetime.datetime.fromisoformat(last['time']).timestamp()-datetime.datetime.fromisoformat(init['time']).timestamp())
    assert init['no_historical_learned_init'] and init['updated']==['attention','heads'] and init['views']=='current front only'
   if elapsed<300 and not done.exists():continue
   assert all(math.isfinite(float(last[k])) for k in ['loss','gradient']) and last['gradient']>0 and last['loss']>=0
   if kind=='runs':assert last['calls']==3
   save(OUT/(kind+'_TRAIN_EARLY_V1.json'),dict(status='PASS_S216_FRESH_MATCHED_REAL_TRAINING_CONTENT',
    kind=kind,config=ref(CP),live=last,elapsed_training_seconds=elapsed,
    classification='completed_short_training' if done.exists() else 'in_flight_five_minute',
    real_only_A3_F=True,no_historical_A_or_F_weights=True,full_acceptance_pending=True))
   seen.add(kind);print('S216_NEW_BANK_TRAINING_CONTENT_PASS',kind,elapsed,flush=True)
  time.sleep(60)
 print('S216_WEIGHTED_BANK_FULL_ORDINARY_ACCEPTANCE_READY',ref(ROOT/'S216_targeted_build/ACCEPTANCE_V1.json'),flush=True)
if __name__=='__main__':main()
