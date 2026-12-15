"""TRAIN-only IL-v2 failure panel; no TEST-derived expert construction."""
from b13_common import *
def prepare():
 environment('pair_prepare','v2');check_code();import pandas as pd,numpy as np
 from navsim.planning.script.run_pdm_score_one_stage import infer_start_adjacent_mapping
 accepted=read(IL/'audit/TRAIN/COMPLETE.json');assert accepted['status']=='PASS_NV2_ORIGINAL_IL_FULL_POPULATION'
 summary=read(IL/'summary/TRAIN/COMPLETE.json');csv=next(r['CSV'] for r in summary['rows'] if r['noise']==0);assert sha(csv['path'])==csv['sha256']
 frame=pd.read_csv(csv['path'],float_precision='round_trip');meta=read(NV/'resources/DATA.json');ids=set(meta['indices']['TRAIN']);assert set(frame['index'])==ids and len(frame)==len(ids)
 mapping=infer_start_adjacent_mapping(frame);following={v:k for k,v in mapping.items()};assert len(following)==len(mapping)
 failures=frame[frame['score']<.7].sort_values('index');cases=[]
 for row in failures.to_dict('records'):
  i=int(row['index']);case=dict(meta['rows'][i],population='TRAIN');assert i in ids
  source=read(IL/'scores/TRAIN'/case['token']/'COMPLETE.json');case.update(cache=source['cache'],previous=mapping.get(case['token']),following=following.get(case['token']),baseline_ePDMS_S0=float(row['score']*100));cases.append(case)
 # Interleave logs and severity, so the pilot is not the first token-prefix shard.
 rng=np.random.default_rng(20261113);rng.shuffle(cases);buckets={}
 for c in cases:buckets.setdefault(c['session'],[]).append(c)
 interleaved=[]
 while buckets:
  for key in list(buckets):
   interleaved.append(buckets[key].pop())
   if not buckets[key]:del buckets[key]
 panel=interleaved[:96]
 atomic(RUN/'pairs/CASES.json',dict(status='READY_B13_IL_V2_TRAIN_FAILURES',time=stamp(),model=ref(IL/'resources/MODEL.json'),baseline_acceptance=ref(IL/'audit/TRAIN/COMPLETE.json'),S0_CSV=csv,population='TRAIN',scenes=len(cases),cases=interleaved,pilot_cases=panel,selection='TRAIN S0 official ePDMS<70; fixed Base neighbours, outgoing EC included in checkpoint preference',no_TEST_or_TUNE_fit=True),True)
 print('B13_IL_PAIR_CASES_READY',len(cases),'pilot',len(panel),flush=True)
if __name__=='__main__':prepare()
