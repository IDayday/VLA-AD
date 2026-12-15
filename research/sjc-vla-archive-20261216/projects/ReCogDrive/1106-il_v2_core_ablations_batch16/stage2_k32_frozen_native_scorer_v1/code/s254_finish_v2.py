"""Revalidate existing complete arrays; finish after the repaired acceptance dependency."""
from s254_common import *
import numpy as np

def main():
 begin=time.monotonic();cpu=time.process_time();cfg,base,pred,e0=sources();sys.path.insert(0,str(B16/'frozen/train_v1'))
 from b13_v2_policy_math import compose
 assert read(ROOT/'resources/REAL16_ACCEPTANCE.json')['status']=='PASS_S254_TRUE16_FROZEN_E0_REPLAY'
 meta=read(W/'1102-navsim_v2_epdms_evaluation/resources/DATA.json');proof=read(cfg['feedback']);prev=np.load(proof['previous']);terms=np.load(proof['arrays']['terms'],mmap_mode='r');edges=np.load(proof['arrays']['edge'],mmap_mode='r');rows=[]
 for pop,n in [('TRAIN',85813),('TUNE',17475),('TEST',12146)]:
  summary=read(ROOT/'evaluation'/pop/'COMPLETE.json');z=np.load(summary['result']['path']);idx=z['indices'];assert len(idx)==n and np.array_equal(idx,meta['indices'][pop])
  lookup={int(i):j for j,i in enumerate(idx)};p=np.array([lookup.get(int(prev[i]),-1) for i in idx])
  out=compose(np.array(terms[idx]),np.array(edges[idx]),p,z['choice']);assert np.array_equal(out,z['selected_per_noise'])
  assert abs(out.mean()-summary['ePDMS'])<1e-10
  rows.append({k:v for k,v in summary.items() if k not in ['status','time']})
 costs=[dict(scope=s,**read(ROOT/'launches'/s/'COMPLETE.json')) for s in ['real16','formal']]
 d=dict(status='PASS_S254_FROZEN_F_ZERO_NEW_TRAINING_COMPLETE',time=stamp(),rows=rows,E0=ref(e0),source_audit=ref(ROOT/'resources/SOURCES.json'),DSW=ref(ROOT/'inference/DSW/rank00/COMPLETE.json'),actual16=ref(ROOT/'resources/REAL16_ACCEPTANCE.json'),
  training_updates=0,new_training_GPU_hours=0,new_inference_costs=costs,final_acceptance_wall_seconds=time.monotonic()-begin,final_acceptance_CPU_seconds=time.process_time()-cpu,
  original_training_and_offline_assets_reused_not_free=True,one_training_seed_only=True,main_is_historical_highest_TEST_observation=True,
  engineering_recovery='initial accept16 dependency omitted; premature acceptance and final receipt failed. All original inference preserved; repaired dependency and full selected-policy revalidation, no numerical recipe changes.',
  comfort_semantics='native comfort in E0; adapted history_comfort in E4. Final quality is full official ePDMS',
  no_navhard_or_HUGSIM_or_new_latency_measurement=True)
 atomic(ROOT/'acceptance/FINAL_SCIENTIFIC_ACCEPTANCE.json',d)
 print('S254_SCIENTIFIC_ACCEPTANCE',[(r['population'],r['ePDMS']) for r in rows],flush=True)
if __name__=='__main__':main()
