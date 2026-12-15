"""Full validation and source-exposure acceptance; excludes the cancelled native course."""
from b13_common import *
import argparse
BASE=ROOT/'stage5_synthetic_rl/posttrain_critical_v1'

def evaluation_gate():
 check_code();import numpy as np
 p=BASE/'evaluation/segment000/real16/TUNE/COMPLETE.json';d=read(p);assert d['engineering_only'] and d['scenes']==64 and d['own_checkpoint_projector_used'] and d['old_post384_not_used'];z=np.load(d['result']['path']);assert z['trajectories'].shape==(64,5,8,3) and z['components'].shape==(64,5,7) and np.isfinite(z['components']).all();assert abs(float(z['components'][...,0].mean()*100)-d['PDMS'])<1e-10
 atomic(BASE/'engineering/EVALUATION_REAL16_GATE.json',dict(status='PASS_B13_POSTTRAIN_TRUE_EVAL_REAL16',time=stamp(),scenes=64,source=ref(p),five_noises=True,actual_updated_projector=True,not_final_score=True),True)

def actual_seen(best):
 import numpy as np
 if best['family']=='critical_posttrain':
  data=read(BASE/'DATA.json')['rows'];weights=read(best['model']['path'])['actor'];receipt=read(BASE/f'runs/formal/segment{best["segment"]:03d}/COMPLETE.json');z=np.load(receipt['exposure']['path']);counts=z['counts'];assert len(counts)==len(data) and counts.sum()==64*best['updates'];rows=[dict(row,actual_exposures=int(count)) for row,count in zip(data,counts) if row['domain']=='SYNTHETIC' and count>0];return rows
 cfg=read(ROOT/f'configs/synthetic_rl_long/{best["name"]}.json');data=read(cfg['data']);rows=read(data['synthetic_source']['path'])['TRAIN'];indices=[];updates=best['updates']
 if cfg.get('exposure_order'):indices=np.load(cfg['exposure_order'])[:updates*32].tolist()
 else:
  size=32-round(32*cfg['real_fraction'])
  for epoch in range((updates+1023)//1024):indices.extend(np.random.default_rng(20261113+epoch).permutation(len(rows))[:min(1024,updates-epoch*1024)*size].tolist())
 counts=np.bincount(indices,minlength=len(rows));return [dict(r,domain='SYNTHETIC',identity='SYN|'+r['sample_id'],actual_exposures=int(n)) for r,n in zip(rows,counts) if n>0]

def final():
 check_code();import numpy as np
 course=read(BASE/'COURSE.json');data=read(BASE/'DATA.json');rows=[];reference=set();eta=set()
 for spec in course['segments']:
  number=spec['segment'];folder=BASE/f'runs/formal/segment{number:03d}';run=read(folder/'COMPLETE.json');assert not run['engineering_only'] and run['specification']==spec and run['completed_updates']==spec['end_update'];ranks=[read(folder/f'rank{rank:02d}_FINAL.json') for rank in range(16)];assert len({r['weights_sha256'] for r in ranks})==1 and all(r['projector_changed_maximum']>0 for r in ranks);reference.update(r['reference_hash'] for r in ranks);eta.update(r['eta_hash'] for r in ranks);assert run['reference_and_native_eta_frozen'];assert run['optimizer_updates']>0
  ev=BASE/f'evaluation/segment{number:03d}/formal/TUNE/COMPLETE.json';d=read(ev);assert not d['engineering_only'] and d['scenes']==17475 and d['own_checkpoint_projector_used'] and d['old_post384_not_used'];result=np.load(d['result']['path']);ids=result['indices'];expected=np.sort(read(NV/'resources/DATA.json')['indices']['TUNE']);assert np.array_equal(ids,expected);assert result['components'].shape==(17475,5,7) and np.isfinite(result['components']).all();assert abs(float(result['components'][...,0].mean()*100)-d['PDMS'])<1e-10
  rows.append(dict(family='critical_posttrain',name='CRITICAL_POSTTRAIN',segment=number,updates=spec['end_update'],optimizer_updates=run['optimizer_updates'],TUNE=d['PDMS'],evaluation=ref(ev),model=ref(BASE/f'evaluation/segment{number:03d}/MODEL.json')))
 assert len(reference)==len(eta)==1;last=read(BASE/f'runs/formal/segment{course["segments"][-1]["segment"]:03d}/COMPLETE.json');assert last['completed_updates']>=3072 and course['epochs']>=3;z=np.load(last['exposure']['path']);assert len(z['counts'])==len(data['rows']) and z['counts'].min()>=course['epochs'];old=read(ROOT/'stage5_synthetic_rl/LONG_BASE_SELECTION.json');allrows=[dict(r,family='conservative') for r in old['rows']]+rows;best=max(allrows,key=lambda r:(r['TUNE'],-r['updates']));seen=actual_seen(best);assert seen and len({r['sample_id'] for r in seen})==len(seen)
 atomic(BASE/'ACCEPTANCE.json',dict(status='PASS_B13_CRITICAL_POSTTRAIN_FULL_CURVE',time=stamp(),rows=rows,epochs=course['epochs'],data_iterations=course['total_updates'],optimizer_updates=last['optimizer_updates'],source=ref(BASE/'COURSE.json'),reference_fixed=True,projector_updated=True,selection_uses_only_real_TUNE=True,all_synthetic_selection_from_original_RL_TRAIN_feedback=True,cancelled_strict_native_not_run=True),True)
 atomic(ROOT/'stage5_synthetic_rl/FINAL_BASE_SELECTION_V2.json',dict(status='FROZEN_B13_EXPANDED_REPAIR_FINAL_BASE_BY_TUNE',time=stamp(),best_non_E0=best,rows=allrows,original_E0_TUNE=old['original_E0_TUNE'],uses_TEST=False,old60_candidates_preserved=True,cancelled_native_engineering_weights_excluded=True,must_rebuild_with_real_plus_actual_seen_synthetic=True),True);atomic(ROOT/'stage6_repair_after_synthetic_rl/mixed_v1/TRAINING_SYNTHETIC_SOURCES.json',dict(status='FROZEN_B13_REPAIR_ACTUALLY_TRAINED_SYNTHETIC_SOURCES',time=stamp(),scenes=len(seen),total_exposures=sum(r['actual_exposures'] for r in seen),rows=seen,selected=ref(ROOT/'stage5_synthetic_rl/FINAL_BASE_SELECTION_V2.json'),real_training_scope='full original realTRAIN',training_only_no_TUNE_or_TEST_sources=True),True);print('POSTTRAIN_FINAL_BASE_SELECTED',best['family'],best['name'],best['updates'],best['TUNE'],len(seen),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['evaluation_gate','final']);a=p.parse_args();evaluation_gate() if a.action=='evaluation_gate' else final()
