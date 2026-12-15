"""Budget/gradient acceptance and TUNE-only selection of an actual continued-RL checkpoint."""
from b13_common import *
BASE=ROOT/'stage5_synthetic_rl'
def engineering():
 check_code();run=BASE/'runs/long/ENGINEERING_LOGGING16/segment00';d=read(run/'COMPLETE.json');assert d['engineering_only'] and d['completed_updates']==2
 rows=[read(run/f'rank{k:02d}_FIRST_UPDATE.json') for k in range(16)];assert all(r['gradient']>0 for r in rows);assert all('global_metrics' in r for r in d['trace']);final=[read(run/f'rank{k:02d}_FINAL.json')['weights_sha256'] for k in range(16)];assert len(set(final))==1
 atomic(BASE/'engineering/LONG16_GATE.json',dict(status='PASS_B13_RL_LONG_REAL16_AND_GLOBAL_LOGGING',time=stamp(),actual_updated_ranks=16,identical_final_weights=True,all_rank_reward_metrics=True),True);print('RL_LONG16_ACCEPTED',flush=True)
def select(manifest=None):
 check_code();models=read(manifest or BASE/'resources/LONG_EXPERIMENTS.json')['models'];rows=[]
 old=BASE/'evaluation/segment00/formal/TUNE/COMPLETE.json';d=read(old);rows.append(dict(name='PURE_SYN',updates=256,TUNE=d['PDMS'],evaluation=ref(old),model=ref(BASE/'evaluation/segment00/MODEL.json')))
 for item in models:
  cfg=read(item['path'])
  for seg in range(12):
   if cfg['name']=='PURE_SYN' and seg==0:continue
   p=BASE/f'evaluation/long/{cfg["name"]}/segment{seg:02d}/formal/TUNE/COMPLETE.json';score=read(p);run=read(BASE/f'runs/long/{cfg["name"]}/segment{seg:02d}/COMPLETE.json');assert run['completed_updates']==(seg+1)*256 and not run['engineering_only'];rows.append(dict(name=cfg['name'],updates=(seg+1)*256,TUNE=score['PDMS'],evaluation=ref(p),model=ref(p.parents[2]/'MODEL.json')))
 assert len(rows)==12*len(models);best=max(rows,key=lambda r:(r['TUNE'],-r['updates']));atomic(BASE/'LONG_BASE_SELECTION.json',dict(status='FROZEN_B13_BEST_NON_E0_RL_BY_FULL_TUNE',time=stamp(),best_non_E0=best,rows=rows,original_E0_TUNE=read(old)['Base_PDMS'],all_configurations_received3072updates=True,uses_TEST=False,must_run_repair_workflow_even_if_no_Base_gain=True,pilot_mixed_curriculum_not_part_of_final_control=True),True)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('action',choices=['engineering','select']);p.add_argument('--manifest');a=p.parse_args();{'engineering':engineering,'select':lambda:select(a.manifest)}[a.action]()
