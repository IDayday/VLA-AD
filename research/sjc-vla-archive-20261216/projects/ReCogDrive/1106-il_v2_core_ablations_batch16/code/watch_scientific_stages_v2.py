"""Foreground evidence waiter alongside public pool monitors; no scheduling changes.

Checks real early training fields once per new library, then wakes the agent on
scientific acceptance. Reads only this batch's small progress/receipt files.
"""
from pathlib import Path
import json,time,datetime,math,os
R=Path(__file__).resolve().parents[1];statefile=R/'resources/SCIENTIFIC_WAITER_STATE.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');os.replace(q,p)
def main():
 graph=read(R/'resources/LIBRARY_TASK_GRAPH.json');base=read(R/'resources/NEW_BASELINE.json')
 state=read(statefile)if statefile.exists()else dict(early=[],accepted=[p.name for p in (R/'accepted').glob('*.json')])
 while True:
  for m in graph['models']:
   cfg=read(m['config']['path']);name=cfg['name'];folder=Path(cfg['workflow_root'])/'runs'/name/'formal';live=folder/'epoch1/LIVE.json'
   if name not in state['early']and live.exists():
    d=read(live)
    if d.get('seconds',0)>=300:
     assert cfg['seed']==base['seed']and cfg['lambda_fixed']==base['dose']and cfg['teacher_count']==32768 and cfg['epochs']==4
     assert d['calls']==3 and d['total']==1024 and d['step']>=1
     for key in ['loss','gradient','learning_rate']:assert math.isfinite(d[key])and d[key]>=0,(name,key,d[key])
     assert d['gradient']>0 and d['learning_rate']>0
     reused=d['time']<base['time'];out=dict(reused_identity_matched_training_record=reused,status='PASS_REUSED_MATCHING_TRAINING_PROTOCOL'if reused else'PASS_EARLY_NEW_LIBRARY_THREE_STEP_TRAINING_PROTOCOL',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),name=name,kind=m['kind'],real_progress=d,teacher_scenes=32768,matching_seed=cfg['seed'],fixed_lambda=cfg['lambda_fixed'],not_final_research_acceptance=True)
     complete=folder/'epoch1/COMPLETE.json'
     if complete.exists():
      e=read(complete);assert e['exposed']==32768 and not e['engineering_only'];rank=[read(folder/f'epoch1/rank{k:02d}_FINAL.json')for k in range(16)];assert len({r['weights_sha256']for r in rank})==1;assert len({r['frozen_hash']for r in rank})==1;out['all16_rank_epoch1_identity_and_full_exposure_agree']=True
     write(R/'resources/progress_reviews'/(name+'_EARLY.json'),out);state['early'].append(name);write(statefile,state);print(json.dumps(dict(event='REUSED_MATCHED_TRAINING_PROTOCOL_REVIEW'if reused else'EARLY_SCIENTIFIC_PHASE_REVIEW',**out),ensure_ascii=False),flush=True);return
  new=[p for p in (R/'accepted').glob('*.json')if p.name not in state['accepted']]
  if new:
   rows=[]
   for p in sorted(new):
    d=read(p)
    if 'population_metrics'in d:rows.append(dict(name=d.get('name',p.stem),status=d['status'],TEST=d['population_metrics']['TEST']['ePDMS'],delta_main=d.get('main_TEST_delta')))
    state['accepted'].append(p.name)
   write(statefile,state)
   if rows:print(json.dumps(dict(event='NEW_SCIENTIFIC_ACCEPTANCE',rows=rows),ensure_ascii=False),flush=True);return
  if (R/'resources/FINAL_REPORT_ACCEPTANCE.json').exists():print('ALL_B16_SCIENTIFIC_REPORTS_ACCEPTED',flush=True);return
  time.sleep(60)
if __name__=='__main__':main()
