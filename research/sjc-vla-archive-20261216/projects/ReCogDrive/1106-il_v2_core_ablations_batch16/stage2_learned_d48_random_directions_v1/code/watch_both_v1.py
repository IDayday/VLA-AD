"""Read-only event waiter for both additions; no GPU, submissions or node changes."""
from pathlib import Path
import os,sys,time,json,datetime
ROOT=Path(__file__).resolve().parents[1];A=ROOT.parent/'stage2_k32_frozen_native_scorer_v1'
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib.common import read,atomic,stamp,process_identity
states=ROOT/'resources/event_waiter_v1';states.mkdir(exist_ok=True)

def event(name,data,marker):
 atomic(states/marker,dict(time=stamp(),event=name,data=data));print(json.dumps(dict(event=name,time=stamp(),data=data)),flush=True)

while True:
 if (A/'acceptance/FINAL_SCIENTIFIC_ACCEPTANCE.json').exists() and not (states/'S254_NOTIFIED.json').exists():
  d=read(A/'acceptance/FINAL_SCIENTIFIC_ACCEPTANCE.json');event('S254_READY_FOR_REPORT',[(r['population'],r['ePDMS']) for r in d['rows']],'S254_NOTIFIED.json');break
 if (ROOT/'acceptance/FULL_WORKFLOW_COMPLETE_V1.json').exists():event('S255_ALL_COMPLETE',read(ROOT/'acceptance/FULL_WORKFLOW_COMPLETE_V1.json'),'S255_NOTIFIED.json');break
 graph=read(ROOT/'resources/TASK_GRAPH_V1.json');pool=Path('/mnt/workspace/compute-pool/pools/main')
 for model in graph['models']:
  count=sum((pool/'results'/(t+'.json')).exists() and read(pool/'results'/(t+'.json'))['status']=='COMPLETE' for t in model['feedback_tasks'])
  for threshold in [1,8,16]:
   marker=model['slug']+'_FEEDBACK_'+str(threshold)+'.json'
   if count>=threshold and not (states/marker).exists():event('S255_FEEDBACK_STAGE',dict(model=model['slug'],completed_shards=count,total=16),marker);raise SystemExit(0)
  for phase in ['A3_formal_task','prediction_task','F_formal_task','final_task']:
   task=model[phase];marker=task+'_NOTIFIED.json';p=pool/'results'/(task+'.json')
   if p.exists() and read(p)['status']=='COMPLETE' and not (states/marker).exists():event('S255_MODEL_STAGE',dict(model=model['slug'],phase=phase,task=task),marker);raise SystemExit(0)
 for task in graph['tasks']:
  p=pool/'results'/(task+'.json');invalid=pool/'invalid'/(task+'.json')
  if invalid.exists() or (p.exists() and read(p)['status']!='COMPLETE'):
   event('S255_TASK_ATTENTION',dict(task=task,result=read(p) if p.exists() else read(invalid)),'ATTENTION.json');raise SystemExit(2)
 ctl=ROOT/'resources/monitor/LIVE.json'
 if ctl.exists():
  d=read(ctl);age=time.time()-datetime.datetime.fromisoformat(d['time']).timestamp();pid=d['pid'];p=Path('/proc')/str(pid)/'stat';state=p.read_text().split()[2] if p.exists() else None
  if age>300 or state in (None,'Z'):
   event('S255_CONTROLLER_ATTENTION',dict(age_seconds=age,pid=pid,process_state=state),'CONTROLLER_ATTENTION.json');raise SystemExit(2)
 time.sleep(30)
