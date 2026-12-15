"""Use public monitoring for the active trainers, evaluations and node admissions."""
import sys,time,json
from pathlib import Path
from source_data import ROOT,read,write
sys.path.insert(0,str(ROOT.parents[2]/'compute-pool'))
from poollib.common import Pool
from poollib.monitor import snapshot
POOL=Pool(ROOT.parents[2]/'compute-pool/pools/main')
CANON=ROOT/'runs/selected65k-v2-b192-e04-r2'
last=None
while True:
 active=read(ROOT/'records/active-training-cluster.json')
 groups=set([active.get('group',''), 'edge1210-s6-adaptive-v1'])-{''}
 all_tasks=[];all_alerts=[];all_nodes=[]
 for group in sorted(groups):
  state=snapshot(POOL,group,180)
  tasks=state['tasks'];subjects={t['id'] for t in tasks};subjects.update(t['node'] for t in tasks if 'node' in t)
  recovered_path=ROOT/'records/recovered-tasks.json'
  recovered=read(recovered_path) if recovered_path.exists() else {}
  acknowledged={old for old, record in recovered.items()
                if record.get('reason') and (POOL.path/'tasks'/(record['replacement']+'.json')).exists()
                and (POOL.path/'results'/(old+'.json')).exists()
                and read(POOL.path/'results'/(old+'.json'))['status']=='FAILED'}
  alerts=[a for a in state['alerts'] if a['subject'] in subjects and a['subject'] not in acknowledged]
  all_tasks+=tasks;all_alerts+=alerts
  all_nodes += [n for n in state['nodes'] if n['node'] in subjects]
 row=dict(time=state['time'],tasks=all_tasks,alerts=all_alerts,nodes=all_nodes,active=active)
 if (CANON/'train/progress.json').exists():row['training']=read(CANON/'train/progress.json')
 row['scores']=[read(p) for p in sorted(CANON.glob('navtest-epoch-*.json'))]
 watch=read(ROOT/'records/node-watch-latest.json')
 policy=read(ROOT/'records/node-rotation/policy.json')
 row['pending_nodes']=[r for r in watch['jobs'] if r['job_id'] in policy['pending_jobs']]
 write(ROOT/'records/active-monitor.json',row)
 brief=dict(time=row['time'],tasks={r['id']:r['status'] for r in all_tasks},alerts=all_alerts,
  step=row.get('training',{}).get('step'),scores=[{k:r[k] for k in ('epoch','pdms','epdms')} for r in row['scores']],
  pending_nodes=[(r['job_id'],r['status']) for r in row['pending_nodes']])
 if brief!=last:print(json.dumps(brief),flush=True);last=brief
 if all_alerts:raise SystemExit(2)
 if any(r['status'] in ('EnvPreparing','SanityChecking','Running') for r in row['pending_nodes']):raise SystemExit(4)
 time.sleep(45)
