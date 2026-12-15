"""Hold this experiment's nodes after its final checkpoint evaluation is claimed."""
import os,json,time,subprocess
from pathlib import Path
from source_data import ROOT,read,write
POOL=ROOT.parents[2]/'compute-pool'
MAIN=POOL/'pools/main'
if __name__=='__main__':
 path=ROOT/'records/current-batch-handoff.json'
 reservation=read(path)
 end=reservation['after_epoch']
 tasks=reservation.get('evaluation_tasks') or [reservation['evaluation_task']]
 nodes=reservation.get('evaluation_nodes') or [reservation['evaluation_node']]
 write(ROOT/'records/batch-evaluation-guard-owner.json',dict(pid=os.getpid(),after_epoch=end,tasks=tasks,nodes=nodes))
 while True:
  current=read(path)
  if current['after_epoch']!=end or current['status'] not in ('PREPARED','SCORING'):
   print('GUARD_SUPERSEDED',flush=True);break
  if read(ROOT/'records/training-authorization.json')['status']!='RUN':
   print('USER_HOLD',flush=True);break
  claims=[MAIN/'claims'/task/'OWNER.json' for task in tasks]
  if all(c.exists() for c in claims):
   owners=[read(c) for c in claims]
   for node in nodes:
    assert node in reservation['training_jobs']
    subprocess.run([str(POOL/'bin/pool'),'node','drain',node+'-master-0'],check=True)
   current=read(path)
   if current['status']=='PREPARED':
    current.update(status='SCORING',evaluation_claims=owners,reserved_after_current_task=reservation['training_jobs'])
    write(path,current)
   print(json.dumps(dict(status='EVALUATION_NODES_HELD',after_epoch=end,evaluation_tasks=tasks,owners=[o['node'] for o in owners])),flush=True)
   break
  time.sleep(1)
