"""Enforce the user-requested hold before allowing public workers to resume."""
import sys,time,subprocess
from pathlib import Path
from source_data import ROOT,read,write
if __name__=='__main__':
 assert read(ROOT/'records/training-authorization.json')['status']=='RUN','Training is held pending user notification'
 wait=read(ROOT/'records/node-rotation/wait-new-node.json')
 assert time.time()>=wait['not_before_timestamp'],'Eight-minute hold remains active'
 record=read(Path(sys.argv[1]))
 run=Path(record['run']);pool=ROOT.parents[2]/'compute-pool'
 assert record['jobs']==read(ROOT/'records/active-training-cluster.json')['jobs']
 for i,job in enumerate(record['jobs']):
  assert read(Path(record['manifests'][i]).with_name(f'submitted-r{i}.json'))['results']
  r=read(pool/'pools/main/nodes'/(job+'-master-0')/'LIVE.json')
  assert r['status']=='DRAINED' and not r['tasks'] and not r['unresolved']
 write(run/'start.json',dict(status='PASS',from_step=record['from_step'],jobs=record['jobs'],activated_at=time.time()))
 for job in record['jobs']:subprocess.run([str(pool/'bin/pool'),'node','accept',job+'-master-0'],check=True)
 wait.update(status='COMPLETED',resumed_at=time.time(),run=str(run));write(ROOT/'records/node-rotation/wait-new-node.json',wait)
 write(ROOT/'records/active-training-cluster.json',dict(status='PASS',jobs=record['jobs'],run=str(run),group=record['group'],tasks=[read(Path(m))['tasks'][0]['id'] for m in record['manifests']],priority=-1100))
 print('resume released after hold',record['jobs'],flush=True)
