"""Foreground public-pool stage bridge for the isolated third stage."""
from ob_common_v1 import *
import fcntl


def main():
 folder=ROOT/'resources/observer_v1';folder.mkdir(parents=True,exist_ok=True)
 lock=(folder/'observe.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 sys.path.insert(0,'/mnt/workspace/compute-pool')
 from poollib.common import Pool
 from poollib.monitor import snapshot
 pool=Pool(POOL);previous=None
 while True:
  d=snapshot(pool,GROUP,heartbeat_seconds=120);counts={}
  for t in d['tasks']:counts[t['status']]=counts.get(t['status'],0)+1
  state=dict(tasks=[dict(id=t['id'],status=t['status']) for t in d['tasks']],alerts=d['alerts'],
   official_gate=(ROOT/'acceptance/DSW_NATIVE_V1.json').exists(),
   official_timing=(ROOT/'official_timing/formal/COMPLETE.json').exists(),
   full_TEST_equivalence=(ROOT/'acceptance/FULL_TEST_EQUIVALENCE_V1.json').exists())
  key=json.dumps(state,sort_keys=True)
  if key!=previous:
   print(json.dumps(dict(event='B21_S3_PUBLIC_STAGE',time=stamp(),counts=counts,
    running=[v['id'] for v in state['tasks'] if v['status']=='RUNNING'],alerts=d['alerts'],
    official_gate=state['official_gate'],official_timing=state['official_timing'],full_TEST_equivalence=state['full_TEST_equivalence'])),flush=True);previous=key
  save(folder/'LIVE.json',dict(status='MONITORING_STAGE3_OFFICIAL_BASE_AND_EQUIVALENCE',time=stamp(),pid=os.getpid(),**state),replace=True)
  if (ROOT/'acceptance/FINAL_DELIVERY_V1.json').exists():
   assert read(ROOT/'acceptance/FINAL_DELIVERY_V1.json')['all_required_work_complete'];return
  time.sleep(60)


if __name__=='__main__':main()
