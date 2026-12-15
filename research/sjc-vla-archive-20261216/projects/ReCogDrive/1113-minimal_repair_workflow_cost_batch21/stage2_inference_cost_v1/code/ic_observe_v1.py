"""Public-pool event bridge; no task retries, node operations, or scheduling changes."""
from ic_common_v2 import *
import fcntl

def main():
    root=ROOT/'resources/observer_v1';root.mkdir(parents=True,exist_ok=True)
    lock=(root/'observe.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sys.path.insert(0,'/mnt/workspace/compute-pool')
    from poollib.common import Pool
    from poollib.monitor import snapshot
    pool=Pool(POOL);previous=None
    while True:
        d=snapshot(pool,GROUP,heartbeat_seconds=120);counts={}
        for t in d['tasks']:counts[t['status']]=counts.get(t['status'],0)+1
        state=dict(tasks=[dict(id=t['id'],status=t['status']) for t in d['tasks']],alerts=d['alerts'],
            timing_done=(ROOT/'timing_v2/formal/COMPLETE.json').exists(),
            profile_done=[r for r in ROUTES if (ROOT/'profiles_v4/formal'/r/'COMPLETE.json').exists()])
        key=json.dumps(state,sort_keys=True)
        if key!=previous:
            print(json.dumps(dict(event='B21_S2_PUBLIC_STAGE',time=stamp(),counts=counts,
                running=[t['id'] for t in state['tasks'] if t['status']=='RUNNING'],alerts=state['alerts'],
                timing_done=state['timing_done'],profile_done=state['profile_done'])),flush=True)
            previous=key
        save(root/'LIVE.json',dict(status='MONITORING_SECOND_STAGE_PUBLIC_TASKS',time=stamp(),pid=os.getpid(),**state),replace=True)
        if (ROOT/'acceptance/FINAL_DELIVERY_V1.json').exists():
            assert read(ROOT/'acceptance/FINAL_DELIVERY_V1.json')['all_required_work_complete']
            save(root/'COMPLETE.json',dict(status='NORMAL_B21_SECOND_STAGE_PUBLIC_MONITOR_COMPLETE',time=stamp()));return
        time.sleep(60)

if __name__=='__main__':main()
