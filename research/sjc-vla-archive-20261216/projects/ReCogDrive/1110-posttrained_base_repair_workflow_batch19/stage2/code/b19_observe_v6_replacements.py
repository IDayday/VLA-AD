"""One shared-pool snapshot/minute, scoped events and retained foreground wait."""
from b19_common import *
import fcntl

def resilient_snapshot(pool, snapshot):
    for attempt in range(8):
        try:return snapshot(pool, heartbeat_seconds=120)
        except (OSError, json.JSONDecodeError) as error:
            print(json.dumps(dict(event='B19_FACILITY_ALERT',alert=dict(code='MONITOR_TRANSIENT_READ_RETRY',subject='b19_private_observer',attempt=attempt+1,error=str(error)))),flush=True)
            time.sleep(min(4., .25*2**attempt))
    return None

def main():
    sys.path.insert(0, '/mnt/workspace/compute-pool')
    from poollib.common import Pool
    from poollib.monitor import snapshot
    folder = ROOT / 'resources/public_observer_v1'; folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / 'observer.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    old_owned = {x['node'] for x in read(ROOT / 'resources/NODE_AUTHORIZATION_V1.json')['nodes']}
    pool = Pool('/mnt/workspace/compute-pool/pools/main')
    prior, known = {}, set()
    print('B19_SINGLE_PUBLIC_OBSERVER_ACTIVE_V2', os.getpid(), flush=True)
    while True:
        replacement = ROOT / 'resources/replacement_nodes_v1/AUTHORIZATION_V1.json'
        owned = old_owned | ({x['node'] for x in read(replacement)['nodes']} if replacement.exists() else set())
        state = resilient_snapshot(pool, snapshot)
        if state is None:
            time.sleep(60);continue
        tasks = [x for x in state['tasks'] if x['id'].startswith(('b19_s2_','b16_rdiff_','b16_rgroup_free_'))]
        acknowledged_path = ROOT / 'resources/ACKNOWLEDGED_FAILURES_V1.json'
        acknowledged = set(read(acknowledged_path)['ids']) if acknowledged_path.exists() else set()
        ids = {x['id'] for x in tasks if x['id'] not in acknowledged}
        alerts = [x for x in state['alerts'] if x['subject'] in ids or x['subject'] in owned]
        for alert in alerts:
            key = json.dumps(alert, sort_keys=True)
            if key not in known: print(json.dumps(dict(event='B19_FACILITY_ALERT', alert=alert)), flush=True)
        known = {json.dumps(a, sort_keys=True) for a in alerts}
        current = {x['id']: x['status'] for x in tasks}
        changes = {key: value for key, value in current.items() if prior.get(key) != value}
        if changes: print(json.dumps(dict(event='B19_TASK_CHANGES', time=state['time'], changes=changes)), flush=True)
        summary = dict(status='ACTIVE_B19_SINGLE_SHARED_POOL_OBSERVER_V2', time=state['time'], pid=os.getpid(),
                       tasks=[{k:v for k,v in x.items() if k in ['id','group','status','progress','reasons']}
                              for x in tasks], alerts=alerts,
                       nodes=[{k:v for k,v in x.items() if k in ['node','status','tasks','time']}
                              for x in state['nodes'] if x['node'] in owned],
                       no_other_queue_tasks_modified=True, one_snapshot_per_minute=True)
        save(folder / 'LIVE.json', summary, replace=True)
        with (folder / 'EVENTS.jsonl').open('a') as f:
            f.write(json.dumps(dict(time=state['time'], changes=changes, alerts=alerts)) + '\n')
        if (ROOT / 'acceptance/STAGE2_COMPLETE.json').exists():
            print('B19_STAGE2_SCIENTIFIC_AND_REPORT_ACCEPTED', flush=True); return
        prior = current
        time.sleep(60)

if __name__ == '__main__': main()
