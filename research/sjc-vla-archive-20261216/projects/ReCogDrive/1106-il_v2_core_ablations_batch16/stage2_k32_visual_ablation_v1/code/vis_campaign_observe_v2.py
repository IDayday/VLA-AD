"""Persistent event bridge using public snapshots, including later raw tasks.

Does not submit, retry, stop or alter any scientific/public-worker process.
"""
from vis_common_v1 import *
import fcntl
import time


def main():
    folder = ROOT / 'resources/campaign_observer_v2'; folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / 'observe.lock').open('a+'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    sys.path.insert(0, '/mnt/workspace/compute-pool')
    from poollib.common import Pool
    from poollib.monitor import snapshot
    pool = Pool(Path('/mnt/workspace/compute-pool/pools/main'))
    previous = None
    while True:
        state = snapshot(pool, GROUP, heartbeat_seconds=120)
        reviewed = read(ROOT / 'resources/evaluation_progress_recovery_v2/CAUSE_V1.json')
        assert reviewed['status'] == 'REVIEWED_PUBLIC_PROGRESS_WRITER_RACE'
        reviewed_alerts = [a for a in state['alerts'] if a['code']=='TASK_FAILED' and a['subject']==reviewed['failed_task']]
        state['alerts'] = [a for a in state['alerts'] if a not in reviewed_alerts]
        tasks = [dict(id=t['id'], status=t['status']) for t in state['tasks']]
        counts = {}
        for t in tasks:
            counts[t['status']] = counts.get(t['status'], 0) + 1
        value = dict(tasks=tasks, alerts=state['alerts'],
            own_science_accepted=[m for m in ['NO_DINO', 'REUSE_RCD'] if (ROOT / 'acceptance' / (m + '_MODEL_V1.json')).exists()],
            own_raw_accepted=[m for m in ['NO_DINO', 'REUSE_RCD'] if (ROOT / 'deployment_v1' / ('VIS_' + m) / 'ACCEPTANCE.json').exists()])
        signature = json.dumps(value, sort_keys=True)
        if signature != previous:
            print(json.dumps(dict(event='VISUAL_PUBLIC_CAMPAIGN_STAGE', time=stamp(), counts=counts,
                running=[t['id'] for t in tasks if t['status'] == 'RUNNING'], alerts=value['alerts'], reviewed_alerts=reviewed_alerts,
                science=value['own_science_accepted'], raw=value['own_raw_accepted'])), flush=True)
            previous = signature
        save(folder / 'LIVE.json', dict(status='MONITORING_PUBLIC_VISUAL_F_AND_LATER_RAW_TASKS',
            time=stamp(), pid=os.getpid(), reviewed_alerts=reviewed_alerts, **value), replace=True)
        if (ROOT / 'acceptance/FINAL_DELIVERY_V1.json').exists():
            assert read(ROOT / 'acceptance/FINAL_DELIVERY_V1.json')['all_required_work_complete']
            save(folder / 'COMPLETE.json', dict(status='PASS_VISUAL_PUBLIC_OBSERVER_NORMAL_FINAL_DELIVERY', time=stamp()))
            return
        time.sleep(60)


if __name__ == '__main__':
    main()
