"""Use the public monitor, waking for window sealing and authorized node disposition."""
import argparse,datetime,sys,time
from pathlib import Path
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib import monitor
from poollib.common import Pool,atomic,read
from rank_health import inspect
TASK=Path(__file__).resolve().parents[2];DEST=TASK/'work/phase3/dlc-run/window-20261214'
def main():
    p=argparse.ArgumentParser();p.add_argument('--timeout-seconds',type=float,default=3600)
    p.add_argument('--poll-seconds',type=float,default=60);a=p.parse_args()
    plan=read(DEST/'plan.json');native=monitor.snapshot
    def scoped(pool,group=None,heartbeat_seconds=180):
        state=native(pool,group,heartbeat_seconds);tasks={t['id'] for t in state['tasks']}
        nodes={t['node'] for t in state['tasks'] if t.get('node') and t['status'] in ['RUNNING','CLAIMED_NOT_STARTED']}
        state['alerts']=[e for e in state['alerts'] if e['subject'] in tasks|nodes]+inspect(state['tasks'])
        handled={read(p)['task'] for p in (DEST/'handled').glob('*.json')} if (DEST/'handled').exists() else set()
        for task in state['tasks']:
            if task['id'] in handled:continue
            if task['status']=='COMPLETE':state['alerts'].append(dict(code='WINDOW_SAVE_AND_DISPOSE_NODE',subject=task['id']))
            if task['status']=='RUNNING' and task.get('elapsed_seconds',0)>16245:
                state['alerts'].append(dict(code='WINDOW_DEADLINE_NEEDS_STOP',subject=task['id']))
        state['nodes']=[n for n in state['nodes'] if n['node'] in nodes]
        atomic(DEST/'monitor.json',state);return state
    monitor.snapshot=scoped
    return monitor.watch(Pool(Path('/mnt/workspace/compute-pool/pools/main')),plan['group'],poll=a.poll_seconds,heartbeat=180,timeout=a.timeout_seconds)
if __name__=='__main__':raise SystemExit(main())
