"""Use the shared pool monitor scoped to this batch and retain resource timing evidence."""
from pathlib import Path
from datetime import datetime
from contextlib import redirect_stdout
import sys
from cohort import TASK, REC, WORK, save
sys.path.insert(0,str(TASK/'code/phase3'))
from pool_watch_v3 import Pool, campaign_view, monitor, read

GROUP='wm2-p4-1215'
POOL=Pool(Path('/mnt/workspace/compute-pool/pools/main'))
IDS=[GROUP+'-'+tag for tag in ['pixels-r1','feat-smoke','feat-rest','vl-smoke','focus-smoke',
                              'focus-rest','super-riders-r1','tracks','condition16']]


def receipts():
    jobs=[]
    for task in IDS:
        started=read(POOL.path/'claims'/task/'STARTED.json')
        end=read(POOL.path/'results'/(task+'.json'))
        assert end['status']=='COMPLETE'
        assert end['node'].split('-')[0] not in ('dlch51tsb9i3j45f','dlc1cnpg5nenooj4')
        duration=(datetime.fromisoformat(end['time'])-datetime.fromisoformat(started['time'])).total_seconds()
        devices=end['allocation']['devices']
        jobs.append(dict(task=task,node=end['node'],seconds=duration,cards=len(devices),
                         cpus=len(end['allocation']['cpu_ids']),ppu_hours=len(devices)*duration/3600,
                         start=started['time'],end=end['time'],task_sha256=end['task_digest']))
    save(REC/'resources.json',jobs)


def main():
    original=monitor.snapshot
    def scoped(pool,group,heartbeat):
        state=original(campaign_view(pool,IDS),group,heartbeat)
        if set(t['id'] for t in state['tasks'])!=set(IDS):
            raise RuntimeError('Incomplete campaign')
        for log in (WORK/'condition-test/run').glob('rank-*.log'):
            if 'Traceback (most recent call last)' in log.read_text(errors='replace'):
                state['alerts'].append(dict(subject=IDS[-1],code='RENDER_TRACEBACK',log=str(log)))
        save(WORK/'latest.json',state)
        return state
    monitor.snapshot=scoped
    with (WORK/'foreground.log').open('a') as out,redirect_stdout(out):
        status=monitor.watch(POOL,GROUP,poll=40,heartbeat=180,timeout=4200)
    if status==0:
        receipts()
    print(status)
    return status


if __name__=='__main__':
    raise SystemExit(main())
