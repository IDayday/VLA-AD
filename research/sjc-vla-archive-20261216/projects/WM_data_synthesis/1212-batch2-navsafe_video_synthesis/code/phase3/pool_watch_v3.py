"""Foreground wait using the public monitor, scoped to this campaign and its live nodes."""
import argparse,sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib import monitor
from rank_health import inspect
from poollib.common import Pool,atomic,read
TASK=Path(__file__).resolve().parents[2]
SCHEDULE=TASK/'work/phase3/dlc-run/schedule.json'
class ScanDirectory:
    """List only the files for this read-only view of the public queue."""

    def __init__(self, entries):
        self.entries=entries

    def glob(self, pattern):
        return (path for path in self.entries if path.match(pattern))

    def iterdir(self):
        return iter(self.entries)


class ScanPath:
    def __init__(self, path, tasks, nodes):
        self.path=path
        self.tasks=tasks
        self.nodes=nodes

    def __truediv__(self, name):
        if name=='tasks':
            return ScanDirectory(self.tasks)
        if name=='nodes':
            return ScanDirectory(self.nodes)
        return self.path/name


def campaign_view(pool, ids):
    tasks=[]
    nodes=set()
    for ident in ids:
        task=pool.path/'tasks'/(ident+'.json')
        if not task.exists():
            continue
        tasks.append(task)
        claim=pool.path/'claims'/ident/'OWNER.json'
        if claim.exists() and not (pool.path/'results'/task.name).exists():
            nodes.add(pool.path/'nodes'/read(claim)['node'])
    return SimpleNamespace(path=ScanPath(pool.path,tasks,nodes),resolve=pool.resolve)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--timeout-seconds',type=float,default=21600)
    a=p.parse_args()
    original=monitor.snapshot
    group=read(SCHEDULE)['group']
    def scoped(pool,group=None,heartbeat_seconds=180.):
        schedule=read(SCHEDULE)
        if schedule['group']!=group or not schedule.get('active'):
            raise ValueError('The active campaign changed; reload its schedule')
        directory=Path(schedule['formal_plan']).parent
        quality=directory/'quality-tasks.json'
        current=set(schedule['ids'])
        if quality.is_file():
            current.update(read(quality)['ids'])
        result=original(campaign_view(pool,current),group,heartbeat_seconds)
        result['tasks']=[t for t in result['tasks'] if t['id'] in current]
        states={t['id']:t['status'] for t in result['tasks']}
        result['all_complete']=states.keys()==current and all(s=='COMPLETE' for s in states.values())
        nodes={t['node'] for t in result['tasks'] if t.get('node') and t['status'] in {'RUNNING','CLAIMED_NOT_STARTED'}}
        keep=[x for x in result['alerts'] if x['subject'] in current|nodes]
        result['outside_campaign_alerts']=len(result['alerts'])-len(keep)
        result['alerts']=keep+inspect(result['tasks'])
        for task in result['tasks']:
            node=task.get('node','').removesuffix('-master-0')
            if node in schedule.get('excluded_nodes',[]):
                result['alerts'].append(dict(code='EXCLUDED_NODE_CLAIM',subject=task['id'],node=node))
        unreadable={x['subject'] for x in keep if x['code']=='TASK_STATE_UNREADABLE'}
        for ident in current.difference(states,unreadable):
            result['alerts'].append(dict(code='CURRENT_TASK_MISSING',subject=ident))
        result['nodes']=[n for n in result['nodes'] if n['node'] in nodes]
        atomic(TASK/'work/phase3/dlc-run/monitor-v3.json',result)
        return result
    monitor.snapshot=scoped
    pool=Pool(Path('/mnt/workspace/compute-pool/pools/main'))
    return monitor.watch(pool,group,poll=60.,heartbeat=180.,timeout=a.timeout_seconds)
if __name__=='__main__':raise SystemExit(main())

