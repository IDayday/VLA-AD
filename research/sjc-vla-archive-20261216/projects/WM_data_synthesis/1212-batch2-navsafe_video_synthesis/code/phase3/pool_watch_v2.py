"""Foreground wait using the public monitor, scoped to this campaign and its live nodes."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib import monitor
from rank_health import inspect
from poollib.common import Pool,atomic,read
TASK=Path(__file__).resolve().parents[2]
GROUP='wm2-phase3-video-20261212'
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--timeout-seconds',type=float,default=21600)
    a=p.parse_args()
    original=monitor.snapshot
    authorized={'dlcw7ybd7pcjmbu1-master-0','dlcvy04jvbvkwf4k-master-0'}
    def scoped(pool,group=None,heartbeat_seconds=180.):
        result=original(pool,group,heartbeat_seconds)
        tasks={t['id'] for t in result['tasks']}
        nodes=authorized|{t['node'] for t in result['tasks'] if t.get('node')}
        keep=[x for x in result['alerts'] if x['subject'] in tasks|nodes]
        # Old node registrations remain a shared-pool administrative concern.
        # Their alerts are retained as counts, with no shared state modified.
        result['outside_campaign_alerts']=len(result['alerts'])-len(keep)
        result['alerts']=keep+inspect(result['tasks'])
        result['nodes']=[n for n in result['nodes'] if n['node'] in nodes]
        atomic(TASK/'work/phase3/dlc-run/monitor-v2.json',result)
        return result
    monitor.snapshot=scoped
    pool=Pool(Path('/mnt/workspace/compute-pool/pools/main'))
    return monitor.watch(pool,GROUP,poll=60.,heartbeat=180.,timeout=a.timeout_seconds)
if __name__=='__main__':raise SystemExit(main())

