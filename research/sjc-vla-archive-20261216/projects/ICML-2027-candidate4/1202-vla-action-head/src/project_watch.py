"""Follow project jobs through the public pool monitor, including documented superseded failures."""
from collections import Counter
import json
from pathlib import Path
import sys
from time import sleep

from node import JOBS, TASK

sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib.common import Pool, atomic
from poollib.monitor import snapshot


RECOVERY = {'c4-1202-continuous-choice-3':'c4-1202-continuous-choice-reaggregate',
            'c4-1202-continuous-choice-verify-3':'c4-1202-continuous-choice-reaggregate',
            'c4-1202-continuous-choice-report':'c4-1202-continuous-choice-reaggregate',
            'c4-1202-formal-score-navhard':'c4-1202-formal-navhard-lossless',
            'c4-1202-native-il-tune':'c4-1202-native-il-tune-scores'}


def main():
    pool = Pool(Path('/mnt/workspace/compute-pool/pools/main'))
    output = TASK/'records/pool-status.json'
    previous = set()
    while True:
        try:
            state = snapshot(pool, 'c4-vla1202', 600)
            tasks = {r['id']:r for r in state['tasks']}
            covered = {k:v for k,v in RECOVERY.items() if k in tasks
                       and tasks.get(v,{}).get('status') == 'COMPLETE'}
            nodes = {job+'-master-0' for job in JOBS}
            alerts = [r for r in state['alerts'] if r['subject'] not in covered
                      and (r['subject'] in nodes or r['subject'].startswith('c4-1202-'))]
            active = [r for r in tasks.values() if r['status'] in ('RUNNING','CLAIMED_NOT_STARTED')]
            services = [{'node':n['node'],'time':n['time'],'status':n['status']} for n in state['nodes']
                        if n['node'] in nodes]
            result = {'utc':state['time'],'counts':dict(Counter(r['status'] for r in tasks.values())),
                      'active':active,'own_nodes':services,'open_alerts':alerts,'recovered_or_replaced':covered}
            atomic(output,result)
            signatures = {(r['subject'],r['code']) for r in alerts}
            if signatures - previous:
                print(json.dumps({'utc':state['time'],'attention':alerts}),flush=True)
            previous = signatures
            quota = json.loads((TASK/'records/quota-control-state.json').read_bytes())
            if quota['status'] == 'wind_down':
                return
        except (OSError,ValueError) as error:
            print(type(error).__name__, str(error)[:300], flush=True)
        sleep(60)


if __name__ == '__main__':
    main()
