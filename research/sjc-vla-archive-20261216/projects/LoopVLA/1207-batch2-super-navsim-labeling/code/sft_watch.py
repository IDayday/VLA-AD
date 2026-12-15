"""Run the public pool foreground watcher for one SFT phase."""
import argparse
from pathlib import Path
import sys

from prepare import TASK, write_json
from sft_data import SFT

POOL = TASK.parents[1] / 'compute-pool'
sys.path.insert(0, str(POOL))
from poollib import monitor
from poollib.common import Pool, age


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group')
    parser.add_argument('--also', action='append', default=[])
    parser.add_argument('--timeout', type=float, default=600)
    args = parser.parse_args()
    root = SFT / 'monitor'
    root.mkdir(exist_ok=True)
    public_snapshot = monitor.snapshot

    def scoped(pool, group, heartbeat):
        state = public_snapshot(pool, group, heartbeat)
        more = [public_snapshot(pool, other, heartbeat) for other in args.also]
        for extra in more:
            state['tasks'].extend(extra['tasks'])
            state['alerts'].extend(alert for alert in extra['alerts'] if alert not in state['alerts'])
        state['all_complete'] &= all(extra['all_complete'] for extra in more)
        ids = {task['id'] for task in state['tasks']}
        nodes = {task.get('node') for task in state['tasks'] if task['status'] in ('RUNNING', 'CLAIMED_NOT_STARTED')}
        state['alerts'] = [alert for alert in state['alerts'] if alert['subject'] in ids | nodes]
        state['nodes'] = [{'node': row.get('node'), 'time': row['time'], 'status': row['status']}
                          for row in state['nodes'] if row.get('node') in nodes or age(row['time']) < heartbeat]
        write_json(root / f'{group}.json', state)
        return state

    monitor.snapshot = scoped
    return monitor.watch(Pool(POOL / 'pools/main', workspace=POOL.parent), args.group, poll=60, heartbeat=120,
                         timeout=args.timeout)


if __name__ == '__main__':
    sys.exit(main())
