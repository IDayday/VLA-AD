"""Run the shared pool waiter with NAVTEST's task and allocation scope."""
import argparse
from pathlib import Path
import sys

from dlc_navtest import GROUP, HANDOVER, POOL
from full_navtest import RUN, read
from prepare import TASK, write_json

sys.path.insert(0, str(POOL))
from poollib.common import Pool, age
from poollib import monitor

PUBLIC_SNAPSHOT = monitor.snapshot
NODES = {job + '-master-0' for job in (TASK / 'configs/navtest-dlc-nodes.txt').read_text().splitlines()}
INFRASTRUCTURE_ALERTS = {'NODE_HEARTBEAT_STALE', 'RECOVERY_REQUIRED', 'NODE_STATE_UNREADABLE',
                         'NODE_EXPIRY_NEAR', 'BOOT_STATE_UNREADABLE', 'WORKER_FAILED', 'STARTUP_FAILED'}


def navtest_snapshot(pool, group, heartbeat_seconds):
    state = PUBLIC_SNAPSHOT(pool, group, heartbeat_seconds)
    submitted = HANDOVER / 'submitted.json'
    expected = {row['id'] for row in read(submitted)['tasks']} if submitted.is_file() else set()
    if expected:
        tasks = [task for task in state['tasks'] if task['id'] in expected]
    else:
        tasks = state['tasks']
    ids = {task['id'] for task in tasks}
    active_nodes = {task.get('node') for task in tasks if task['status'] in ('RUNNING', 'CLAIMED_NOT_STARTED')}
    bound_nodes = [row for row in state['nodes'] if row.get('node') in NODES]
    alerts = [alert for alert in state['alerts'] if alert['subject'] in ids
              or (alert['subject'] in active_nodes and alert['code'] in INFRASTRUCTURE_ALERTS)]
    if expected - ids:
        alerts.append({'code': 'NAVTEST_QUEUE_TASKS_MISSING', 'subject': GROUP, 'missing': sorted(expected - ids)})
    good_nodes = [node for node in bound_nodes if node['status'] in ('COMPUTING', 'READY_IDLE')
                  and 'time' in node and age(node['time']) <= heartbeat_seconds]
    if tasks and all(task['status'] in ('QUEUED', 'WAITING_DEPENDENCY') for task in tasks) and not good_nodes:
        alerts.append({'code': 'NO_LIVE_NAVTEST_NODES', 'subject': GROUP})
    dsw = read(HANDOVER / 'checkpoint.json')['dsw_committed'] if (HANDOVER / 'checkpoint.json').is_file() else 0
    scores = {f'v{version}': read(RUN / f'v{version}-progress.json')['scored'] for version in (1, 2)
              if (RUN / f'v{version}-progress.json').is_file()}
    complete = bool(expected) and ids == expected and all(task['status'] == 'COMPLETE' for task in tasks)
    summary = {'time': state['time'], 'tasks': tasks, 'nodes': [{key: row.get(key) for key in ('node', 'time', 'status')}
                for row in bound_nodes], 'alerts': alerts, 'all_complete': complete, 'dsw_committed': dsw,
               'scored_in_dsw': scores}
    write_json(HANDOVER / 'public-watch-progress.json', summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--once', action='store_true')
    args = p.parse_args()
    pool = Pool(POOL / 'pools/main', workspace=POOL.parent)
    if args.once:
        import json
        print(json.dumps(navtest_snapshot(pool, GROUP, 120)))
        return 0
    if not (HANDOVER / 'submitted.json').is_file():
        raise ValueError('NAVTEST has not been submitted yet')
    monitor.snapshot = navtest_snapshot
    return monitor.watch(pool, GROUP, poll=60, heartbeat=120)


if __name__ == '__main__':
    sys.exit(main())
