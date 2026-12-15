"""Observe the TRAIN shard group using the public compute-pool monitor."""
import argparse
import errno
import subprocess
import sys
import time

from dlc_train_autolabel import POOL, RUN, SHARDS, accept, optional_json, shard_dir
from train_autolabel import TASK, read, utc_now, write

sys.path.insert(0, str(POOL))
from poollib.common import age


def scoped_state(submission):
    """Read the public pool receipts for this group and its assigned nodes."""
    pool = POOL / 'pools/main'
    tasks = []
    alerts = []
    for spec in submission['tasks']:
        task_id = spec['task_id']
        claim = pool / 'claims' / task_id
        owner = optional_json(claim / 'OWNER.json')
        result = optional_json(pool / 'results' / f'{task_id}.json')
        started = optional_json(claim / 'STARTED.json')
        task_progress = optional_json(claim / 'PROGRESS.json')
        invalid = optional_json(pool / 'invalid' / f'{task_id}.json')
        status = result.get('status') or (
            'INVALID' if invalid else 'RUNNING' if started else 'CLAIMED_NOT_STARTED' if owner else 'QUEUED'
        )
        node = owner.get('node') or result.get('node')
        tasks.append({'id': task_id, 'node': node, 'status': status, 'progress': task_progress})
        if status in ('FAILED', 'LOST', 'INVALID'):
            alerts.append({'subject': task_id, 'code': status})
        elif status == 'RUNNING':
            live = optional_json(pool / 'nodes' / node / 'LIVE.json') if node else {}
            if not live or age(live['time']) > 120:
                alerts.append({'subject': node, 'code': 'NODE_HEARTBEAT_STALE'})
            last = task_progress.get('advanced_at', started['time'])
            if age(last) > 1800:
                alerts.append({'subject': task_id, 'code': 'TASK_STALLED'})
        elif status == 'CLAIMED_NOT_STARTED' and age(owner['time']) > 120:
            alerts.append({'subject': task_id, 'code': 'CLAIM_NOT_STARTED'})
    return {'tasks': tasks, 'all_complete': all(t['status'] == 'COMPLETE' for t in tasks), 'alerts': alerts}


def summarize(state, submission, root_dir):
    submitted = {item['task_id']: item for item in submission['tasks']}
    tasks = []
    for row in state['tasks']:
        task_id = row['id']
        number = submitted[task_id]['shard']
        part = root_dir(number)
        attempt = part / 'attempts' / task_id
        progress = optional_json(attempt / 'progress.json')
        accepted = optional_json(part / 'ACCEPTED.json')
        completed = accepted.get('total', progress.get('attempted', 0))
        failed = accepted.get('failed', progress.get('failed', 0))
        parity = sum(
            optional_json(path).get('status') == 'PASS'
            for path in attempt.glob('rank-*-parity.json')
        )
        rate = sum(3600 / v for v in progress.get('rank_seconds_per_sample', []) if v)
        serial = optional_json(part / 'READY.json')
        tasks.append({
            'id': task_id, 'node': row.get('node') or accepted.get('node'), 'shard': number,
            'status': row['status'], 'total': serial.get('remaining', submitted[task_id]['total']), 'committed': completed,
            'failed': failed, 'parity_pass': parity, 'recent_labels_per_hour': round(rate),
            'phase': row.get('progress', {}).get('phase'),
            'serial_committed': serial.get('serial_committed', 0),
            'serial_failed': sum(lane['failed'] for lane in serial.get('lanes', [])),
        })
    active_nodes = {row['node'] for row in tasks if row['status'] == 'RUNNING'}
    relevant = [item for item in state['alerts'] if item['subject'] in active_nodes | submitted.keys()]
    return {
        'time': utc_now(), 'group': submission['group'], 'tasks': tasks,
        'committed': sum(row['committed'] for row in tasks),
        'labeled': sum(row['committed'] - row['failed'] for row in tasks),
        'failed': sum(row['failed'] for row in tasks),
        'serial_committed': sum(row['serial_committed'] for row in tasks),
        'serial_failed': sum(row['serial_failed'] for row in tasks),
        'total': sum(row['total'] for row in tasks),
        'all_complete': len(tasks) == len(SHARDS) and state['all_complete'],
        'alerts': relevant,
    }


def watch(run, root_dir, accept_group):
    submission = read(run / 'submitted.json')
    out = run / 'public-watch-progress.json'
    consecutive_stale = 0
    while True:
        try:
            summary = summarize(scoped_state(submission), submission, root_dir)
            write(out, summary)
        except OSError as error:
            if error.errno != errno.ESTALE or consecutive_stale == 3:
                raise
            consecutive_stale += 1
            time.sleep(2)
            continue
        consecutive_stale = 0
        if summary['alerts']:
            print(summary, flush=True)
            return 2
        if summary['all_complete']:
            for trial in range(3):
                try:
                    accept_group()
                    break
                except OSError as error:
                    if error.errno != errno.ESTALE or trial == 2:
                        raise
                    time.sleep(2)
            subprocess.run([sys.executable, '-B', str(TASK / 'code/report.py')], check=True)
            return 0
        time.sleep(60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefetch', action='store_true')
    if parser.parse_args().prefetch:
        import dlc_train_autolabel_prefetch as fast

        raise SystemExit(watch(fast.RUN, fast.shard_dir, fast.accept))
    raise SystemExit(watch(RUN, shard_dir, accept))
