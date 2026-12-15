"""Track terminal status and validate the eight official result receipts."""

import argparse
from collections import Counter
from pathlib import Path
import time

from campaign import CAMPAIGN, LEDGER, POOL, RECORDS, SEED, atomic, read, snapshot


def inspect():
    jobs = read(LEDGER)['jobs']
    resume_path = RECORDS / 'edge-resume-submission.json'
    if resume_path.is_file():
        resume = read(resume_path)
        assert resume['original'] == jobs['edge']['id'] and resume['seed'] == SEED
        jobs['edge'] = resume
    view = snapshot(POOL, CAMPAIGN, heartbeat_seconds=180)
    found = {t['id']: t for t in view['tasks']}
    ids = {job['id'] for job in jobs.values()}
    nodes = {found[task].get('node') for task in ids & found.keys()}
    pause_path = RECORDS / 'edge-pause.json'
    pause = read(pause_path) if pause_path.is_file() else {}
    alerts = [a for a in view['alerts'] if a['subject'] in ids | nodes
              and not (pause and a['subject'] == pause['id'] and a['code'] == 'TASK_FAILED')
              and a['code'] != 'LIFETIME_UTILIZATION_UNHEALTHY']
    results = {}
    for model, job in jobs.items():
        task = job['id']
        item = dict(found.get(task, {'status': 'MISSING'}))
        results[model] = item
        if task == pause.get('id') and item['status'] in ('RUNNING', 'FAILED'):
            item['status'] = 'PAUSED' if pause['status'] == 'PAUSED' else 'PAUSING'
            if pause['status'] == 'PAUSED':
                item['pause_receipt'] = str(pause_path)
            continue
        if item['status'] == 'MISSING':
            alerts.append(dict(code='MISSING_NAVSAFE_TASK', subject=task))
        if item['status'] != 'COMPLETE':
            continue
        receipt = Path(job['output']) / 'accepted.json'
        try:
            r = read(receipt)
            assert (r['status'], r['seed'], r['model'], r['summary']['scored']) == ('PASS', SEED, model, 280)
            item['accepted'] = str(receipt)
        except (OSError, KeyError, ValueError, AssertionError) as error:
            alerts.append(dict(code='INVALID_NAVSAFE_RECEIPT', subject=task, error=repr(error)))
    return dict(time=view['time'], alerts=alerts,
                complete=all(x.get('accepted') or x['status'] == 'PAUSED' for x in results.values()), results=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    while True:
        state = inspect()
        atomic(RECORDS / 'watch.json', state)
        if args.once or state['complete'] or state['alerts']:
            print(Counter(x['status'] for x in state['results'].values()), state['alerts'], flush=True)
            raise SystemExit(2 if state['alerts'] else 0)
        time.sleep(60)
