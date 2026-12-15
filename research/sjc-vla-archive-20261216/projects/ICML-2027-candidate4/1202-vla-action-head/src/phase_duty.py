"""Read full-minute cloud accelerator duty in completed, verified 16-device study jobs."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import mean
import sys

from node import JOBS, TASK

sys.path.insert(0, '/mnt/workspace/dlc-gpu-report')
from gpu_report.client import Client
from gpu_report.collect import fetch_metric


POOL = Path('/mnt/workspace/compute-pool/pools/main')


def load(path):
    return json.loads(path.read_bytes())


def main(tasks, output):
    records = []
    for task in tasks:
        spec = load(POOL/'tasks'/(task+'.json'))
        start = load(POOL/'claims'/task/'STARTED.json')
        result = load(POOL/'results'/(task+'.json'))
        node = start['owner']['instance_id']
        if (node not in JOBS or spec['group'] != 'c4-vla1202' or result['status'] != 'COMPLETE'
                or len(start['allocation']['devices']) != 16):
            raise ValueError('Only a completed authorized whole-node scientific run is eligible')
        records.append((task, node, datetime.fromisoformat(start['time']), datetime.fromisoformat(result['time'])))
    output = output.resolve()
    if output.parent != TASK/'records':
        raise ValueError('Use a project records directory')
    output.mkdir(exist_ok=True)
    (output/'metrics').mkdir(exist_ok=True)
    region = 'cn-wulanchabu'
    client = Client(region)
    summary = {}
    for node in sorted({r[1] for r in records}):
        rows = [r for r in records if r[1] == node]
        intervals = [{'start': r[2].timestamp(), 'end': r[3].timestamp()} for r in rows]
        live = client.request('pai-dlc', 'GetJob', job_id=node)
        if live.get('JobId') != node:
            raise ValueError('Cloud returned another job')
        points = fetch_metric(client, {'job': live, 'segments': intervals}, output, region)
        for (task, _, begin, end), interval in zip(rows, intervals):
            minutes = list(range(math.ceil(interval['start']/60)*60,
                                 math.floor(interval['end']/60)*60, 60))
            values = [points[t] for t in minutes if t in points]
            summary[task] = {'job': node, 'start_utc': begin.isoformat(), 'end_utc': end.isoformat(),
                             'full_minutes': len(minutes), 'observed_minutes': len(values),
                             'mean_percent': mean(values) if values else None,
                             'min_percent': min(values, default=None), 'max_percent': max(values, default=None),
                             'complete_coverage': bool(minutes) and len(minutes) == len(values)}
    result = {'as_of_utc': datetime.now(timezone.utc).isoformat(), 'source': 'JOB_GPU_ACCELERATOR_DUTTY_UTIL',
              'scope': 'Full clock minutes inside nonpreemptive 16-device task allocations, per job.', 'tasks': summary}
    (output/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    for task, row in summary.items():
        print(task, row['observed_minutes'], '/', row['full_minutes'], row['mean_percent'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('tasks', nargs='+')
    a = p.parse_args()
    main(a.tasks, a.output)
