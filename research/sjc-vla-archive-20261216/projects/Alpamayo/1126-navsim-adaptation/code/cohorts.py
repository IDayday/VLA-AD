"""Freeze one endpoint per independent log and include its predecessor for EC."""
import hashlib
import json
from pathlib import Path

TASK = Path(__file__).resolve().parents[1]
BASE = TASK.parent / '1121-first-baselines/work/navsim'
def key(value):
    return hashlib.sha256(('navsim-adapt-a/' + value).encode()).digest()

def make(split, limit):
    jobs = json.loads((BASE/'submission-r2.json').read_text())['jobs']
    cases = {}
    for job in jobs:
        if job['mode'] != 'score' or f'-1.5-{split.lower()}-' not in job['id']:
            continue
        for case in json.loads(Path(job['plan']).read_text())['cases']:
            cases.setdefault(case['log_name'], []).append(case)
    out = []
    for log in sorted(cases, key=key)[:limit]:
        ordered = sorted(cases[log],key=lambda c:c['frame_index'])
        target = min(range(len(ordered)),key=lambda i:key(ordered[i]['token']))
        if target:
            out.append(dict(ordered[target-1], endpoint=False))
        out.append(dict(ordered[target], endpoint=True))
    return out

if __name__ == '__main__':
    for name, split, count in [('dev','TUNE',32),('holdout','TEST',96)]:
        rows=make(split,count)
        (TASK/'work'/f'{name}.json').write_text(json.dumps(rows,indent=1))
    smoke=make('TUNE',2)
    (TASK/'work/smoke.json').write_text(json.dumps(smoke))
