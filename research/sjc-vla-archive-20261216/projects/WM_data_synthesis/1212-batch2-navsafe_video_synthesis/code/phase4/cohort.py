"""Read-only phase 3 inputs, frozen split and shared receipt I/O."""
from pathlib import Path
import hashlib
import json
import os
import sys
from collections import Counter

TASK = Path(__file__).resolve().parents[2]
WORK = TASK / 'work/phase4'
REC = TASK / 'records/phase4'
AUDIT = TASK / 'records/phase3/video-audit'
TIMES = (44, 48, 52, 56)


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + '.tmp')
    with pending.open('w') as f:
        if path.suffix == '.jsonl':
            for row in data:
                f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        else:
            json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
    pending.replace(path)


def progress(n, total, phase):
    if 'COMPUTE_POOL_RUN_DIR' in os.environ:
        sys.path.insert(0, '/mnt/workspace/compute-pool')
        from poollib.monitor import progress as report
        report(n, total, phase)
        sys.path.pop(0)
    print(phase, n, total, flush=True)


def stable(row):
    return hashlib.sha256(('20261122:p4:' + row['sample_id']).encode()).hexdigest()


def freeze():
    prior = read(AUDIT/'summary.json')
    for file, sha in prior['sha256'].items():
        assert digest(AUDIT/file) == sha
    population = lines(AUDIT/'population.jsonl')
    calibration = {r['sample_id'] for r in read(AUDIT/'observations.json')}
    riders = {r['sample_id'] for r in read(AUDIT/'rider-observations.json')}
    root = TASK / prior['source'] / 'quality'
    eligible = set()
    labels = {}
    for shard in ('shard-00', 'shard-01'):
        folder = root/shard
        loader = read(folder/'loader.json')
        assert loader['status']=='PASS'
        eligible.update(loader['ids'])
        for r in read(folder/'labels.json'):
            assert r['sample_id'] not in labels
            labels[r['sample_id']] = r
    assert len(eligible)==4066 and len(labels)==len(population)==4074
    assert eligible == {r['sample_id'] for r in population if not r['rejected']}
    seen = {labels[k]['session'] for k in calibration | riders}
    blind = []
    for status, count in [('NO_ALERT',8),('REVIEW',4),('HOLD',4)]:
        for row in sorted(population,key=stable):
            key = row['sample_id']
            if row['status']!=status or key not in eligible or labels[key]['session'] in seen:
                continue
            seen.add(labels[key]['session'])
            blind.append(key)
            count -= 1
            if count == 0:
                break
        assert count == 0
    rows = []
    for r in population:
        key = r['sample_id']
        if key not in eligible:
            continue
        split = 'main'
        if key in calibration:
            split = 'calibration'
        elif key in riders:
            split = 'direction'
        elif key in blind:
            split = 'blind'
        rec = labels[key]
        rows.append(dict(r, split=split, session=rec['session'],
                         exposure=[a.get('appearance_action','') for a in rec['actors']]))
    rows.sort(key=lambda r: (r['split']=='main',stable(r)))
    path = WORK/'cohort.jsonl'
    if path.exists() and lines(path)!=rows:
        raise RuntimeError('Cohort drift')
    save(path, rows)
    save(REC/'freeze.json', dict(source=prior['source'],sha256=digest(path), n=len(rows),
         splits=Counter(r['split'] for r in rows), blind_order=sorted(blind,key=lambda k:hashlib.sha256(k.encode()).hexdigest()),
         audit_sha256=digest(AUDIT/'summary.json'), excluded=[r['sample_id'] for r in population if r['rejected']]))
    print(read(REC/'freeze.json')['splits'])


if __name__=='__main__':
    freeze()
