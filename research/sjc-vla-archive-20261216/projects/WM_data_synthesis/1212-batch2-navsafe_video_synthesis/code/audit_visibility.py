"""Check independent training times and actor overlap for prepared episode candidates."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from geometry import save_json
from prepare_inputs import TASK, visible_exposures


def check(row):
    key = row['sample_id']
    kind = row['event']['kind']
    if len(row['actors']) == 1 and max(row.get('city_training_visibility',{}).values(),default=0) >= 2:
        return None
    projections = {}
    for cam in row['proposed_render_views']:
        path = TASK/'data/staged'/key/f'{cam}.json'
        if not path.is_file():
            return dict(sample_id=key, category=kind, reason='not_staged')
        projections[cam] = json.loads(path.read_text())['projection_xyxy']
    counts = visible_exposures(projections,max_overlap=.35 if kind=='C-4' else .60)
    if min(counts) < 2:
        return dict(sample_id=key,category=kind,reason='visibility',counts=counts.tolist())
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('selection',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    rows=json.loads(args.selection.read_text())
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        failures=[result for result in pool.map(check,rows) if result]
    save_json(args.output,dict(checked=len(rows),selection=str(args.selection.resolve()),
                               by_reason=Counter(item['reason'] for item in failures),
                               by_category=Counter(item['category'] for item in failures),failures=failures))
    print('VISIBILITY',len(rows),len(failures),flush=True)


if __name__=='__main__':
    main()
