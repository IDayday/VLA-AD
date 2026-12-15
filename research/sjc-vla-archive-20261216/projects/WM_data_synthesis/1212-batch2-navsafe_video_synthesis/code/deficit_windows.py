"""Index road context once per log and order independent deficit probes by fit."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from geometry import load_log, save_json
from source_spacing import BACKFILL_GAP_US, SAME_CATEGORY_GAP_US
from templates import host_matches


def nearest(times, timestamp):
    i = bisect_left(times, timestamp)
    return min((abs(timestamp - t) for t in times[max(0, i-1):i+1]), default=10**12)


def describe(job):
    log, rows = job
    frames = load_log(log)
    quats = np.asarray([frame['ego2global_rotation'] for frame in frames])
    w, x, y, z = quats.T
    yaw = np.unwrap(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
    results = []
    for row in rows:
        i = row['index']
        frame = frames[i]
        if frame['token'] != row['token'] or int(frame['timestamp']) != row['t0_us']:
            raise ValueError(f'Source changed for {log} at {i}')
        boxes = frame['anns']['gt_boxes']
        in_path = (boxes[:, 0] > 4) & (boxes[:, 0] < 32) & (np.abs(boxes[:, 1]) < 2.2)
        followers = (boxes[:, 0] > -15) & (boxes[:, 0] < 0) & (np.abs(boxes[:, 1]) < 1.8)
        traffic = frame['anns']['gt_names'] == 'vehicle'
        results.append((row, abs(yaw[i+13] - yaw[i]), bool(frame.get('roadblock_ids')),
                        bool(np.any(traffic & in_path)), bool(np.any(traffic & followers)),
                        any(red for _, red in frame['traffic_lights'])))
    return results


def priority(item, category):
    row, turn, has_route, lead, follower, red = item
    tags = ' '.join(row['tags'])
    junction = 'intersection' in tags or 'turn' in tags or 'cross' in tags
    slow = abs(row['speed'] - 4.5)
    preference = 2 * follower + 1.5 * lead + .08 * row['nearby'].get('vehicle', 0) + .18 * slow
    preference += 2 * (not has_route)
    if category == 'V-8':
        if turn < .49:
            return None
        preference -= 1.5 * (turn > .9)
    elif category == 'V-1':
        if not red and 'stop_sign' not in tags:
            return None
        preference -= 2 * ('stop_sign' in tags)
    elif category in ('C-5', 'V-2', 'C-2'):
        preference -= 2 * junction + (turn > .35)
        if category == 'V-2':
            preference -= 2 * ('unprotected' in tags or 'stop_sign' in tags or 'all_way_stop' in tags)
    elif category == 'C-9':
        if turn < .12:
            return None
        preference -= 2 * (.18 < turn < .85)
    elif category in ('C-8', 'C-7', 'C-4', 'C-6', 'C-10', 'V-11', 'V-10', 'I-2'):
        preference += 2 * (turn > .4) + junction
        if category == 'C-8':
            preference -= 2 * ('park' in tags or 'pickup_dropoff' in tags)
    return round(preference, 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('selection', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--source', type=Path, action='append', required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    by_log = defaultdict(list)
    reserved = defaultdict(list)
    same = defaultdict(list)
    counts = Counter()
    for case in json.loads(args.selection.read_text()):
        code = case['event']['kind']
        counts[code] += 1
        reserved[case['session']].append(case['t0_us'])
        same[case['session'], code].append(case['t0_us'])
    for series in [*reserved.values(), *same.values()]:
        series.sort()
    rejected = Path('records/rejected-source-tokens.txt')
    seen = set(rejected.read_text().split()) if rejected.exists() else set()
    for source in args.source:
        for line in source.open():
            row = json.loads(line)
            if row['token'] in seen or not (.15 < row['speed'] < 12 and row['progress_m'] >= 10.5):
                continue
            seen.add(row['token'])
            if nearest(reserved[row['session']], row['t0_us']) >= BACKFILL_GAP_US:
                by_log[row['log']].append(row)
    print(f'Indexing {len(by_log)} logs, {sum(map(len,by_log.values()))} unreserved decisions', flush=True)
    pending = {k: [] for k,v in counts.items() if v < 300}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n, batch in enumerate(pool.map(describe, sorted(by_log.items()), chunksize=3), 1):
            for item in batch:
                row = item[0]
                for code, choices in pending.items():
                    if not host_matches(row, code) or nearest(same[row['session'], code], row['t0_us']) < SAME_CATEGORY_GAP_US:
                        continue
                    score = priority(item, code)
                    if score is not None:
                        choices.append((score, row))
            if n % 100 == 0:
                print(f'Context {n}/{len(by_log)}', flush=True)
    summary = {}
    for code, choices in pending.items():
        # The scanner groups each priority band by log to share its raw pickle.
        choices.sort(key=lambda x:(x[0], x[1]['token']))
        name = args.output / f'{code}.jsonl'
        temp = name.with_suffix('.tmp')
        with temp.open('w') as output:
            for _, row in choices:
                output.write(json.dumps(row, separators=(',', ':')) + '\n')
        temp.replace(name)
        summary[code] = dict(windows=len(choices), missing=300-counts[code])
    save_json(args.output/'summary.json', summary)
    print(summary, flush=True)


if __name__ == '__main__':
    main()
