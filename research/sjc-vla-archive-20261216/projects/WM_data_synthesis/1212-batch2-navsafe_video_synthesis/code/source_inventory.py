"""Index independent nuPlan TRAIN windows and their recorded event context."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
import json
from pathlib import Path

import numpy as np

from geometry import NAV, VIEWS, load_log, read_db, save_json, session, split_provenance
from raw_sources import source_paths


TASK = Path(__file__).resolve().parents[1]
OBS_US = 7_000_000
LABEL_US = 6_400_000


def log_context(job):
    log, db_path, entries, include_raw, interleaved = job
    with read_db(db_path) as db:
        ranges = {camera: (min_time, max_time) for camera, min_time, max_time in db.execute(
            'SELECT c.channel, MIN(i.timestamp), MAX(i.timestamp) FROM image i '
            'JOIN camera c ON i.camera_token=c.token GROUP BY c.channel') if camera in VIEWS}
        tags = defaultdict(list)
        for timestamp, tag in db.execute('SELECT l.timestamp,s.type FROM scenario_tag s '
                                         'JOIN lidar_pc l ON l.token=s.lidar_pc_token'):
            tags[timestamp].append(tag)
    if set(ranges) != set(VIEWS):
        return []
    first_exposure = max(value[0] for value in ranges.values())
    last_exposure = min(value[1] for value in ranges.values())
    tag_times = np.asarray(sorted(tags), dtype=np.int64)
    frames = load_log(log)
    times = np.asarray([frame['timestamp'] for frame in frames], dtype=np.int64)
    train_indices = {i: (token, 'navsim_train') for token, i in entries}
    source = {} if interleaved else dict(train_indices)
    if include_raw:
        for i in range(5 if interleaved else 4, len(frames)-14, 2):
            if i not in train_indices:
                source[i] = (frames[i]['token'], 'nuplan_train_raw')
    rows = []
    for i, (token, origin) in sorted(source.items()):
        frame = frames[i]
        t0 = int(times[i])
        if (frame['token'] != token or i < 3 or t0 - OBS_US < first_exposure or t0 > last_exposure
                or t0 + LABEL_US > times[-1] or np.diff(times[i-3:i+15]).max() > 575_000):
            continue
        left, right = np.searchsorted(tag_times, [t0-1_250_000, t0+2_250_000])
        current_tags = set(chain.from_iterable(tags[t] for t in tag_times[left:right]))
        boxes = frame['anns']['gt_boxes']
        distance = np.linalg.norm(boxes[:, :2], axis=1)
        nearby = Counter(frame['anns']['gt_names'][distance<35].tolist())
        end = int(np.searchsorted(times, t0+LABEL_US))
        future = np.asarray([x['ego2global_translation'][:2] for x in frames[i:end+1]])
        distance_6s = float(np.linalg.norm(np.diff(future, axis=0), axis=1).sum())
        rows.append(dict(token=token, log=log, index=i, session=session(log), map=frame['map_location'], origin=origin,
            t0_us=t0, start_us=t0-OBS_US, end_us=t0+LABEL_US, speed=float(frame['ego_dynamic_state'][0]),
            command=int(np.argmax(frame['driving_command'])), progress_m=distance_6s,
            nearby=dict(nearby), tags=sorted(current_tags), signal_states=len(frame['traffic_lights'])))
    return rows


def disjoint_capacity(rows):
    previous = {}
    selected = Counter()
    for row in sorted(rows, key=lambda r: (r['end_us'], r['token'])):
        if row['start_us'] >= previous.get(row['session'], 0):
            previous[row['session']] = row['end_us']
            selected[row['map']] += 1
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--include-raw', action='store_true')
    parser.add_argument('--boston-supplement', action='store_true',
                        help='index only the additional camera-paired logs recovered from the Boston TRAIN archive')
    parser.add_argument('--interleaved-raw', action='store_true',
                        help='index alternative half-second decision points for targeting hard categories')
    args = parser.parse_args()
    train, banned = split_provenance()
    batch1 = TASK.parent / '1211-batch1-edge_six_view_synthesis/inputs/scenes.json'
    banned['BATCH1'] = {session(row['log']) for row in json.loads(batch1.read_text())}
    forbidden = set().union(*banned.values())
    databases, cameras = source_paths(recovered=args.boston_supplement)
    if args.boston_supplement:
        expansion = json.loads((TASK/'records/boston-source-expansion.json').read_text())
        databases = {entry['log']:databases[entry['log']] for entry in expansion['logs']}
        args.include_raw = True
    args.include_raw |= args.interleaved_raw
    source = defaultdict(list)
    for token, log, i in train:
        if session(log) not in forbidden and log in databases and log in cameras:
            source[log].append((token, i))
    if args.include_raw:
        pkl = {p.stem for p in (NAV/'trainval_navsim_logs/trainval').glob('*.pkl')}
        for log in pkl & databases.keys() & cameras.keys():
            if session(log) not in forbidden:
                source.setdefault(log, [])
    jobs = [(log, databases[log], entries, args.include_raw, args.interleaved_raw)
            for log, entries in sorted(source.items())]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = []
        for i, batch in enumerate(pool.map(log_context, jobs, chunksize=3), 1):
            rows.extend(batch)
            if i % 100 == 0:
                print(f'{i}/{len(jobs)} logs, {len(rows)} windows', flush=True)
    assert all(row['session'] not in forbidden for row in rows)
    assert len({r['token'] for r in rows}) == len(rows)
    suffix = '-boston' if args.boston_supplement else ''
    if args.interleaved_raw:
        suffix += '-interleaved'
    target = TASK / f'inputs/source-windows{suffix}.jsonl'
    pending = target.with_suffix('.tmp')
    with pending.open('w') as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
    pending.replace(target)
    summary = dict(status='PASS', train_tokens=len(train), available_logs=len(jobs), windows=len(rows),
                   by_origin=dict(Counter(r['origin'] for r in rows)),
                   by_city=dict(Counter(r['map'] for r in rows)), disjoint_headroom_by_city=disjoint_capacity(rows),
                   forbidden_sessions={k:sorted(v) for k,v in sorted(banned.items())},
                   output=str(target))
    save_json(TASK/f'records/source-inventory{suffix}.json', summary)
    print('SOURCE', {k:v for k,v in summary.items() if k!='forbidden_sessions'}, flush=True)


if __name__ == '__main__':
    main()
