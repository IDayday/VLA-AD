"""Validate and prepare lossless Edge observation locators for the frozen NavHard split."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import pickle

from extract import ORIGINAL, RUNTIME, digest, read, save


ALPA_CASES = '/mnt/workspace/Alpamayo/1127-batch4-edge-navsim-posttraining/selection/early_test/index'
RECOG_CASES = '/mnt/workspace/ReCogDrive/1102-navsim_v2_epdms_evaluation/resources/NAVHARD_CASES.json'
CAMERAS = ('CAM_F0', 'CAM_L0', 'CAM_R0', 'CAM_L1', 'CAM_R1', 'CAM_L2', 'CAM_R2')
OBS_FIELDS = {'data_path', 'cam_intrinsic', 'sensor2lidar_rotation', 'distortion'}


def resolve_log(job):
    path, rows = job
    with open(path, 'rb') as source:
        frames = pickle.load(source)
    by_token = {row['token']: index for index, row in enumerate(frames)}
    for row in rows:
        i = by_token[row['token']]
        if row['frame_index'] not in (-1, i) or i < 3:
            raise ValueError(f"Invalid official NavHard frame index: {row['token']}")
        history = frames[i - 3:i + 1]
        if [f['token'] for f in history] != row['history_frame_tokens']:
            raise ValueError(f"Invalid official NavHard history: {row['token']}")
        if any(int(b['timestamp']) <= int(a['timestamp']) for a, b in zip(history, history[1:])):
            raise ValueError(f"Unordered physical NavHard frames: {row['token']}")
        if any(OBS_FIELDS - frame['cams'].get(camera, {}).keys() for frame in history for camera in CAMERAS):
            raise ValueError(f"Missing Edge view or calibration: {row['token']}")
        row['frame_index'] = i
    return rows


def main():
    from pathlib import Path

    official_path = Path(RECOG_CASES)
    existing_path = Path(ALPA_CASES) / 'navhard-cases.json'
    mapping_path = Path(ALPA_CASES) / 'navhard-pairs.json'
    official = read(official_path)
    existing = {r['token']: r for r in read(existing_path)}
    mapping = read(mapping_path)
    member_ids = [t for start, end, pairs in mapping for t in (start, end, *(t for p in pairs for t in p))]
    if mapping != official['mapping'] or len(mapping) != 225 or len(member_ids) != 5912 or set(member_ids) != existing.keys():
        raise ValueError('NavHard group membership differs across frozen sources')
    index_dir = ORIGINAL / 'NAVHARD'
    source_plan = index_dir / 'plan.json'
    ordered = read(source_plan)
    rows_by_log = defaultdict(list)
    tokens, indices = set(), set()
    for chunk in ordered['chunks']:
        path = index_dir / f"{chunk['name']}.json"
        if digest(path) != chunk['sha256']:
            raise ValueError(f'Changed NavHard input manifest: {path}')
        for row in read(path):
            token = row['token']
            old = existing[token]
            if token in tokens or row['index'] in indices:
                raise ValueError(f'Duplicate NavHard token or index: {token}')
            fields = ('raw_path', 'sensor_root', 'history_frame_tokens')
            if any(old[k] != row[k] for k in fields) or (old['frame_index'] != row['frame_index'] and not old['synthetic']):
                raise ValueError(f'NavHard observation sources differ: {token}')
            tokens.add(token)
            indices.add(row['index'])
            locator = {k: old[k] for k in (*fields, 'token', 'frame_index', 'synthetic')}
            rows_by_log[locator['raw_path']].append(dict(locator, index=row['index']))
    if tokens != existing.keys():
        raise ValueError('Incomplete official NavHard input')
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = sorted((row for result in pool.map(resolve_log, rows_by_log.items()) for row in result),
                      key=lambda row: row['index'])
    widths = dict(Counter(len(r['token']) for r in rows))
    if widths != {16: 450, 17: 5462} or len({r['token'][:16] for r in rows}) != len(rows):
        raise ValueError('Unexpected 16- or 17-character NavHard identity counts')
    out = RUNTIME / 'navhard-observation-index'
    out.mkdir(parents=True, exist_ok=True)
    save(out / 'locators.json', rows)
    save(out / 'complete.json', dict(status='accepted', count=len(rows), key_width=17, key_lengths=widths,
                groups=len(mapping), synthetic=sum(r['synthetic'] for r in rows), files={str(p): digest(p)
                for p in (official_path, existing_path, mapping_path, source_plan, out / 'locators.json')}))
    print(f'{len(rows)} lossless observations with {len(rows_by_log)} metadata sources: {out}')


if __name__ == '__main__':
    main()
