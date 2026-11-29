"""Original TRAIN imagery/map pre-screen before acquiring large renderer archives.

This produces acquisition candidates only. Acquired asset validity, calibration,
dynamic coverage, all rendered images and teachers remain separate gates.
"""
import argparse
import collections
import hashlib
import json
import math
import pickle
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw
from c1_data_contract import ROOT, CAMERAS, train_session, file_ref
from check_signal_free_map_horizon import corridor, get_maps_api, get_pacifica_parameters


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--parts', type=int, nargs='+', required=True)
    p.add_argument('--per-session', type=int, default=6)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    assert 1 <= len(set(args.parts)) == len(args.parts) <= 8 and 1 <= args.per_session <= 20
    catalog_path = ROOT / 'operations/WORLDENGINE_DIRECT_PART_CATALOG.json'
    catalog = json.loads(catalog_path.read_text())
    official_path = ROOT / 'repos/navsim/navsim/planning/script/config/common/train_test_split/scene_filter/navtrain.yaml'
    official = set(yaml.safe_load(official_path.read_text())['tokens'])
    sources = [(part, r) for part in args.parts for r in catalog['parts'][str(part)]
               if r['phase'] == 'train']
    params = get_pacifica_parameters()
    radius = math.hypot(max(params.front_length, params.rear_length), params.width / 2) + 1.
    logs, maps, records = {}, {}, []
    for part, row in sources:
        sid = row['scene_id']
        log, token = sid.rsplit('-', 1)
        record = {'scene_id': sid, 'archive_part_inferred': part, 'parent_session': row['session'],
                  'source_train_token': token, 'map_name': row['city'], 'eligible_for_rendering': False}
        assert train_session(row['session'])
        if token not in official:
            record['reason'] = 'not_official_navtrain_token'; records.append(record); continue
        path = Path('/mnt/navsim/trainval_navsim_logs/trainval') / (log + '.pkl')
        if not path.is_file():
            record['reason'] = 'source_log_unavailable'; records.append(record); continue
        if log not in logs:
            raw = pickle.load(path.open('rb'))
            logs[log] = (raw, {f['token']: i for i, f in enumerate(raw)}, file_ref(path))
        raw, indices, log_ref = logs[log]
        if token not in indices or not (3 <= indices[token] < len(raw) - 8):
            record['reason'] = 'incomplete_four_history_eight_future'; records.append(record); continue
        current = indices[token]
        frames = raw[current-3:current+9]
        assert frames[3]['token'] == token and len(frames) == 12
        times = np.asarray([f['timestamp'] for f in frames], dtype=np.int64)
        error = int(np.abs(times - (times[3] + np.arange(-3, 9) * 500000)).max())
        record.update(source_log=log_ref, source_current_index=current, timestamp_grid_max_error_us=error,
                      official_navtrain_membership=True, research_split='train')
        if error > 50000:
            record['reason'] = 'irregular_timestamp_grid'; records.append(record); continue
        images = [{'history': h, 'camera': cam,
                   'path': str(Path('/mnt/navsim/trainval_sensor_blobs/trainval') / frames[h]['cams'][cam]['data_path'])}
                  for h in range(4) for cam in CAMERAS]
        if not all(Path(x['path']).is_file() for x in images):
            record['reason'] = 'incomplete_original_images'; records.append(record); continue
        name = frames[3]['map_location']
        assert name == row['city']
        if name not in maps:
            maps[name] = get_maps_api('/mnt/navsim/maps', 'nuplan-maps-v1.0', name)
        xy = [f['ego2global_translation'][:2] for f in frames]
        checks = {'current_through_future': corridor(maps[name], xy[3:], radius),
                  'history_through_future': corridor(maps[name], xy, radius)}
        record.update(source_map_checks=checks, original_history_images=images,
                      source_map_passed=all(c['passed'] for c in checks.values()))
        record['reason'] = 'original_visual_triage_pending' if record['source_map_passed'] else 'source_map_control_intersection'
        records.append(record)
    groups = collections.defaultdict(list)
    for r in records:
        if r.get('source_map_passed'):
            groups[r['parent_session']].append(r)
    selected = []
    for session in sorted(groups):
        ordered = sorted(groups[session], key=lambda r: hashlib.sha256(('preacquisition-v1:' + r['scene_id']).encode()).hexdigest())
        selected.extend(ordered[:args.per_session])
    args.output.mkdir(parents=True, exist_ok=False)
    for i, r in enumerate(selected):
        r['triage_index'] = i
    width, height, label = 480, 270, 24
    for begin in range(0, len(selected), 6):
        group = selected[begin:begin+6]
        sheet = Image.new('RGB', (4 * width, len(group) * (height + label)), 'white')
        draw = ImageDraw.Draw(sheet)
        for j, r in enumerate(group):
            images = [x for x in r['original_history_images'] if x['history'] == 3]
            for k, item in enumerate(images):
                top = j * (height + label)
                draw.text((k*width+3, top+4), f"{r['triage_index']:02d} p{r['archive_part_inferred']} {r['source_train_token']} {item['camera']}", fill='black')
                with Image.open(item['path']) as im:
                    sheet.paste(im.convert('RGB').resize((width, height), Image.Resampling.LANCZOS), (k*width, top+label))
        sheet.save(args.output / f'page_{begin//6:03d}.jpg', quality=95)
    report = {'scope': 'Acquisition triage only; no asset, renderer or sample acceptance. Map and visible-source selection precedes learner outputs.',
        'source_catalog': file_ref(catalog_path), 'official_train_filter': file_ref(official_path),
        'archive_mapping': 'Inferred from sorted config catalog; actual tar inventory must later verify membership',
        'selection': 'First per-session SHA256(preacquisition-v1:scene_id) among complete TRAIN raw windows passing source map corridors',
        'parts': args.parts, 'per_session': args.per_session, 'source_map_radius_m': radius,
        'records': records, 'selected_for_visual_triage': selected, 'test_data_used': False,
        'learner_outputs_used': False, 'teacher_outcomes_used': False, 'gpu_hours': 0}
    (args.output/'index.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({'source_candidates': len(records), 'source_map_passed': sum(r.get('source_map_passed', False) for r in records),
                      'selected': len(selected), 'sessions': len(groups), 'output': str(args.output)}))


if __name__ == '__main__':
    main()
