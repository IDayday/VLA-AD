"""Archive Super's planning-time CoC and audit it against measured motion."""
import argparse
from collections import Counter
from contextlib import closing
import csv
import hashlib
import json
import math
from pathlib import Path
import pickle
import re
import sqlite3
import textwrap

import numpy as np
from scipy.spatial.transform import Rotation

from full_navtest import MANIFEST, MODEL, PRED, RUN, SEED, TOTAL, check_prediction, read, utc
from prepare import DB_ROOT, OFFSETS as DENSE_POSE_OFFSETS, local_trajectory, pose_from_nuplan, write_json

# Match an ego maneuver at the start of the explanation. The same words inside
# the reason often describe another vehicle and are excluded from maneuver checks.
ACTIONS = {
    'left': r'^(?:turn(?:ing)?|make a|take(?: a| the)?)\s+left\b',
    'right': r'^(?:turn(?:ing)?|make a|take(?: a| the)?)\s+right\b',
    'straight': r'^(?:continue|drive|proceed|go|keep going) straight\b',
    'stop': r'^(?:stop(?:ping)?\b|remain (?:stopped|stationary)\b|stay (?:stopped|stationary)\b)',
    'accelerate': r'^(?:accelerat(?:e|ing)|speed up|resume speed|increase (?:the )?speed)\b',
    'decelerate': r'^(?:decelerat(?:e|ing)|slow(?:ing)? down|reduce (?:the )?speed)\b',
}
CAUSE = re.compile(r'\b(?:because|due to|since|as |to (?:avoid|maintain|keep|follow|yield|allow|ensure|comply|give|stay|clear))\b')
NAV = ('left', 'straight', 'right', 'unknown')
OFFSETS = np.arange(9, dtype=np.int64) * 500_000
RAW_POSE_ROOTS = (DB_ROOT.with_name('test'), DB_ROOT, Path('/mnt/data/nuplan-full/mini_extra/unzip/data/cache/mini'))


def classify(text):
    cleaned = text.strip().lower().lstrip('*# ').removeprefix('ego vehicle ').removeprefix('ego ')
    return next((kind for kind, pattern in ACTIONS.items() if re.match(pattern, cleaned)), None)


def motion(plan, initial_speed):
    path = np.asarray(plan)
    yaw = float(path[-1, 2])
    x, y = path[-1, :2]
    direction = None
    if yaw > math.radians(20) and y >= 1:
        direction = 'left'
    elif yaw < -math.radians(20) and y <= -1:
        direction = 'right'
    elif abs(yaw) <= math.radians(10) and abs(y) <= 1.5 and x >= 3:
        direction = 'straight'
    speeds = np.linalg.norm(np.diff(np.vstack((np.zeros(2), path[:, :2])), axis=0), axis=1) * 2
    return {'direction': direction, 'terminal_speed': float(speeds[-1]), 'min_speed': float(speeds.min()),
            'change_from_initial': float(speeds[-1] - initial_speed)}


def compatibility(action, observed):
    if action is None or observed is None:
        return 'unresolved'
    if action in ('left', 'right', 'straight'):
        direction = observed['direction']
        if action == direction:
            return 'agree'
        if direction in ('left', 'right'):
            return 'conflict'
    elif action == 'stop':
        if observed['terminal_speed'] <= 0.5:
            return 'agree'
        if observed['terminal_speed'] >= 2 and observed['min_speed'] >= 1.5:
            return 'conflict'
    else:
        delta = observed['change_from_initial'] * (1 if action == 'accelerate' else -1)
        if delta >= 0.75:
            return 'agree'
        if delta <= -0.75:
            return 'conflict'
    return 'unresolved'


def recorded_future(frames, index):
    t0 = frames[index]['timestamp']
    end = index
    while end < min(len(frames) - 1, index + 10) and frames[end]['timestamp'] < t0 + OFFSETS[-1]:
        a, b = frames[end], frames[end + 1]
        if a['sample_next'] != b['token'] or not 400_000 < b['timestamp'] - a['timestamp'] < 600_000:
            return None
        end += 1
    window = frames[index:end + 1]
    if len(window) < 2 or window[-1]['timestamp'] < t0 + OFFSETS[-1]:
        return None
    stamps = np.array([f['timestamp'] for f in window], dtype=np.int64)
    xyz = np.array([f['ego2global_translation'] for f in window])
    quat = np.array([f['ego2global_rotation'] for f in window])
    pose = local_trajectory(stamps, xyz, quat, t0, offsets=OFFSETS)[1:]
    return local_xyyaw(pose)


def local_xyyaw(pose):
    local = Rotation.from_quat(pose[:, 3:]).as_matrix()
    return np.column_stack((pose[:, :2], np.arctan2(local[:, 1, 0], local[:, 0, 0])))


def raw_database_future(frame, log):
    for root in RAW_POSE_ROOTS:
        path = root / f'{log}.db'
        if path.is_file():
            with closing(sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True)) as database:
                pose = pose_from_nuplan(database, frame['token'], int(frame['timestamp']), frame['ego2global_translation'])
            if pose is not None:
                return local_xyyaw(pose[np.searchsorted(DENSE_POSE_OFFSETS, OFFSETS[1:])])
    return None


def export_audit(cases, box):
    scene_rows = []
    last = None
    base = PRED.parent
    target = box / 'planning-coc.jsonl'
    temp = target.with_suffix('.tmp')
    with temp.open('w') as stream:
        for case in sorted(cases, key=lambda item: (item['log_name'], item['frame_index'])):
            token = case['token']
            prediction_path = PRED / f'{token}.json'
            pred = read(prediction_path)
            check_prediction(pred, token)
            explanation = pred['cot']
            if not isinstance(explanation, str):
                raise ValueError(f'CoC is not text for {token}')
            stream.write(json.dumps({'token': token, 'seed': SEED, 'model': MODEL, 'session': case['session'],
                                     'log': case['log_name'], 'text': explanation,
                                     'prediction': str(prediction_path.relative_to(base))}, ensure_ascii=False) + '\n')
            if case['raw_path'] != last:
                with open(case['raw_path'], 'rb') as file:
                    frames = pickle.load(file)
                last = case['raw_path']
            i = case['frame_index']
            f = frames[i]
            if f['token'] != token:
                raise ValueError(f'Ground-truth timeline mismatch for {token}')
            ego_speed = float(np.linalg.norm(f['ego_dynamic_state'][:2]))
            future = recorded_future(frames, i)
            source = 'navsim_pose'
            if future is None:
                future = raw_database_future(f, case['log_name'])
                source = 'nuplan_pose' if future is not None else 'missing'
            real = motion(future, ego_speed) if future is not None else None
            predicted = motion(pred['plans'][0], ego_speed)
            action = classify(explanation)
            command = NAV[int(np.argmax(f['driving_command']))]
            scene_rows.append({'token': token, 'session': case['session'], 'log': case['log_name'],
                               'nav': command, 'words': len(explanation.split()), 'causal_phrase': bool(CAUSE.search(explanation.lower())),
                               'text_action': action or '', 'prediction_motion': compatibility(action, predicted),
                               'logged_motion': compatibility(action, real), 'logged_4s_available': real is not None,
                               'logged_pose_source': source,
                               'predicted_direction': predicted['direction'] or '', 'logged_direction': (real['direction'] or '') if real else '',
                               'observed_speed_m_s': ego_speed, 'predicted_end_speed_m_s': predicted['terminal_speed'],
                               'logged_end_speed_m_s': real['terminal_speed'] if real else ''})
    temp.replace(target)
    path = box / 'motion-audit.csv'
    temp = path.with_suffix('.tmp')
    with temp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scene_rows[0]))
        writer.writeheader()
        writer.writerows(scene_rows)
    temp.replace(path)
    write_json(box / 'missing-logged-4s.json', [{'token': row['token'], 'log': row['log'], 'session': row['session']}
               for row in scene_rows if not row['logged_4s_available']])
    return scene_rows


def choose_review(rows):
    # Select for coverage of diagnostic categories, not to estimate a population error rate.
    strata = {'conflict': [], 'agreement': [], 'unresolved': []}
    for record in rows:
        states = {record['prediction_motion'], record['logged_motion']}
        category = 'conflict' if 'conflict' in states else 'agreement' if 'agree' in states else 'unresolved'
        strata[category].append(record)
    selected = []
    for name, candidates in strata.items():
        candidates.sort(key=lambda row: hashlib.sha256(f"{SEED}:{row['token']}".encode()).digest())
        remaining = list(candidates)
        sessions = set()
        # First cover distinct drive sessions, then fill the quota from remaining scenes.
        for record in candidates:
            if record['session'] not in sessions and len(sessions) < 8:
                selected.append(record | {'stratum': name})
                remaining.remove(record)
                sessions.add(record['session'])
        selected.extend(record | {'stratum': name} for record in remaining[:8 - len(sessions)])
    return selected


def review_log_evidence(frames, index):
    t0 = frames[index]['timestamp']
    result = []
    for frame in frames[index - 3:index + 9]:
        if frame['timestamp'] > t0 + OFFSETS[-1] + 100_000:
            break
        annotations = frame['anns']
        actors = []
        fields = ('track_tokens', 'gt_names', 'gt_boxes', 'gt_velocity_3d')
        for token, name, box, velocity in zip(*(annotations[key] for key in fields), strict=True):
            distance = float(np.linalg.norm(box[:2]))
            if distance <= 50 and name in ('vehicle', 'pedestrian', 'bicycle'):
                speed = float(np.linalg.norm(velocity[:2]))
                actors.append({'track': token, 'class': str(name), 'box_xy_m': [round(float(x), 2) for x in box[:2]],
                               'speed_m_s': round(speed, 2) if math.isfinite(speed) else None})
        result.append({'seconds_from_t0': (frame['timestamp'] - t0) / 1e6,
                       'ego_speed_m_s': round(float(np.linalg.norm(frame['ego_dynamic_state'][:2])), 2),
                       'traffic_lights_raw': [[int(connector), bool(red)] for connector, red in frame['traffic_lights']],
                       'actors_50m': actors})
    return result


def render_review(box, cases, selection):
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    output = box / 'review-frames'
    output.mkdir(exist_ok=True)
    lookup = {case['token']: case for case in cases}
    body = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 22)
    small = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 15)
    bold = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 22)
    tiles = [('CAM_F0', -3, 'Front'), ('CAM_F0', -2, 'Front'), ('CAM_F0', -1, 'Front'),
             ('CAM_L0', 0, 'Front left'), ('CAM_F0', 0, 'Front'), ('CAM_R0', 0, 'Front right'),
             ('CAM_L2', 0, 'Rear left'), ('CAM_F0', 0, 'Front tele crop'), ('CAM_R2', 0, 'Rear right')]
    evidence = {}
    for index, selected in enumerate(selection, start=1):
        token = selected['token']
        case = lookup[token]
        with open(case['raw_path'], 'rb') as file:
            frames = pickle.load(file)
        i = case['frame_index']
        t0 = frames[i]['timestamp']
        prediction = read(PRED / f'{token}.json')
        image = Image.new('RGB', (1360, 1040), '#f3f5f7')
        draw = ImageDraw.Draw(image)
        draw.text((16, 12), f"{index:02d}  {token}  |  {selected['stratum']}  |  nav {selected['nav']}", font=bold, fill='#18272e')
        lines = textwrap.wrap(prediction['cot'], width=100)[:3]
        draw.multiline_text((16, 42), '\n'.join(lines), font=body, fill='#1e4550', spacing=3)
        draw.text((16, 120), f"Motion checks: predicted={selected['prediction_motion']} · logged={selected['logged_motion']}", font=small, fill='#4a616b')
        for j, (camera, offset, label) in enumerate(tiles):
            frame = frames[i + offset]
            x, y = (j % 3) * 452 + 6, (j // 3) * 295 + 145
            age = (frame['timestamp'] - t0) / 1e6
            draw.text((x, y), f'{label} · {age:+.2f}s', font=small, fill='#18272e')
            cam = frame['cams'][camera]
            try:
                with Image.open(Path(case['sensor_root']) / cam['data_path']) as raw:
                    rgb = raw.convert('RGB')
                if label == 'Front tele crop':
                    width, height = rgb.size
                    intrinsics = np.asarray(cam['cam_intrinsic'])
                    crop_w = round(2 * intrinsics[0, 0] * math.tan(math.radians(15)))
                    crop_h = round(crop_w * height / width)
                    left = max(0, min(width - crop_w, round(intrinsics[0, 2] - crop_w / 2)))
                    top = max(0, min(height - crop_h, round(intrinsics[1, 2] - crop_h / 2)))
                    rgb = rgb.crop((left, top, left + crop_w, top + crop_h))
                tile = ImageOps.contain(rgb, (444, 274), Image.Resampling.LANCZOS)
                image.paste(tile, (x + (444 - tile.width) // 2, y + 20))
            except OSError:
                draw.text((x + 10, y + 35), 'Camera image unavailable', font=body, fill='#834627')
        out = output / f'{index:02d}-{token}.jpg'
        image.save(out, quality=86)
        selected['frames'] = str(out.relative_to(box))
        evidence[token] = review_log_evidence(frames, i)
    write_json(box / 'review-log-evidence.json', evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', action='store_true', help='Inspect only a deterministic subset of predictions already on disk')
    parser.add_argument('--render-review', action='store_true')
    args = parser.parse_args()
    pilot = args.pilot
    if classify('Turn right at the intersection since the traffic light is green.') != 'right' or classify('Yield to the car turning left.') is not None:
        raise ValueError('Ego-maneuver extraction self-check failed')
    cases = read(MANIFEST)
    expected = {row['token'] for row in cases}
    existing = {path.stem for path in PRED.glob('*.json')}
    if not pilot and (existing != expected or len(expected) != TOTAL):
        raise ValueError('Full CoC archive requires all 12,146 NAVTEST predictions')
    if pilot:
        cases = sorted((c for c in cases if c['token'] in existing),
                       key=lambda item: hashlib.sha256(item['token'].encode()).digest())[:48]
    if not cases:
        raise ValueError('No NAVTEST predictions are available')
    box = RUN / ('annotation-quality-pilot' if pilot else 'annotation-quality')
    box.mkdir(exist_ok=True)
    rows = export_audit(cases, box)
    review = choose_review(rows)
    if args.render_review:
        preview = [row for category in ('conflict', 'agreement', 'unresolved')
                   for row in [item for item in review if item['stratum'] == category][:2]] if pilot else review
        render_review(box, cases, preview)
    write_json(box / 'visual-review-cohort.json', review)
    statuses = {axis: dict(Counter(row[axis] for row in rows)) for axis in ('prediction_motion', 'logged_motion')}
    type_counts = {kind: dict(Counter(row['prediction_motion'] for row in rows if row['text_action'] == kind)) for kind in ACTIONS}
    result = {'status': 'PILOT' if pilot else 'PASS', 'time': utc(), 'seed': SEED, 'scope': 'planning-time CoC',
              'total': len(rows), 'nonempty_text': sum(row['words'] > 0 for row in rows),
              'with_causal_phrase': sum(row['causal_phrase'] for row in rows),
              'with_recognized_action': sum(bool(row['text_action']) for row in rows),
              'logged_4s_available': sum(row['logged_4s_available'] for row in rows),
              'logged_pose_sources': dict(Counter(row['logged_pose_source'] for row in rows)), 'motion_checks': statuses,
              'prediction_motion_by_claim': type_counts, 'visual_audit': 'pending'}
    write_json(box / 'automatic.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
