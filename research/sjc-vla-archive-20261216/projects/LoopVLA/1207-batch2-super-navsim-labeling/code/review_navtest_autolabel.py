"""Select a reproducible audit and render the corresponding camera and trajectory evidence."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
from pathlib import Path
import pickle

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.spatial.transform import Rotation

from full_navtest import PRED, check_prediction, read, utc
from navtest_autolabel import INPUT, PERFORMANCE, MOTION, ROOT
from navtest_coc_quality import review_log_evidence
from prepare import OFFSETS, write_json

FRAMES = ROOT / 'review-frames'
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'


@lru_cache(maxsize=3)
def load_frames(path):
    with open(path, 'rb') as stream:
        return pickle.load(stream)


def order(row):
    return hashlib.sha256(f"navtest-official-autolabel-audit-v1:{row['token']}".encode()).digest()


def stress_tags(row):
    frame = load_frames(row['raw_path'])[row['frame_index']]
    boxes = np.asarray(frame['anns']['gt_boxes'])
    names = np.asarray(frame['anns']['gt_names'])
    tags = set(row['metric_flags'])
    if len(boxes):
        near = (boxes[:, 0] > -8) & (boxes[:, 0] < 38) & (np.abs(boxes[:, 1]) < 14)
        for name in ('pedestrian', 'bicycle'):
            if np.any(near & (names == name)):
                tags.add(f'near_{name}')
        if (near & (names == 'vehicle')).sum() >= 4:
            tags.add('dense_vehicles')
    if any(bool(is_red) for _, is_red in frame['traffic_lights']):
        tags.add('red_lane_connector')
    return tags


def select(rows):
    buckets = defaultdict(list)
    for row in sorted(rows, key=order):
        buckets[row['performance'], row['motion']].append(row)
    picked, seen, logs = [], set(), set()

    def add(row, purpose):
        picked.append(row | {'audit_purpose': purpose})
        seen.add(row['token'])
        logs.add(row['log_name'])

    for _ in range(4):
        for performance in PERFORMANCE:
            for motion in MOTION:
                choices = [r for r in buckets[performance, motion] if r['token'] not in seen]
                if choices:
                    add(min(choices, key=lambda r: r['log_name'] in logs), 'stratified')

    challenges = ('near_pedestrian', 'near_bicycle', 'red_lane_connector', 'dense_vehicles',
                  'no_at_fault_collisions', 'drivable_area_compliance', 'driving_direction_compliance',
                  'traffic_light_compliance', 'time_to_collision_within_bound')
    candidates = defaultdict(list)
    for row in sorted((r for r in rows if r['token'] not in seen), key=lambda r: (r['log_name'], order(r))):
        for tag in stress_tags(row):
            candidates[tag].append(row)
    for challenge in (*challenges, 'near_pedestrian', 'near_bicycle', 'dense_vehicles'):
        choices = [r for r in candidates[challenge] if r['token'] not in seen]
        if choices:
            add(min(choices, key=lambda r: (r['log_name'] in logs, order(r))), challenge)
    return [row | {'audit_id': i} for i, row in enumerate(picked, start=1)]


def draw_plot(truth, plan, actors):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(13.9, 3.2), dpi=100, layout='constrained', facecolor='#fcfcfd')
    canvas = FigureCanvasAgg(fig)
    xy, speed = fig.subplots(1, 2)
    actual = np.vstack((np.zeros(2), truth[:, :2]))
    candidate = np.vstack((np.zeros(2), plan[:, :2]))
    real_t = np.arange(65) / 10
    pred_t = np.arange(9) / 2
    measured = np.linalg.norm(np.diff(actual, axis=0), axis=1) * 10
    predicted = np.linalg.norm(np.diff(candidate, axis=0), axis=1) * 2
    label = 'Recorded (6.4 s)'
    old = 'Super plan (4 s)'
    xy.plot(*actual.T, c='#0b69aa', linewidth=2, label=label)
    xy.scatter(*actual[10::10].T, c='#0b69aa', s=18)
    xy.plot(*candidate.T, c='#cc5828', linestyle='--', marker='o', markersize=3, label=old)
    xy.scatter([0], [0], marker='>', c='#18252b', s=55, zorder=3)
    near = [obj for obj in actors if -6 <= obj['box_xy_m'][0] <= max(16, actual[:, 0].max(), candidate[:, 0].max()) + 5
            and abs(obj['box_xy_m'][1]) <= max(5, np.abs(actual[:, 1]).max(), np.abs(candidate[:, 1]).max()) + 2]
    for kind, marker, color in (('vehicle', 's', '#adb8c1'), ('pedestrian', '^', '#825ba1'), ('bicycle', 'd', '#497d4d')):
        boxes = [obj['box_xy_m'] for obj in near if obj['class'] == kind]
        if boxes:
            xy.scatter(*np.asarray(boxes).T, marker=marker, c=color, s=24, label=kind + ' at t0')
    xy.set_aspect('equal', adjustable='datalim')
    xy.set(xlabel='Forward from ego (m)', ylabel='Left of ego (m)', title='Top-down trajectory and detected actors')
    xy.legend(fontsize=7, loc='upper right', ncols=2)
    speed.plot(real_t[1:], measured, c='#0b69aa', linewidth=2, label=label)
    speed.plot(pred_t[1:], predicted, c='#cc5828', linestyle='--', marker='o', markersize=3, label=old)
    speed.set(xlabel='Time after t0 (s)', ylabel='Speed (m/s)', title='Finite-difference speed')
    speed.set_xlim(0, 6.4)
    speed.set_ylim(bottom=0)
    speed.yaxis.set_major_locator(MaxNLocator(6))
    speed.legend(fontsize=8)
    for ax in (xy, speed):
        ax.grid(alpha=.22)
    canvas.draw()
    return Image.fromarray(np.asarray(canvas.buffer_rgba())).convert('RGB'), measured, predicted


def render(row):
    token = row['token']
    frames = load_frames(row['raw_path'])
    i = row['frame_index']
    t0 = frames[i]['timestamp']
    if frames[i]['token'] != token:
        raise ValueError(f'Wrong scene {token}')
    raw = read(PRED / f'{token}.json')
    check_prediction(raw, token)
    with (INPUT / f"{row['log_name']}.pkl").open('rb') as stream:
        observations, trajectories = pickle.load(stream)
    truth = trajectories[i][16:]
    if len(truth) != 64 or not np.isfinite(truth).all():
        raise ValueError(f'Invalid measured trajectory for {token}')
    history = [int(frames[j]['timestamp']) for j in range(i - 3, i + 1)]
    plan = np.asarray(raw['plans'][0])
    logs = review_log_evidence(frames, i)
    actors = min(logs, key=lambda frame: abs(frame['seconds_from_t0']))['actors_50m']
    plot, real_speed, pred_speed = draw_plot(truth, plan, actors)
    stamped = np.asarray([x['timestamp'] for x in frames])
    future = [int(np.argmin(np.abs(stamped - t0 - int(seconds * 1e6)))) for seconds in (2, 4, 6)]
    slots = [('CAM_F0', i - 3, 'Front history'), ('CAM_F0', i - 2, 'Front history'),
             ('CAM_F0', i - 1, 'Front history'), ('CAM_F0', i, 'Front anchor'),
             ('CAM_L0', i, 'Front left'), ('CAM_R0', i, 'Front right'),
             ('CAM_L2', i, 'Rear left'), ('CAM_R2', i, 'Rear right'),
             ('CAM_F0', i, 'Front tele crop')]
    slots.extend(('CAM_F0', j if abs(stamped[j] - t0 - seconds * 1e6) <= 275_000 else None,
                  'Front witness (audit only)') for seconds, j in zip((2, 4, 6), future, strict=True))
    output = Image.new('RGB', (1406, 1018), '#f5f7f8')
    draw = ImageDraw.Draw(output)
    font = ImageFont.truetype(FONT, 15)
    header = ImageFont.truetype(FONT, 21)
    draw.text((10, 7), f"{row['audit_id']:02d}     {token}", font=header, fill='#223440')
    images = []
    for pos, (camera, index, label) in enumerate(slots):
        x, y = (pos % 4) * 350 + 5, (pos // 4) * 215 + 39
        stamp = (frames[index]['timestamp'] - t0) / 1e6 if index is not None else None
        age = f'{stamp:+.2f}s' if stamp is not None else 'unavailable'
        draw.text((x + 3, y), f'{label}  {age}', font=font, fill='#223440')
        if index is None:
            continue
        frame = frames[index]
        path = Path(row['sensor_root']) / frame['cams'][camera]['data_path']
        try:
            with Image.open(path) as raw_image:
                image = raw_image.convert('RGB')
        except OSError:
            continue
        if label == 'Front tele crop':
            _, fx, cx, cy, _ = observations[i]
            w, h = image.size
            cw = round(2 * fx * np.tan(np.deg2rad(15)))
            ch = round(cw * h / w)
            left = max(0, min(w - cw, round(cx - cw / 2)))
            top = max(0, min(h - ch, round(cy - ch / 2)))
            image = image.crop((left, top, left + cw, top + ch))
        tile = ImageOps.contain(image, (344, 189), Image.Resampling.LANCZOS)
        output.paste(tile, (x + (344 - tile.width) // 2, y + 20))
        images.append({'camera': camera, 'seconds_from_t0': stamp, 'path': str(path), 'role': label})
    output.paste(plot, (8, 691))
    path = FRAMES / f"{row['audit_id']:02d}-{token}.jpg"
    output.save(path, quality=88)
    ego_yaw = Rotation.from_quat(truth[:, 3:]).as_euler('xyz', degrees=True)[:, 2]
    stats = {'true_speed_0_m_s': float(np.linalg.norm(frames[i]['ego_dynamic_state'][:2])),
             'true_speed_at_1_2_3_4_5_6_6p4_m_s': np.round(real_speed[[9,19,29,39,49,59,63]], 2).tolist(),
             'plan_speed_at_1_2_3_4_m_s': np.round(pred_speed[[1,3,5,7]], 2).tolist(),
             'true_heading_at_2_4_6p4_deg': np.round(ego_yaw[[19,39,63]], 1).tolist(),
             'true_4s_xy_m': np.round(truth[39, :2], 1).tolist(), 'true_6p4s_xy_m': np.round(truth[-1,:2], 1).tolist(),
             'plan_4s_xy_m': np.round(plan[-1, :2], 1).tolist()}
    return row | {'image': str(path.relative_to(ROOT)), 'camera_sources': images, 'source_history_us': history,
                  'motion_stats': stats, 'actor_log': logs, 'recorded_future_timestamps_us': OFFSETS[16:].tolist(),
                  'recorded_future_xy_m': truth[:, :2].tolist(), 'planned_4s_xyyaw': plan.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--early', action='store_true')
    parser.add_argument('--full', action='store_true')
    args = parser.parse_args()
    if args.early and args.full:
        parser.error('Full evidence requires a finished generation run')
    receipt = None if args.early else read(ROOT / 'generation.json')
    rows = [read(p) for p in (ROOT / 'labels').glob('*.json') if not p.stem.endswith('-error')]
    tokens = {r['token'] for r in rows}
    if (receipt and receipt['labeled'] != len(rows)) or len(tokens) != len(rows):
        raise ValueError('Generation receipt and label archive disagree')
    cohort = ROOT / 'review-cohort.json'
    package = ROOT / 'review-evidence.json'
    if args.full:
        reviewed = read(package)
        already = {r['token'] for r in reviewed}
        if not already <= tokens:
            raise ValueError('The original visual audit diverges from the label archive')
        manifest = read(ROOT / 'manifest.json')
        by_token = {row['token']: row for row in rows}
        remainder = [by_token[r['token']] for r in manifest if r['token'] in tokens - already]
        review = [r | {'audit_purpose': 'generation_remainder', 'audit_id': i}
                  for i, r in enumerate(remainder, start=len(reviewed) + 1)]
        with ProcessPoolExecutor(max_workers=8) as workers:
            evidence = reviewed + list(workers.map(render, review))
        write_json(ROOT / 'review-evidence-full.json', evidence)
        print('Rendered or reused', len(evidence), 'audits', flush=True)
        return
    if cohort.is_file():
        review = read(cohort)['rows']
        if not {r['token'] for r in review} <= tokens:
            raise ValueError('Frozen visual audit contains a token absent from the label archive')
        if package.is_file() and [r['token'] for r in read(package)] == [r['token'] for r in review]:
            print('Reusing', len(review), 'frozen visual audits', flush=True)
            return
    else:
        review = select(rows)
        write_json(cohort, {'frozen': utc(), 'available_labels': len(rows), 'early': args.early, 'rows': review})
    FRAMES.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=6) as workers:
        evidence = list(workers.map(render, review))
    write_json(package, evidence)
    print('Rendered', len(evidence), 'audits', flush=True)


if __name__ == '__main__':
    main()
