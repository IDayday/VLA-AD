"""Build camera and measured-motion evidence, then join the two CoC sources."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import pickle
import re
import sys
from statistics import mean, median

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.spatial.transform import Rotation

from navtest_coc_quality import review_log_evidence
from prepare import OFFSETS, write_json
from select_autovla_comparison import DATA, INPUT, PRIMARY, ROOT, read

FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
WORDS = re.compile(r"[a-zA-Z]+(?:[-'][a-zA-Z]+)*|\d+(?:\.\d+)?")
WRAPPER = re.compile(r'</?thinking\s*>', re.I)
GENERIC = re.compile(
    r'\bsafe (?:clearance|distance|following distance|navigation|passage)|'
    r'\b(?:ensure|ensuring|for) safety\b|\bnormal (?:urban|driving) conditions\b|'
    r'\b(?:influence|affect) the trajectory\b|\bmaintain (?:the )?lane cent(?:er|re)',
    re.I,
)
SECONDS_RANGE = re.compile(r'\b\d+(?:\.\d+)?\s*(?:[-–—]|to)\s*(\d+(?:\.\d+)?)\s*(?:seconds?\b|s\b)', re.I)
ACTION_START = re.compile(
    r'^(?:accelerate|brake|change|continue|creep|decelerate|ease|follow|hold|keep|maintain|'
    r'merge|move|nudge|proceed|remain|resume|shift|slow|stop|turn|wait|yield)\b', re.I,
)
OBJECT_ABSENCE = re.compile(
    r'\bno (?:(?:conflicting|nearby|immediate|significant|visible|road) )?'
    r'(?:pedestrians?|cyclists?|hazards?|vehicles?|emergency vehicles?)\b', re.I,
)
CASE_DIR = ROOT / 'evidence'
FIELD = 'chain_of_causation'
NAV = ('left', 'straight', 'right', 'unknown')


@lru_cache(maxsize=3)
def load_pickle(path):
    with Path(path).open('rb') as stream:
        return pickle.load(stream)


def trajectory(row):
    _, tracks = load_pickle(INPUT / f"{row['log_name']}.pkl")
    track = tracks[row['frame_index']]
    assert track.shape == (80, 7) and np.isfinite(track).all()
    assert np.allclose(track[15, :3], 0)
    return track


def summarize_motion(track):
    track = track.astype(np.float64)
    xy = track[15:, :2]
    yaw = Rotation.from_quat(track[15:, 3:]).as_euler('xyz', degrees=True)[:, 2]
    increments = np.linalg.norm(np.diff(track[:, :2], axis=0), axis=1) * 10
    speed = increments[14:]
    return {
        'speed_at_t0_to_6p4_m_s': np.round(speed[[0, 10, 20, 30, 40, 50, 60, 64]], 2).tolist(),
        'mean_speed_first_1s': round(float(speed[1:11].mean()), 3),
        'mean_speed_last_1s_at_4s': round(float(speed[31:41].mean()), 3),
        'min_speed_0_to_4s': round(float(speed[:41].min()), 3),
        'xy_at_2_4_6p4_m': np.round(xy[[20, 40, 64]], 2).tolist(),
        'yaw_at_2_4_6p4_deg': np.round(yaw[[20, 40, 64]], 1).tolist(),
    }


def draw_trajectory(track, actors):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    plot = Figure(figsize=(12.0, 2.8), dpi=100, layout='constrained', facecolor='#fcfcfd')
    canvas = FigureCanvasAgg(plot)
    xy, speed = plot.subplots(1, 2)
    measured = track[15:, :2]
    xy.plot(*measured[:41].T, '#07588c', linewidth=2.2, label='0–4 s common')
    xy.plot(*measured[40:].T, '--', color='#a6581b', linewidth=2, label='4–6.4 s extension')
    for index in range(0, 61, 10):
        x, y = measured[index]
        xy.annotate(f'{index//10}s', (x, y), xytext=(2, 5), textcoords='offset points', fontsize=7)
    for label, marker in [('vehicle', 's'), ('pedestrian', '^'), ('bicycle', 'D')]:
        points = [r['box_xy_m'] for r in actors if r['class'] == label and -6 <= r['box_xy_m'][0]
                  <= max(18, measured[:, 0].max()) + 5 and abs(r['box_xy_m'][1]) <= max(9, abs(measured[:, 1]).max()) + 2]
        if points:
            xy.scatter(*np.asarray(points).T, s=21, marker=marker, alpha=.75, label=f'{label} at t0')
    xy.set_aspect('equal', adjustable='datalim')
    xy.set(xlabel='Ego forward (m)', ylabel='Ego left (m)')
    xy.legend(fontsize=7, ncols=2)
    rates = np.linalg.norm(np.diff(track[:, :2], axis=0), axis=1) * 10
    elapsed = OFFSETS[1:] / 1e6
    speed.plot(elapsed, rates, '#07588c', linewidth=2)
    speed.axvspan(4, 6.4, color='#eedbc0', alpha=.65)
    speed.axvline(0, color='#536a76', linewidth=1)
    speed.set(xlim=(-1.5, 6.4), ylim=(0, max(rates.max() * 1.1, 2)), xlabel='Time (s)', ylabel='Measured speed (m/s)')
    for panel in (xy, speed):
        panel.grid(alpha=.22)
    canvas.draw()
    return Image.fromarray(np.asarray(canvas.buffer_rgba())).convert('RGB')


def nearby_frames(frames, index, targets):
    anchor = frames[index]['timestamp']
    times = np.asarray([f['timestamp'] for f in frames])
    for time in targets:
        pos = int(np.argmin(np.abs(times - anchor - time * 1e6)))
        actual = (times[pos] - anchor) / 1e6
        yield (pos, actual) if abs(actual - time) <= .26 else (None, None)


def render(row):
    key = row['token']
    frames = load_pickle(row['raw_path'])
    index = row['frame_index']
    anchor = frames[index]
    assert anchor['token'] == key
    nav = NAV[int(np.argmax(anchor['driving_command']))]
    tr = trajectory(row)
    log = review_log_evidence(frames, index)
    objects = next(f['actors_50m'] for f in log if f['seconds_from_t0'] == 0)
    plot = draw_trajectory(tr, objects)
    observations, _ = load_pickle(INPUT / f"{row['log_name']}.pkl")
    paths, *_ = observations[index]
    slots = [('CAM_L0', index, 0, paths[0]), ('CAM_F0', index, 0, paths[1]),
             ('CAM_R0', index, 0, paths[2]), ('CAM_L2', index, 0, paths[3]),
             ('CAM_R2', index, 0, paths[4])]
    for pos, seconds in nearby_frames(frames, index, (-1, 2, 4)):
        path = Path(row['sensor_root']) / frames[pos]['cams']['CAM_F0']['data_path'] if pos is not None else None
        slots.append(('CAM_F0', pos, seconds, path))
    out = Image.new('RGB', (1208, 717), '#f2f6f7')
    pen = ImageDraw.Draw(out)
    title = ImageFont.truetype(FONT, 19)
    font = ImageFont.truetype(FONT, 14)
    pen.text((10, 7), f"Audit {row['audit_id']:02d}   {key}   |   {row['stratum']}   |   Nav: {nav}",
             font=title, fill='#172c37')
    used = []
    for n, (camera, pos, seconds, path) in enumerate(slots):
        x, y = 4 + (n % 4) * 301, 37 + (n // 4) * 197
        offset = f'{seconds:+.2f}s' if seconds is not None else 'missing'
        role = 'witness only' if seconds and seconds > 0 else 'history'
        pen.text((x + 5, y), f'{camera} {offset} ({role})', font=font, fill='#172c37')
        if path is None or not Path(path).is_file():
            if pos == index:
                raise FileNotFoundError(str(path))
            continue
        with Image.open(path) as raw:
            image = ImageOps.contain(raw.convert('RGB'), (294, 173), Image.Resampling.LANCZOS)
        out.paste(image, (x + (299 - image.width) // 2, y + 18))
        used.append({'camera': camera, 'seconds_from_t0': seconds, 'path': str(path), 'role': role})
    out.paste(plot, (4, 434))
    photo = CASE_DIR / f"{row['audit_id']:02d}-{key}.jpg"
    out.save(photo, quality=89)
    return {
        'audit_id': row['audit_id'], 'token': key, 'stratum': row['stratum'], 'navigation': nav,
        'image': str(photo.relative_to(ROOT)), 'camera_sources': used, 'motion': summarize_motion(tr),
        'actor_log_0_to_4s_with_history': log, 'ego_poses_xyzw_quat': tr.tolist(),
        'pose_time_us_relative_t0': OFFSETS.tolist(), 'raw_log': row['raw_path'],
    }


def make_evidence():
    sys.path.append(str(PRIMARY.parent / "navtest-official-autolabel/plot-deps"))
    roster = [r for r in read(ROOT / 'manifest.json') if 'audit_id' in r]
    keys = {r['token'] for r in roster}
    source = {r['token']: r for r in read(DATA)['rows'] if r['token'] in keys}
    assert keys == source.keys()
    rows = []
    for r in roster:
        s = source[r['token']]
        assert r['log_name'] == s['log_name'] and r['frame_index'] == s['frame_index']
        rows.append(r | {field: s[field] for field in ('raw_path', 'sensor_root')})
    CASE_DIR.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        evidence = list(pool.map(render, rows))
    write_json(ROOT / 'evidence.json', evidence)
    print(f'Rendered {len(evidence)} evidence images', flush=True)


def get_super():
    results = {}
    for fragment in sorted((ROOT / 'super').glob('rank-00-*.json')):
        if fragment.stem.endswith(('-receipt', '-errors')):
            continue
        for result in read(fragment):
            key = result['token']
            if key in results:
                raise ValueError(f'Duplicate Super label {key}')
            results[key] = result
    return results


def clean_auto(text):
    return WRAPPER.sub('', text).strip()


def word_count(text):
    return len(WORDS.findall(text))


def text_stats(texts):
    texts = [text for text in texts if text]
    lengths = [word_count(text) for text in texts]
    if not lengths:
        return {}
    return {
        'count': len(lengths), 'words_median': median(lengths), 'words_mean': round(mean(lengths), 2),
        'words_p10_p90': [round(float(np.quantile(lengths, q)), 1) for q in (.1, .9)],
        'generic_pattern_count': sum(bool(GENERIC.search(text)) for text in texts),
        'action_verb_start': sum(bool(ACTION_START.match(text)) for text in texts),
        'listed_absent_objects': sum(bool(OBJECT_ABSENCE.search(text)) for text in texts),
        'exact_repeat_rows': len(texts) - len({text.casefold().strip() for text in texts}),
    }


def motion_flags(pair):
    """Flag clear net-speed conflicts for AutoVLA-D's four-second meta-behaviour."""
    measured = pair['motion']
    samples = measured['speed_at_t0_to_6p4_m_s'][:5]
    initial = measured['mean_speed_first_1s']
    final = measured['mean_speed_last_1s_at_4s']
    trend = final - initial
    speed_label = pair['autovla']['meta_behaviour']['speed']
    # Mixed acceleration and braking within four seconds are outside this check.
    if abs(trend) >= 1.5 and min(np.diff(samples) * np.sign(trend)) >= -.3:
        direction = 'accelerate' if trend > 0 else 'decelerate'
        return 'strong_change_agrees' if direction == speed_label else 'strong_change_conflict'
    if max(samples) - min(samples) <= .7:
        return 'nearly_constant_agrees' if speed_label == 'keep' else 'nearly_constant_flag'
    return 'mixed_or_small_change'


def join():
    roster = read(ROOT / 'manifest.json')
    auto = read(ROOT / 'autovla-labels.json')
    supers = get_super()
    receipt_path = ROOT / 'super/rank-00-receipt.json'
    assert receipt_path.is_file()
    receipt = read(receipt_path)
    assert receipt['status'] in {'PASS', 'INCOMPLETE'} and receipt['total'] == len(roster)
    assert len(supers) == receipt['completed'] and len(supers) == len(roster) - receipt['failed']
    if receipt['failed']:
        errors = {r['token']: r for r in read(ROOT / 'super/rank-00-errors.json')}
    else:
        errors = {}
    evidence = {r['token']: r for r in read(ROOT / 'evidence.json')}
    assert auto.keys() == supers.keys() | errors.keys() == {r['token'] for r in roster}
    assert not supers.keys() & errors.keys()
    pairs = []
    for r in roster:
        key = r['token']
        raw_super = supers.get(key)
        if raw_super:
            assert raw_super['split'] == r['split'] and raw_super['log_name'] == r['log_name']
            assert raw_super['frame_index'] == r['frame_index']
            assert raw_super['conditioning']['future_trajectory_steps'] == 64
            assert raw_super['conditioning']['future_camera_frames_consumed'] in (False, 0)
        tr = trajectory(r)
        auto_clean = clean_auto(auto[key]['explanation'])
        pair = r | {
            'autovla': auto[key], 'autovla_explanation_clean': auto_clean, 'super': raw_super,
            'super_error': errors.get(key), 'motion': summarize_motion(tr),
            'recorded_future_xy_m': tr[16:, :2].tolist(), 'recorded_future_t_s': (OFFSETS[16:] / 1e6).tolist(),
            'recorded_future_yaw_deg': Rotation.from_quat(tr[16:, 3:]).as_euler('xyz', degrees=True)[:, 2].tolist(),
        }
        if key in evidence:
            pair['image'] = evidence[key]['image']
        pairs.append(pair)
    atomic = ROOT / 'paired-labels.tmp'
    with atomic.open('w') as stream:
        for pair in pairs:
            stream.write(json.dumps(pair, ensure_ascii=False, allow_nan=False) + '\n')
    atomic.replace(ROOT / 'paired-labels.jsonl')
    metrics = summarize_pairs(pairs)
    write_json(ROOT / 'text-metrics.json', metrics)
    print(json.dumps(metrics['all'], ensure_ascii=False), flush=True)


def summarize_pairs(pairs):
    metrics = {}
    for group in ('all', 'random', 'targeted'):
        subset = [p for p in pairs if group == 'all' or (p['stratum'] == 'random') == (group == 'random')]
        complete = [p for p in subset if p['super']]
        super_fields = Counter(f for p in complete for f, value in p['super']['coc'].items() if value)
        metrics[group] = {
            'planned': len(subset), 'paired': len(complete),
            'auto_explanation': text_stats([p['autovla_explanation_clean'] for p in complete]),
            'super_coc': text_stats([p['super']['coc'][FIELD] for p in complete]),
            'super_all_fields': text_stats([
                ' '.join(value for value in p['super']['coc'].values() if value) for p in complete
            ]),
            'auto_command': dict(Counter(p['autovla']['meta_behaviour']['command'] for p in complete)),
            'auto_speed': dict(Counter(p['autovla']['meta_behaviour']['speed'] for p in complete)),
            'auto_yes_flags': dict(Counter(k for p in complete for k, v in p['autovla']['critical_objects'].items() if v == 'yes')),
            'auto_duplicate_opening_tags': sum(p['autovla']['explanation'].startswith('<thinking><thinking>') for p in complete),
            'super_fields': dict(super_fields),
            'super_only_chain': sum(sum(bool(value) for value in p['super']['coc'].values()) == 1 for p in complete),
            'auto_speed_consistency_screen': dict(Counter(map(motion_flags, complete))),
            'super_range_end_after_6p4_s': sum(
                any(float(end) > 6.4 for end in SECONDS_RANGE.findall(
                    ' '.join(value for value in p['super']['coc'].values() if value)
                )) for p in complete
            ),
        }
    return metrics


def audit_snippets(begin, end):
    auto = read(ROOT / 'autovla-labels.json')
    supers = get_super()
    for row in read(ROOT / 'evidence.json'):
        number = row['audit_id']
        if not begin <= number <= end:
            continue
        token = row['token']
        x = auto[token]
        y = supers.get(token)
        nearby = next(f for f in row['actor_log_0_to_4s_with_history'] if f['seconds_from_t0'] == 0)
        actors = sorted((a for a in nearby['actors_50m'] if -5 <= a['box_xy_m'][0] <= 37 and abs(a['box_xy_m'][1]) < 12),
                        key=lambda a: abs(a['box_xy_m'][0]) + abs(a['box_xy_m'][1]))
        fmt = lambda a: (a['class'][0], a['box_xy_m'], a['speed_m_s'])
        print(f"#{number:02d} {token} {row['stratum']} nav={row['navigation']}", flush=True)
        motion = row['motion']
        speeds = [round(v, 2) for v in motion['speed_at_t0_to_6p4_m_s']]
        displacements = [[round(v, 2) for v in point] for point in motion['xy_at_2_4_6p4_m']]
        print('  speed', speeds, 'xy at 2/4/6.4 s', displacements, 'yaw', motion['yaw_at_2_4_6p4_deg'])
        print('  log near', [fmt(a) for a in actors[:14]], 'lights', nearby['traffic_lights_raw'][:25])
        print('  A', x['meta_behaviour'], [k for k,v in x['critical_objects'].items() if v == 'yes'])
        print('   ', clean_auto(x['explanation']))
        print('  S', {k:v for k,v in y['coc'].items() if v} if y else 'WAITING')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('evidence', 'join', 'audit'))
    cli.add_argument('begin', type=int, nargs='?', default=1)
    cli.add_argument('end', type=int, nargs='?', default=36)
    args = cli.parse_args()
    if args.mode == 'evidence':
        make_evidence()
    elif args.mode == 'join':
        join()
    else:
        audit_snippets(args.begin, args.end)
