"""Freeze informative nuPlan input windows without evaluating any candidates."""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import itertools
import json
import math
from pathlib import Path
import sqlite3


SPLIT_ROOT = Path('/mnt/data/nuplan-full/full_root/splits')
SOURCE_CAMERA = Path('/mnt/data/nuplan-full/unzip')
CAMERAS = {'CAM_F0', 'CAM_L0', 'CAM_R0', 'CAM_B0'}
WINDOW = 6.0
SEED = 'nuplan-reactive-v1-20261201'


def stable_key(value):
    return hashlib.sha256(f'{SEED}/{value}'.encode()).hexdigest()


def recording(db):
    return '_'.join(db.stem.split('_')[:2])


def angle_error(a, b):
    return abs(math.remainder(a - b, 2 * math.pi))


def heading(row):
    qw, qx, qy, qz = (row[key] for key in ('qw', 'qx', 'qy', 'qz'))
    return math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def read_windows(db, camera_path, intervening=False):
    with closing(sqlite3.connect(f'{db.as_uri()}?mode=ro&immutable=1', uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        city, = conn.execute('SELECT map_version FROM log').fetchone()
        times = conn.execute('SELECT MIN(timestamp), MAX(timestamp) FROM lidar_pc').fetchone()
        frames = conn.execute('''SELECT l.token, l.timestamp, e.x, e.y, e.vx, e.vy, e.qw, e.qx, e.qy, e.qz,
                                      s.roadblock_ids, s.name AS scene_name
                               FROM lidar_pc AS l JOIN ego_pose AS e ON e.token=l.ego_pose_token
                               JOIN scene AS s ON s.token=l.scene_token
                               WHERE l.timestamp BETWEEN ? AND ?
                               ORDER BY l.timestamp''', (times[0] + 3_000_000, times[1] - 8_000_000)).fetchall()
        subset = sorted(frames[::40], key=lambda frame: stable_key(frame['token'].hex()))
        for frame in subset:
            x, y, ego_v = frame['x'], frame['y'], math.hypot(frame['vx'], frame['vy'])
            if not 4.0 <= ego_v <= 17.0 or not frame['roadblock_ids']:
                continue
            yaw = heading(frame)
            sin_yaw, cos_yaw = math.sin(yaw), math.cos(yaw)
            vehicles = conn.execute('''SELECT b.track_token, b.x, b.y, b.yaw, b.vx, b.vy, b.length, b.width
                                FROM lidar_box AS b JOIN track AS t ON t.token=b.track_token
                                JOIN category AS c ON c.token=t.category_token
                                WHERE c.name='vehicle' AND b.lidar_pc_token=?
                                ORDER BY b.track_token''', (frame['token'],)).fetchall()
            leads = []
            rear = []
            for actor in vehicles:
                dx, dy = actor['x'] - x, actor['y'] - y
                lon, lat = dx * cos_yaw + dy * sin_yaw, -dx * sin_yaw + dy * cos_yaw
                if angle_error(yaw, actor['yaw']) > 0.35 or abs(lat) > 2.0:
                    continue
                if -27 <= lon <= -7:
                    rear.append(actor['track_token'].hex())
                if not 7 <= lon <= (43 if intervening else 26) or actor['vx'] is None or actor['vy'] is None:
                    continue
                speed = math.hypot(actor['vx'], actor['vy'])
                if 2.0 <= speed <= 15.0 and abs(speed - ego_v) <= 6.0:
                    leads.append((lon, actor['track_token'], speed, actor['x'], actor['y'], actor['yaw']))
            if not leads or len(vehicles) < 4:
                continue
            leads.sort()
            near = leads[0]
            if intervening:
                if near[0] > 17:
                    continue
                choices = [candidate for candidate in leads[1:] if candidate[0] >= near[0] + 7]
                if not choices:
                    continue
                selected_lead = choices[0]
            else:
                selected_lead = near
            lon, track, speed, actor_x, actor_y, actor_yaw = selected_lead
            if camera_path and not find_images(conn, frame['timestamp'], camera_path):
                continue
            yield dict(db=str(db), recording=recording(db), city=city, scene=frame['scene_name'],
                       token=frame['token'].hex(), timestamp_us=frame['timestamp'],
                       roadblock_ids=frame['roadblock_ids'].split(),
                       camera_root=str(camera_path) if camera_path else None,
                       ego_speed=ego_v, ego_start=[x, y, yaw], leader=track.hex(),
                       lead_distance=lon, lead_speed=speed, lead_start=[actor_x, actor_y, actor_yaw],
                       intervening_track=near[1].hex() if intervening else None,
                       same_lane_rear=rear, initial_vehicle_count=len(vehicles))


def find_images(conn, timestamp, camera_path):
    tables = conn.execute("SELECT name FROM sqlite_master WHERE name='image'").fetchall()
    if not tables:
        return False
    for target in (timestamp - 1_000_000, timestamp - 500_000, timestamp):
        rows = conn.execute('''SELECT c.channel, i.filename_jpg FROM image AS i JOIN camera AS c
                               ON i.camera_token=c.token WHERE i.timestamp BETWEEN ? AND ?''',
                            (target - 75_000, target + 75_000)).fetchall()
        available = {channel for channel, filename in rows if (camera_path / filename).is_file()}
        if not CAMERAS <= available:
            return False
    return True


def camera_roots():
    return {db.name: shard for shard in sorted(SOURCE_CAMERA.glob('nuplan-v1.1_*_camera_*'))
            for db in sorted(shard.iterdir()) if CAMERAS <= {x.name for x in db.iterdir()} if db.is_dir()}


def run(args):
    files = sorted((SPLIT_ROOT / args.split).glob('*.db'), key=lambda p: (recording(p), stable_key(p.name)))
    excluded = set()
    if args.exclude_navsim:
        for source in ('trainval_navsim_logs', 'test_navsim_logs', 'mini_navsim_logs'):
            excluded.update(recording(log) for log in (Path('/mnt/data/navsim') / source).glob('*/*.pkl'))
        files = [db for db in files if recording(db) not in excluded]
    if args.allowed_db_stems:
        allowed = {line.strip().removesuffix('.db') for line in args.allowed_db_stems.read_text().splitlines() if line.strip()}
        files = [db for db in files if db.stem in allowed]
    if args.exclude_manifest:
        reserved = json.loads(args.exclude_manifest.read_text())['scenarios']
        reserved_recordings = {row['recording'] for row in reserved}
        files = [db for db in files if recording(db) not in reserved_recordings]
    else:
        reserved = []
    cameras = camera_roots() if args.cameras else {}
    if args.cameras:
        files = [db for db in files if db.stem in cameras]
    recordings = {
        rec: list(group) for rec, group in itertools.groupby(files, key=recording)
    }
    selected, errors, cities, usage = [], [], Counter(), Counter()
    for rec in sorted(recordings, key=stable_key):
        for db in recordings[rec][:args.max_per_recording]:
            try:
                windows = list(read_windows(db, cameras.get(db.stem), args.intervening))
                for window in sorted(windows, key=lambda w: not w['same_lane_rear']):
                    if cities[window['city']] >= args.per_city or any(
                        old['city'] == window['city'] and math.dist(old['ego_start'][:2], window['ego_start'][:2]) < 75
                        for old in (*selected, *reserved)
                    ):
                        continue
                    selected.append(window)
                    cities[window['city']] += 1
                    usage[window['city']] += bool(window['same_lane_rear'])
                    break
                else:
                    continue
                break
            except (sqlite3.Error, OSError, ValueError, TypeError) as exc:
                errors.append(dict(db=str(db), error=str(exc)))
        if len(selected) >= args.count:
            break
    packet = dict(seed=SEED, split=args.split, window_seconds=WINDOW,
                  intervening=args.intervening,
                  camera_window_offsets_s=[-1, -0.5, 0] if args.cameras else None,
                  db_files=len(files), source_recordings=len(recordings), selected_cities=dict(cities),
                  excluded_navsim_recordings=sorted(excluded),
                  selected_with_same_lane_rear=dict(usage), errors=errors, scenarios=selected)
    with args.output.open('x') as out:
        json.dump(packet, out, indent=2)
        out.write('\n')
    totals = {key: value for key, value in packet.items() if key not in ('scenarios', 'excluded_navsim_recordings')}
    totals['excluded_navsim_recordings_count'] = len(excluded)
    print(json.dumps(totals, indent=2))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--split', choices=['trainval', 'test'], required=True)
    cli.add_argument('--cameras', action='store_true')
    cli.add_argument('--exclude-navsim', action='store_true')
    cli.add_argument('--allowed-db-stems', type=Path)
    cli.add_argument('--exclude-manifest', type=Path)
    cli.add_argument('--intervening', action='store_true')
    cli.add_argument('--count', type=int, required=True)
    cli.add_argument('--per-city', type=int, required=True)
    cli.add_argument('--max-per-recording', type=int, default=4)
    cli.add_argument('--output', type=Path, required=True)
    run(cli.parse_args())
