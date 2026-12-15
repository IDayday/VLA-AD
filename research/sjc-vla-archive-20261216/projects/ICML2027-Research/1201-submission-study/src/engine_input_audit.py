"""Check frozen recording and frame provenance without simulating a candidate."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
from contextlib import closing

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--manifests', type=Path, nargs='+', required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
report = []
for path in args.manifests:
    data = path.read_bytes()
    manifest = json.loads(data)
    checks = []
    for row in manifest['scenarios']:
        uri = Path(row['db']).resolve(strict=True).as_uri()
        anchor = row['timestamp_us']
        with closing(sqlite3.connect(f'{uri}?mode=ro&immutable=1', uri=True)) as db:
            result = db.execute('SELECT timestamp FROM lidar_pc WHERE token=?', (bytes.fromhex(row['token']),)).fetchone()
            frames = db.execute('SELECT timestamp FROM lidar_pc WHERE timestamp BETWEEN ? AND ? ORDER BY timestamp',
                                (anchor - 2_200_000, anchor + 7_100_000)).fetchall()
            tracks = db.execute('''SELECT l.timestamp FROM lidar_box AS b JOIN lidar_pc AS l ON l.token=b.lidar_pc_token
                                  WHERE b.track_token=? AND l.timestamp BETWEEN ? AND ? ORDER BY l.timestamp''',
                                (bytes.fromhex(row['leader']), anchor, anchor + 6_100_000)).fetchall()
        frame_delta = [(b[0] - a[0]) / 1e6 for a, b in zip(frames, frames[1:])]
        track_frames = {t[0] for t in tracks}
        lead_seconds = (tracks[-1][0] - anchor) / 1e6 if tracks else 0.0
        reasons = []
        if result != (anchor,):
            reasons.append('token_timestamp_mismatch')
        if not frames or frames[0][0] > anchor - 2_100_000 or frames[-1][0] < anchor + 6_900_000:
            reasons.append('input_window_incomplete')
        if anchor not in track_frames or lead_seconds < .98:
            reasons.append('foreground_track_missing')
        if not frame_delta or max(frame_delta) > .13:
            reasons.append('frame_gap')
        checks.append(dict(token=row['token'], recording=row['recording'], city=row['city'], errors=reasons,
                           raw_frames=len(frames), raw_max_delta_s=max(frame_delta, default=None), lead_seconds=lead_seconds))
    report.append(dict(manifest=str(path), sha256=hashlib.sha256(data).hexdigest(), count=len(checks),
                       recording_count=len({row['recording'] for row in checks}),
                       cities=dict(Counter(row['city'] for row in checks)),
                       issue_count=sum(bool(row['errors']) for row in checks), checks=checks))
with args.output.open('x') as out:
    json.dump(report, out, indent=2)
    out.write('\n')
