"""Pick deterministic TRAIN-only real observations for baseline qualification."""
import hashlib
import json
import pickle
import re
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
split_path = ROOT / 'repos/navsim/navsim/planning/script/config/common/train_test_split/scene_filter/navtrain.yaml'
split = yaml.load(split_path.read_text(), Loader=yaml.CSafeLoader)
allowed = set(split['tokens'])
log_root = Path('/mnt/navsim/trainval_navsim_logs/trainval')
sensor_root = Path('/mnt/navsim/trainval_sensor_blobs/trainval')
rows, sessions, skipped = [], set(), []
for name in sorted(split['log_names']):
    session = re.sub(r'_\d+_\d+$', '', name)
    if session in sessions:
        continue
    path = log_root / (name + '.pkl')
    if not path.is_file():
        skipped.append({'log': name, 'reason': 'missing_log'})
        continue
    with path.open('rb') as file:
        frames = pickle.load(file)
    for index in range(3, len(frames) - 10):
        current = frames[index]
        if current['token'] not in allowed or not current['roadblock_ids']:
            continue
        cameras = {key: str(sensor_root / current['cams'][key]['data_path'])
                   for key in ['CAM_F0', 'CAM_B0', 'CAM_L0', 'CAM_R0']}
        if not all(Path(x).is_file() for x in cameras.values()):
            continue
        rows.append({'token': current['token'], 'parent_log': name, 'parent_session': session,
                     'log_path': str(path), 'current_index': index, 'num_history_frames': 4,
                     'stage_id': 0, 'source_split': 'navtrain', 'sensor_root': str(sensor_root),
                     'camera_paths': cameras, 'scope': 'qualification_only_no_model_selection'})
        sessions.add(session)
        break
    if len(rows) == 8:
        break
assert len(rows) == 8, f'Only {len(rows)} complete observations found'
out = ROOT / 'data/manifests/nominal_qualification.json'
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({'rows': rows, 'split_source': str(split_path),
                           'split_sha256': hashlib.sha256(split_path.read_bytes()).hexdigest(),
                           'selection': 'first valid TRAIN token from eight sorted distinct sessions',
                           'skipped_logs': skipped, 'test_data_used': False}, indent=2))
print(json.dumps({'manifest': str(out), 'observations': len(rows), 'sessions': len(sessions)}))
