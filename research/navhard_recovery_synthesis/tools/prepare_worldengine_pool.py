"""Extract original TRAIN metadata matching acquired assets; no score filtering."""
import argparse
import json
import pickle
import re
import time
from pathlib import Path
import numpy as np
import yaml
from prepare_simscale_manifest import phase

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--inventories', nargs='+', type=Path, required=True)
    args = p.parse_args()
    receipt = json.loads(args.source.with_name(args.source.name + '.download.json').read_text())
    assert receipt['state'] == 'complete' and receipt['actual_sha256'] == receipt['sha256']
    assert 'scenarios__original__navtrain_' in args.source.name
    split = yaml.load((ROOT / 'repos/navsim/navsim/planning/script/config/common/train_test_split/scene_filter/navtrain.yaml').read_text(), Loader=yaml.CSafeLoader)
    logs, tokens = set(split['log_names']), set(split['tokens'])
    wanted = set()
    for path in args.inventories:
        inventory = json.loads(path.read_text())
        assert inventory['status'] == 'complete'
        wanted.update(inventory['asset_scene_ids'])
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    pool = pickle.load(args.source.open('rb'))
    assert isinstance(pool, dict)
    print(json.dumps({'loaded_scenes': len(pool), 'seconds': time.monotonic() - start}), flush=True)
    rows, catalog, invalid = [], [], []
    for key, scene in pool.items():
        try:
            assert key == scene['id']
            frames = [scene['metadata']['openscene_data_infos_dict'][token]
                      for token in scene['metadata']['nuplan_lidar_pc_tokens']]
            assert len(frames) >= 12
            current = frames[3]
            log = current['log_name']
            assert log in logs and current['token'] in tokens
            assert scene['id'] == log + '-' + current['token']
            session = re.sub(r'_\d+_\d+$', '', log)
            times = np.array([f['timestamp'] for f in frames[:12]], dtype=np.int64)
            error = int(np.max(np.abs(times - (times[3] + np.arange(-3, 9) * 500000))))
            entry = {'scene_id': key, 'parent_log': log, 'parent_session': session,
                     'source_train_token': current['token'], 'official_navtrain_membership': True,
                     'research_split': phase(session), 'map_name': current['map_location'],
                     'frames': len(frames), 'timestamp_grid_max_error_us': error,
                     'source_pool': str(args.source), 'source_pool_selection_bias': 'official navtrain_50pct_collision pool; not an unbiased random TRAIN sample',
                     'asset_acquired': key in wanted}
            catalog.append(entry)
            if key not in wanted or error > 50000:
                continue
            path = args.output / (key + '.pkl')
            with path.open('wb') as f:
                pickle.dump(scene, f)
            rows.append(dict(entry, path=str(path)))
        except Exception as error:
            invalid.append({'scene_id': key, 'error': repr(error)})
    (args.output / 'index.json').write_text(json.dumps(sorted(rows, key=lambda r: r['scene_id']), indent=2))
    (args.output / 'catalog.json').write_text(json.dumps(catalog, indent=2))
    report = {'status': 'complete', 'source': str(args.source), 'source_sha256': receipt['sha256'],
              'pool_scenes': len(pool), 'valid_catalog_scenes': len(catalog), 'invalid': invalid,
              'asset_matches_written': len(rows),
              'split_counts': {split: sum(r['research_split'] == split for r in rows) for split in ['train', 'dev']},
              'split_sessions': {split: sorted({r['parent_session'] for r in rows if r['research_split'] == split}) for split in ['train', 'dev']},
              'gpu_hours': 0, 'test_data_used': False, 'seconds': time.monotonic() - start}
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
