"""TRAIN-only, pre-render map-control screen; never a visual acceptance gate."""
import argparse
import json
import math
import pickle
from pathlib import Path

from check_signal_free_map_horizon import corridor, get_maps_api, get_pacifica_parameters


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--index', type=Path, required=True)
    p.add_argument('--coverage', type=Path, required=True)
    p.add_argument('--max-offset', type=float, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    assert 0 <= args.max_offset <= 1.5 and not args.output.exists()
    allowed = set(json.loads(args.coverage.read_text())['qualified_scene_ids'])
    rows = [r for r in json.loads(args.index.read_text())
            if r['scene_id'] in allowed and r['research_split'] == 'train']
    params = get_pacifica_parameters()
    radius = math.hypot(max(params.front_length, params.rear_length), params.width / 2) + args.max_offset
    maps, results = {}, []
    for row in sorted(rows, key=lambda r: r['scene_id']):
        assert row['official_navtrain_membership']
        data = pickle.load(open(row['path'], 'rb'))['metadata']
        frames = [data['openscene_data_infos_dict'][t] for t in data['nuplan_lidar_pc_tokens'][:12]]
        assert len(frames) == 12 and frames[3]['token'] == row['source_train_token']
        name = frames[3]['map_location']
        if name not in maps:
            maps[name] = get_maps_api('/mnt/navsim/maps', 'nuplan-maps-v1.0', name)
        xy = [f['ego2global_translation'][:2] for f in frames]
        checks = {'current_through_future': corridor(maps[name], xy[3:], radius),
                  'history_through_future': corridor(maps[name], xy, radius)}
        results.append({'scene_id': row['scene_id'], 'parent_session': row['parent_session'],
                        'passed': all(c['passed'] for c in checks.values()), 'checks': checks})
    report = {'status': 'complete', 'source_index': str(args.index), 'coverage_report': str(args.coverage),
              'max_offset_m': args.max_offset, 'records': results,
              'passed_scene_ids': [r['scene_id'] for r in results if r['passed']],
              'test_data_used': False, 'learner_outputs_used': False, 'gpu_hours': 0,
              'scope': 'Source map-control pre-screen only. Requires original/rendered visual and actual teacher-path checks.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({'sources': len(results), 'source_map_passed': len(report['passed_scene_ids']),
                      'output': str(args.output)}))


if __name__ == '__main__':
    main()
