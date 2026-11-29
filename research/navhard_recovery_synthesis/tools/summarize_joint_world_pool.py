"""Collect actual world/actor/achieved-offset facts for CPU pool screening."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--expected-count', type=int, required=True)
    args = parser.parse_args()
    paths = sorted(args.root.glob('*/*/worlds.json'))
    assert len(paths) == args.expected_count
    rows = []
    for path in paths:
        world = json.loads(path.read_text())
        source = world['source_row']
        assert world['test_data_used'] is False and source['official_navtrain_membership']
        frame = world['branches']['route_follow']['world'][world['takeover_step']]
        assets = set(source['editable_vehicle_asset_ids'])
        unsupported = [(a['kind'], a['track_token']) for a in frame['actors']
                       if a['kind'] in ['VEHICLE', 'PEDESTRIAN', 'BICYCLE'] and a['track_token'] not in assets]
        snaps = world['initial_IDM_snap']
        rows.append({'condition': path.parent.parent.name, 'source_token': source['source_train_token'],
                     'session': source['parent_session'], 'source_index': source['source_current_index'],
                     'world_path': str(path.resolve()), 'actual_offset': world['prefix_perturbation'],
                     'unsupported_current': unsupported,
                     'prefix_ego_collision_count': len(world['takeover_prefix_checks']['ego_collision_instances']),
                     'max_NPC_initial_yaw_snap_rad': max((x['heading_rad'] for x in snaps), default=0),
                     'max_NPC_initial_xy_snap_m': max((x['xy_m'] for x in snaps), default=0),
                     'reactive_actor_count': len(snaps)})
    result = {'test_data_used': False, 'training_accepted': False, 'rows': rows,
              'scope': 'Numeric pool only; no visual, teacher, policy or learning admission.'}
    (args.root / 'WORLD_SCREEN.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'states': len(rows), 'unsupported_current': sum(bool(x['unsupported_current']) for x in rows)}))


if __name__ == '__main__':
    main()
