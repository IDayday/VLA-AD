"""Prepare a history-only MTGS render input from one matched snapshot."""
import argparse
import json
from pathlib import Path

from joint_world import load_world_checkpoint, world_frame
from qualify_joint_traffic import checks, source


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worlds', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.worlds.read_text())
    assert data['status'] == 'component_rollout_completed' and not data['test_data_used']
    row = data['source_row']
    assert row['research_split'] == 'train' and row['official_navtrain_membership']
    world = load_world_checkpoint(args.checkpoint)
    step = data['takeover_step']
    assert step == world.step == 25
    prefix = data['branches']['route_follow']['world'][:step + 1]
    objects, ids = world.snapshot_objects(step)
    assert world_frame(world.ego, objects, step, ids) == prefix[-1]
    _, scenario, _, _, _, _ = source(row)
    gate = checks(prefix, scenario.map_api, world.initial, world.traffic_controls)
    assert not gate['ego_collision_instances'] and gate['metric_protocol_valid']
    result = {'status': 'component_rollout_completed', 'test_data_used': False,
              'accepted_for_training': False, 'teacher_qualified': False,
              'source_row': row, 'takeover_step': step,
              'traffic_control_protocol': data['traffic_control_protocol'],
              'takeover_prefix_checks': gate, 'branches': {'route_follow': {'world': prefix}},
              'scope': 'History only; missing independent objects, reconstruction causality and visual '
                       'quality must be reviewed; not a training sample.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f:
        json.dump(result, f, allow_nan=False)
        f.write('\n')
    print(json.dumps({'status': 'prepared_history_only', 'frames': len(prefix),
                      'output': str(args.output.resolve())}))


if __name__ == '__main__':
    main()
