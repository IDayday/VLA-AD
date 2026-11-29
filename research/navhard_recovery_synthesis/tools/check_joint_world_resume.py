"""CPU check of fresh-process joint-state restoration, not teacher qualification."""
import argparse
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

from joint_world import JointWorld, load_world_checkpoint, np


def child(checkpoint, reference, output):
    start = time.monotonic()
    world = load_world_checkpoint(checkpoint)
    source = json.loads(Path(reference).read_text())
    expected = source['branches']['route_follow']['world']
    assert world.step == 40 and len(expected) == 81
    assert world.ego.time_us == expected[40]['timestamp_us']
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import ego_state_to_state_array
    assert np.array_equal(ego_state_to_state_array(world.ego), np.asarray(expected[40]['ego_rear_axle_state']))
    actor_error = 0.
    for frame in expected[41:]:
        result = world.advance(np.asarray(frame['ego_rear_axle_state']))
        assert result['step'] == frame['step'] and result['timestamp_us'] == frame['timestamp_us']
        assert np.array_equal(result['ego_rear_axle_state'], frame['ego_rear_axle_state'])
        actual_actors = {r['track_token']: r for r in result['actors']}
        desired_actors = {r['track_token']: r for r in frame['actors']}
        assert actual_actors.keys() == desired_actors.keys()
        for token, actual in actual_actors.items():
            target = desired_actors[token]
            assert actual['kind'] == target['kind'] and actual['source'] == target['source']
            for key in ['center_xy_heading', 'velocity_xy', 'length_width_height']:
                error = float(np.max(np.abs(np.asarray(actual[key]) - np.asarray(target[key]))))
                actor_error = max(actor_error, error)
                assert error < 1e-8
    record = {'status': 'passed', 'scene_id': source['scene_id'],
              'fresh_process_restored_class': type(world).__module__ + '.' + type(world).__name__,
              'resumed_steps': 40, 'maximum_actor_state_error': actor_error,
              'ego_states_equal': True, 'actor_membership_equal': True,
              'seconds': time.monotonic() - start}
    Path(output).write_text(json.dumps(record, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--child-checkpoint', type=Path)
    parser.add_argument('--child-reference', type=Path)
    args = parser.parse_args()
    if args.child_checkpoint:
        child(args.child_checkpoint, args.child_reference, args.output)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    for original in sorted(args.source_root.glob('*/takeover_world.pkl')):
        world = load_world_checkpoint(original)
        assert type(world) is JointWorld and world.step == 40
        checkpoint = args.output / (original.parent.name + '.pkl')
        with checkpoint.open('wb') as stream:
            pickle.dump(world, stream)
        report = args.output / (original.parent.name + '.json')
        subprocess.run([sys.executable, str(Path(__file__).resolve()), '--child-checkpoint', str(checkpoint),
                        '--child-reference', str(original.parent / 'worlds.json'), '--output', str(report)],
                       check=True, timeout=90)
        records.append(json.loads(report.read_text()))
    assert len(records) == 3
    summary = {'status': 'passed', 'records': records, 'GPU_hours': 0, 'test_data_used': False,
               'scope': 'Fresh-process state roundtrip reproduces prior40-step branch; transition unchanged. No data-quality or teacher acceptance.'}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
