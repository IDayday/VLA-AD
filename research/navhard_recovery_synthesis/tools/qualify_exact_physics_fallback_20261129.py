"""Physics-only ordered exact-target validation; no policy-input qualification."""
import argparse
import json
import pickle
import time
from pathlib import Path

from joint_snapshot_scoring import (SAMPLING, build_context, evaluate_candidate,
                                    rebase_local_poses, custom_safe_recovery_gate, np)
from pdm_grid_pilot import PDMClosedPlanner, BatchIDMPolicy, SPEED, LATERAL
from qualify_joint_traffic import checks
from worldengine_geometry import relative_poses
from pyquaternion import Quaternion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--teacher-summary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    previous = json.loads(args.teacher_summary.read_text())
    assert previous['status'] in ['passed_snapshot_teacher_components', 'no_teacher_passing_current_components']
    assert previous['test_data_used'] is False and previous['accepted_for_training'] is False
    assert len(previous['candidates']) == 35
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    result = {k: v for k, v in previous.items() if k not in
              ['teacher_path', 'selected_grid_index', 'target_replay_metrics', 'target_replay_passes_components']}
    result.update(status='running', teacher_qualified=False, accepted_for_training=False,
                  prior_teacher_summary=str(args.teacher_summary.resolve()), exact_target_trials=[],
                  target_replay_passes_components=False,
                  original_search_wall_seconds=previous['wall_seconds'],
                  teacher_rule='Same35originalPDMproposals; descend original raw progress then grid index, first unchanged-gate passing exact executed2Hz target; no normalized-score ranking',
                  teacher_selection_version='ordered_exact_target_v2')
    try:
        world, scenario, processor, cache = build_context(previous['worlds'], previous['checkpoint'])
        observation = json.loads(Path(previous['observation']).read_text())
        assert observation['status'] == 'physics_only_not_policy_input' and observation['accepted_for_training'] is False
        result['input_contract_scope'] = 'physics-only source-origin metadata; no rendered observation or VLA input qualification'
        assert Path(observation['world_source']).resolve() == Path(previous['worlds']).resolve()
        with Path(observation['metadata_path']).open('rb') as stream:
            frames = pickle.load(stream)
        assert len(frames) == 4
        native_origin = [*frames[-1]['ego2global_translation'][:2], Quaternion(frames[-1]['ego2global_rotation']).yaw_pitch_roll[0]]
        physical_origin = list(world.ego.rear_axle.serialize())
        inputs, initialization = processor._get_planner_inputs(scenario)
        planner = PDMClosedPlanner(SAMPLING, SAMPLING,
            BatchIDMPolicy(15., SPEED, 1., 1.5, 1.5, 3.), LATERAL[1:], 100.)
        planner.initialize(initialization); planner.compute_planner_trajectory(inputs)
        states = planner._generator._state_array
        assert states.shape == (35,41,11)
        poses = relative_poses(states[:,5:41:5,:3], world.ego.rear_axle)
        candidates = sorted((x for x in previous['candidates'] if x['passes_teacher_component_gate']),
                            key=lambda x: (-x['metrics']['raw_route_progress_m'],x['grid_index']))
        for candidate in candidates:
            index = candidate['grid_index']
            metrics, simulated, sequence = evaluate_candidate(world,cache,poses[index])
            assert metrics == candidate['metrics'], 'Prior original teacher metrics must reproduce exactly'
            physical = checks(sequence,scenario.map_api,world.initial,getattr(world,'traffic_controls',None))
            assert custom_safe_recovery_gate(metrics,physical)
            target_physical = relative_poses(simulated[5:41:5,:3],world.ego.rear_axle)
            target_native = rebase_local_poses(target_physical,physical_origin,native_origin)
            target_metrics,target_states,target_world = evaluate_candidate(world,cache,target_physical)
            target_checks = checks(target_world,scenario.map_api,world.initial,getattr(world,'traffic_controls',None))
            passed = custom_safe_recovery_gate(target_metrics,target_checks)
            result['exact_target_trials'].append({'grid_index':index,'target_metrics':target_metrics,'passed':passed})
            if passed:
                target_path = args.output/'teacher.npz'
                np.savez_compressed(target_path,teacher=target_native,
                    teacher_physical_frame=target_physical,physical_rollout=target_states)
                (args.output/'teacher_world.json').write_text(json.dumps(target_world)+'\n')
                result.update(teacher_qualified=True,selected_grid_index=index,
                    target_replay_metrics=target_metrics,target_replay_passes_components=True,
                    teacher_path=str(target_path.resolve()))
                break
        result['status'] = 'passed_snapshot_teacher_components' if result['teacher_qualified'] else 'no_teacher_passing_current_components'
    except Exception:
        import traceback
        result.update(status='failed',traceback=traceback.format_exc())
        raise
    finally:
        result['wall_seconds'] = time.monotonic()-start
        (args.output/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(json.dumps({k:result.get(k) for k in ['status','teacher_qualified','selected_grid_index','wall_seconds']},allow_nan=False),flush=True)


if __name__ == '__main__':
    main()
