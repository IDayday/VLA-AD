"""CPU qualification and finite-grid teacher from one preserved joint state."""
import argparse
import copy
import json
import pickle
import time
import traceback
from pathlib import Path

from joint_snapshot_scoring import (SAMPLING, SAFETY, SnapshotTrafficPolicy, build_context,
                                    evaluate_candidate, ego_state_to_state_array, rebase_local_poses, np,
                                    custom_safe_recovery_gate)
from pdm_grid_pilot import GRID, LATERAL, SPEED, PDMClosedPlanner, BatchIDMPolicy
from qualify_joint_traffic import checks
from worldengine_geometry import relative_poses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worlds', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--observation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    summary = {'status': 'running', 'test_data_used': False, 'GPU_hours': 0,
               'accepted_for_training': False, 'teacher_qualified': False,
               'worlds': str(args.worlds.resolve()), 'checkpoint': str(args.checkpoint.resolve()),
               'observation': str(args.observation.resolve()),
               'scope': 'Custom snapshot-reactive safe-recovery finite-grid teacher ranked by absolute route-progress meters; not native PDM-optimal, official EPDMS or visual/training acceptance'}
    try:
        report = json.loads(args.worlds.read_text())
        world, scenario, processor, cache = build_context(args.worlds, args.checkpoint)
        summary.update(normalization_reference_scope=cache._normalization_reference_scope,
                       native_normalized_metric_scope_valid=cache._normalization_reference_scope['valid_for_declared_protocol'],
                       metric_protocol=cache._normalization_reference_scope['metric_protocol'],
                       teacher_rule='five safety + lane/history comfort + zero geometric ego collision + declared world-protocol validity; greatest raw route progress, then grid index; exact target reexecution same gate',
                       native_normalized_metrics_used_for_selection=False)
        # Replay both existing full physical ego branches through this adapter.
        # This tests manager continuity without a second LQR approximation.
        policy = SnapshotTrafficPolicy(world)
        replay_errors = {}
        for name, branch in report['branches'].items():
            expected = branch['world'][world.step:]
            states = np.asarray([f['ego_rear_axle_state'] for f in expected])
            policy.simulate_environment(states, cache)
            assert policy.last_world_frames == expected
            replay_errors[name] = 0.
        # Return to route after brake: the policy must restore, not retain state.
        expected = report['branches']['route_follow']['world'][world.step:]
        policy.simulate_environment(np.asarray([f['ego_rear_axle_state'] for f in expected]), cache)
        assert policy.last_world_frames == expected
        summary['snapshot_adapter_existing_branch_replay_max_errors'] = replay_errors
        summary['A_B_A_world_state_equal'] = True
        initial = ego_state_to_state_array(world.ego)
        summary['takeover_step'] = world.step
        with Path(json.loads(args.observation.read_text())['metadata_path']).open('rb') as stream:
            observed_frames = pickle.load(stream)
        assert len(observed_frames) == 4
        observation_report = json.loads(args.observation.read_text())
        assert Path(observation_report['world_source']).resolve() == args.worlds.resolve()
        from pyquaternion import Quaternion
        last = observed_frames[-1]
        native_origin = [*last['ego2global_translation'][:2],
                         Quaternion(last['ego2global_rotation']).yaw_pitch_roll[0]]
        physical_origin = list(world.ego.rear_axle.serialize())
        probe = np.asarray([[1., .2, .1], [3., -.4, -.2]])
        roundtrip = rebase_local_poses(rebase_local_poses(probe, native_origin, physical_origin),
                                       physical_origin, native_origin)
        assert np.max(np.abs(roundtrip - probe)) < 1e-8
        summary['model_native_vs_physics_heading_difference_rad'] = native_origin[2] - physical_origin[2]
        summary['frame_rebase_roundtrip_max_error'] = float(np.max(np.abs(roundtrip - probe)))
        inputs, initialization = processor._get_planner_inputs(scenario)
        planner = PDMClosedPlanner(SAMPLING, SAMPLING,
            BatchIDMPolicy(15., SPEED, 1., 1.5, 1.5, 3.), LATERAL[1:], 100.)
        planner.initialize(initialization)
        planner.compute_planner_trajectory(inputs)
        states = planner._generator._state_array
        assert states.shape == (35, 41, 11)
        candidates = relative_poses(states[:, 5:41:5, :3], world.ego.rear_axle)
        records, payload = [], {}
        for i, poses in enumerate(candidates):
            metrics, simulated, sequence = evaluate_candidate(world, cache, poses)
            physical_checks = checks(sequence, scenario.map_api, world.initial, getattr(world,'traffic_controls',None))
            good = custom_safe_recovery_gate(metrics, physical_checks)
            record = {'grid_index': i, 'metrics': metrics, 'passes_teacher_component_gate': good,
                      'ego_collision_instances': physical_checks['ego_collision_instances'],
                      'signal_assumption_passed': physical_checks['signal_assumption_passed'],
                      'metric_protocol_valid': physical_checks['metric_protocol_valid']}
            records.append(record)
            if good:
                payload[i] = (poses, simulated, sequence, physical_checks)
        assert np.array_equal(ego_state_to_state_array(world.ego), initial)
        # Native component scoring must also be invariant to other candidates.
        for index in [0, len(candidates) - 1, 0]:
            metrics, _, _ = evaluate_candidate(world, cache, candidates[index])
            assert metrics == records[index]['metrics']
        summary.update(native_component_A_B_A_metrics_equal=True, grid=GRID, candidates=records,
                       feasible_teacher_count=len(payload), native_ego_state_unchanged=True)
        if payload:
            best = min(payload, key=lambda i: (-records[i]['metrics']['raw_route_progress_m'], i))
            _, simulated, sequence, selected_checks = payload[best]
            # The teacher is the physically executed path, in model-input frame.
            executed_physical = relative_poses(simulated[5:41:5, :3], world.ego.rear_axle)
            executed_native = rebase_local_poses(executed_physical, physical_origin, native_origin)
            # Re-executing 2Hz teacher waypoints can alter the path. Qualify the
            # exact training target again against its own reactive continuation.
            target_metrics, target_simulated, target_world = evaluate_candidate(world, cache, executed_physical)
            target_checks = checks(target_world, scenario.map_api, world.initial, getattr(world,'traffic_controls',None))
            target_pass = custom_safe_recovery_gate(target_metrics, target_checks)
            summary.update(selected_grid_index=best, target_replay_metrics=target_metrics,
                           target_replay_passes_components=target_pass, teacher_qualified=target_pass)
            if target_pass:
                np.savez_compressed(args.output / 'teacher.npz', teacher=executed_native,
                    teacher_physical_frame=executed_physical, physical_rollout=target_simulated)
                (args.output / 'teacher_world.json').write_text(json.dumps(target_world) + '\n')
                summary['teacher_path'] = str((args.output / 'teacher.npz').resolve())
        summary['status'] = 'passed_snapshot_teacher_components' if summary['teacher_qualified'] else 'no_teacher_passing_current_components'
    except Exception:
        summary.update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        summary['wall_seconds'] = time.monotonic() - start
        (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
        print(json.dumps({k: v for k, v in summary.items() if k != 'candidates'}), flush=True)


if __name__ == '__main__':
    main()
