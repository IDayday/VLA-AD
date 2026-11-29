"""Restore an actual selected VLA action prefix and save its new joint state.

TRAIN acquisition only. No traffic reinitialization, new pixels, teacher or
optimizer update is implied by a physically qualified takeover prefix.
"""
import argparse
import copy
import hashlib
import json
import pickle
import time
import traceback
from pathlib import Path

from joint_world import load_world_checkpoint, world_frame, np, ego_state_to_state_array
from qualify_joint_traffic import source, checks, S4, PDMSimulator


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rule', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    summary = {'status': 'running', 'test_data_used': False, 'GPU_hours': 0,
               'accepted_for_training': False, 'optimizer_updates': 0,
               'acquisition_rule': str(args.rule.resolve()),
               'scope': 'Model-action-conditioned saved takeover, not accepted pixels/teacher or recovery-training efficacy.'}
    try:
        rule = json.loads(args.rule.read_text())
        assert rule['test_data_used'] is False and rule['accepted_for_training'] is False
        physics_path = Path(rule['source_physics_summary'])
        physics = json.loads(physics_path.read_text())
        prediction_path = Path(physics['prediction_summary'])
        prediction = json.loads(prediction_path.read_text())
        teacher_path = Path(physics['teacher_summary'])
        parent_teacher = json.loads(teacher_path.read_text())
        parent_worlds_path = Path(parent_teacher['worlds'])
        parent = json.loads(parent_worlds_path.read_text())
        checkpoint_path = Path(rule['source_world_state'])
        assert checkpoint_path.resolve() == Path(parent_teacher['checkpoint']).resolve()
        assert prediction['status'] == physics['status'] == 'passed'
        assert prediction.get('ego_dynamics_contract_version') == 2 and prediction['input_ego_dynamics_contract_valid']
        assert prediction['optimizer_updates'] == 0 and prediction['test_data_used'] is False
        assert Path(prediction['source_observation']).resolve() == Path(parent_teacher['observation']).resolve()
        obs = json.loads(Path(prediction['source_observation']).read_text())
        # The rendered observation and teacher use different world files; the
        # binding is admissible only if every saved state of their full prefix
        # is exactly identical and both are the same declared train source.
        rendered_parent = json.loads(Path(obs['world_source']).read_text())
        assert obs['takeover_step'] == parent['takeover_step'] == 25
        assert rendered_parent['source_row']['source_train_token'] == parent['source_row']['source_train_token'] == '62c1b2b3e013541a'
        assert rendered_parent['test_data_used'] is False and parent['test_data_used'] is False
        assert rendered_parent['branches']['route_follow']['world'][:26] == parent['branches']['route_follow']['world'][:26]
        assert parent_teacher.get('physical_to_observation_rebase_roundtrip_error') == 0.0
        selected = prediction['selected_index']
        assert selected == physics['selected_index'] == rule['selected_candidate_index']
        row = parent['source_row']
        assert row['source_train_token'] == prediction['source_train_token'] == obs['source_train_token']
        selected_path = physics_path.parent / f'candidate_{selected:02d}_world.json'
        saved = json.loads(selected_path.read_text())
        world = load_world_checkpoint(checkpoint_path)
        old_step = world.step
        takeover = int(round(rule['proposed_new_takeover_global_seconds'] * 10))
        assert old_step < takeover <= old_step + 40 and takeover % 5 == 0
        # This future collision belongs to an approximate full continuation.
        # It is used only by the predeclared TRAIN sampling rule, not as truth.
        first_collision = min(c['step'] for c in physics['records'][selected]['ego_collision_instances'])
        assert first_collision == rule['selected_first_collision_global_step']
        latest = 5 * ((first_collision - 5) // 5)
        if rule.get('selection_mode') == 'teacher_feasibility_backtrack':
            assert rule['backtrack_from_takeover_step'] == latest
            assert rule['backtrack_steps'] == 10 and takeover == latest - 10
            negative_path = Path(rule['source_teacher_infeasibility_summary'])
            assert digest(negative_path) == rule['source_teacher_infeasibility_sha256']
            negative = json.loads(negative_path.read_text())
            assert negative['status'] == 'no_teacher_passing_current_components'
            assert negative['feasible_teacher_count'] == 0 and negative['takeover_step'] == latest - 5
            assert Path(negative['checkpoint']).resolve() != checkpoint_path.resolve()
            acquired_parent = json.loads(Path(negative['worlds']).read_text())
            assert Path(acquired_parent['acquisition_provenance']['parent_checkpoint']).resolve() == checkpoint_path.resolve()
            assert acquired_parent['acquisition_provenance']['selected_candidate_index'] == selected
        else:
            assert takeover == latest
        assert rule['future_teacher_horizon_seconds'] == 4
        end = takeover + 40
        assert end == round(rule['required_new_logged_support_until_global_seconds'] * 10)
        assert saved[0]['step'] == old_step and len(saved) == 41
        objects, ids = world.snapshot_objects(old_step)
        assert world_frame(world.ego, objects, old_step, ids) == saved[0]
        assert parent['branches']['route_follow']['world'][old_step] == saved[0]
        old_length = len(world.logged)
        old_replay = pickle.dumps(world.logged)
        old_manager = pickle.dumps(world.manager)
        old_times = [t.time_us for t in world.times]
        # Re-read at least the already held replay horizon before checking
        # that every existing timestamp and logged entry stays unchanged.
        horizon = max((end + 9) // 10, (old_length - 1 + 9) // 10)
        _, scenario, _, extended_times, extended_logged, desired = source(row, horizon_seconds=horizon)
        assert [t.time_us for t in extended_times[:old_length]] == old_times
        # Keep even the final old replay entry intact. Only unseen future
        # support is appended; interpolation must not retcon old membership.
        world.logged.extend(extended_logged[old_length:])
        world.times.extend(extended_times[old_length:])
        control_summary = None
        if getattr(world,'traffic_controls',None) is not None:
            from source_traffic_lights import canonical_source_control_schedule
            extended_controls, control_summary = canonical_source_control_schedule(scenario,10*horizon)
            assert world.traffic_controls == extended_controls[:old_length]
            world.traffic_controls.extend(extended_controls[old_length:])
        assert pickle.dumps(world.logged[:old_length]) == old_replay
        assert pickle.dumps(world.manager) == old_manager
        assert len(world.logged) == len(world.times) >= end + 1
        common = copy.deepcopy(parent['branches']['route_follow']['world'][:old_step + 1])
        for expected in saved[1:takeover - old_step + 1]:
            actual = world.advance(np.asarray(expected['ego_rear_axle_state']))
            assert actual == expected, f"Selected prefix changed at step {expected['step']}"
            common.append(actual)
        assert world.step == takeover and len(common) == takeover + 1
        prefix_checks = checks(common, scenario.map_api, world.initial,getattr(world,'traffic_controls',None))
        assert prefix_checks['metric_protocol_valid'] and not prefix_checks['ego_collision_instances']
        checkpoint = pickle.dumps(world)
        checkpoint_out = args.output / 'takeover_world.pkl'
        checkpoint_out.write_bytes(checkpoint)
        initial = ego_state_to_state_array(world.ego)
        targets = {'route_follow': desired[takeover:end + 1].copy()}
        brake = targets['route_follow'].copy()
        t = np.arange(41) * .1
        speed = max(float(np.linalg.norm(initial[3:5])), .1)
        query = takeover + 10 * np.maximum(0, t - np.minimum(t, speed / 2.) ** 2 / speed)
        query[t > speed / 2.] = takeover + 10 * speed / 4.
        for col in range(11):
            values = np.unwrap(desired[:, col]) if col == 2 else desired[:, col]
            brake[:, col] = np.interp(query, np.arange(len(desired)), values)
        targets['brake_2mps2_timewarp'] = brake
        branches = {}
        for name, target in targets.items():
            branch = pickle.loads(checkpoint)
            target[0] = initial
            physical = PDMSimulator(S4).simulate_proposals(target[None], branch.ego)[0]
            sequence = copy.deepcopy(common)
            sequence.extend(branch.advance(state) for state in physical[1:])
            assert len(sequence) == end + 1 and sequence[:takeover + 1] == common
            branches[name] = {'world': sequence, 'checks': checks(sequence, scenario.map_api, world.initial,getattr(world,'traffic_controls',None))}
        worlds_path = args.output / 'worlds.json'
        state_id = parent.get('state_id',row['scene_id'])+'__acquired_'+physics_path.parent.parent.name+f'_t{takeover / 10:g}'
        result = {'status': 'component_rollout_completed', 'scene_id': row['scene_id'], 'state_id':state_id,'source_row': row,
                  'test_data_used': False, 'accepted_for_training': False, 'teacher_qualified': False,
                  'current_model_used': True, 'takeover_step': takeover, 'branches': branches,
                  'traffic_control_protocol':parent.get('traffic_control_protocol','empty_controls_signal_free_only'),
                  'source_traffic_control_schedule':control_summary,
                  'takeover_prefix_checks': prefix_checks, 'initial_IDM_snap': parent.get('initial_IDM_snap'),
                  'initial_IDM_actor_ids': parent.get('initial_IDM_actor_ids'),
                  'initial_IDM_provenance_scope': 'Absent source fields retained as null; do not infer initial IDM membership or snap from this report. Scripted lead until t2.5, native IDM afterwards.',
                  'acquisition_provenance': {'prediction_summary': str(prediction_path.resolve()),
                      'prediction_summary_sha256': digest(prediction_path), 'selected_candidate_index': selected,
                      'selected_physical_world': str(selected_path.resolve()), 'selected_world_sha256': digest(selected_path),
                      'parent_worlds': str(parent_worlds_path.resolve()), 'parent_checkpoint': str(checkpoint_path.resolve()),
                      'parent_checkpoint_sha256': digest(checkpoint_path), 'rule': str(args.rule.resolve()),
                      'rule_sha256': digest(args.rule), 'old_takeover_step': old_step,
                      'exact_saved_action_prefix_replayed': True, 'manager_reinitialized': False,
                      'existing_replay_unchanged': True, 'original_replay_entries': old_length,
                      'extended_replay_entries': len(world.logged), 'past_manager_unchanged_on_extension': True},
                  'scope': 'One native VLA-selected action prefix produces this takeover. Reference future branches are diagnostics; each teacher/candidate needs independent actual-corridor qualification.'}
        worlds_path.write_text(json.dumps(result, allow_nan=False) + '\n')
        summary.update(status='passed_model_action_prefix_acquisition', takeover_step=takeover,
                       worlds=str(worlds_path.resolve()), checkpoint=str(checkpoint_out.resolve()),
                       history_steps=list(range(takeover - 15, takeover + 1, 5)),
                       exact_saved_action_prefix_replayed=True, manager_reinitialized=False,
                       existing_replay_unchanged=True,
                       signal_qualified_collision_free_prefix=prefix_checks['signal_assumption_passed'],
                       declared_protocol_qualified_collision_free_prefix=prefix_checks['metric_protocol_valid'],
                       future_reference_checks={n: b['checks'] for n,b in branches.items()})
    except Exception:
        summary.update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        summary['wall_seconds'] = time.monotonic() - start
        (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
        print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
