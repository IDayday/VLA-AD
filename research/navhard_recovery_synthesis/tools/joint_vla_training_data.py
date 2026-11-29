"""Small, explicit input contract for the G-first online VLA pilot."""
import json
import pickle
from pathlib import Path

import numpy as np

from c1_data_contract import CAMERAS, load_input_manifest, train_session
from vla_navigation_contract import require_public_prompt_navigation


def load_plan(path):
    plan = json.loads(Path(path).read_text())
    assert plan['schema'] == 'joint_vla_g_first_pilot_v1'
    assert plan['test_data_used'] is False and plan['formal_experiment'] is False
    optimize = set(plan['optimization_sessions'])
    holdout = set(plan['optimization_holdout_sessions'])
    assert optimize and holdout and optimize.isdisjoint(holdout)
    assert plan['arm'] in ['real_only', 'random_synthesis', 'model_selected_synthesis']
    assert plan['initialization'] == 'public_ChainFlow_stage2_navtrainval_9485'
    assert 1 <= len(plan['schedule']) <= 50
    assert plan['seed'] == 20261125 and plan['lr'] == 2e-5
    records = {}
    c1_manifests = {}
    for entry in plan['records']:
        if entry['kind'] == 'qualified_real_rehearsal':
            key = entry['manifest']
            if key not in c1_manifests:
                c1_manifests[key] = {r['key']: r for r in load_input_manifest(key)['records']}
            row = dict(c1_manifests[key][entry['key']])
            assert row['source_kind'] == 'source_real'
            row['pilot_kind'] = entry['kind']
            # The legacy exact-state manifest carries TEST exclusion at the
            # manifest/receipt level, rather than duplicating it in each row.
            row['test_data_used'] = False
            with Path(row['metadata_path']).open('rb') as f:
                require_public_prompt_navigation(pickle.load(f)[:4])
        else:
            assert entry['kind'] == 'qualified_joint_recovery'
            obs = json.loads(Path(entry['observation']).read_text())
            causal = json.loads(Path(entry['causal_check']).read_text())
            teacher = json.loads(Path(entry['teacher_summary']).read_text())
            visual = json.loads(Path(entry['visual_qualification']).read_text())
            assert obs['research_split'] == 'train' and obs['official_navtrain_membership']
            assert obs['ego_dynamics_contract_version'] == 2 and obs['future_count'] == 0
            assert causal['status'] == 'passed_CPU_causal_observation_inputs'
            assert causal['ego_body_dynamics_finite_difference_check_passed'] is True
            assert causal['test_data_used'] is False
            assert causal['DINO_poisoned_future_equal'] and causal['VLM_history_navigation_imagepath_poisoned_future_equal']
            assert Path(causal['source_observation']).resolve() == Path(entry['observation']).resolve()
            assert teacher['status'] == 'passed_snapshot_teacher_components'
            assert teacher['teacher_qualified'] and teacher['target_replay_passes_components']
            assert len(teacher['candidates']) == 35
            assert teacher['test_data_used'] is False
            assert Path(teacher['observation']).resolve() == Path(entry['observation']).resolve()
            assert Path(teacher['worlds']).resolve() == Path(obs['world_source']).resolve()
            assert teacher['takeover_step'] == obs['takeover_step']
            assert visual['status'] == 'passed_current_four_camera_visual_review'
            assert visual['test_data_used'] is False and visual['visual_review_completed'] is True
            assert visual['consumed_cameras'] == ['CAM_F0', 'CAM_B0', 'CAM_L0', 'CAM_R0']
            assert Path(visual['source_render_summary']).resolve() == Path(obs['source_render_summary']).resolve()
            assert Path(visual['world_source']).resolve() == Path(obs['world_source']).resolve()
            assert visual['unresolved_visible_dynamic_actor_count'] == 0
            assert visual['visible_signal_contradiction_found'] is False
            row = dict(obs, key=entry['key'], teacher_path=teacher['teacher_path'], pilot_kind=entry['kind'])
            assert row['key'] == obs['key']
            with Path(row['metadata_path']).open('rb') as f:
                frames = pickle.load(f)
            assert len(frames) == 4 and frames[-1]['scene_token'] == row['key']
            require_public_prompt_navigation(frames)
            render = json.loads(Path(obs['source_render_summary']).read_text())
            assert Path(render['world_source']).resolve() == Path(obs['world_source']).resolve()
            current = [r for r in render['records']
                       if r['step'] == obs['takeover_step'] and r['history_index'] == 3]
            assert len(current) == 1 and current[0]['timestamp_us'] == frames[-1]['timestamp']
            assert visual['step'] == obs['takeover_step']
            assert set(visual['image_paths']) == set(CAMERAS)
            for camera in CAMERAS:
                consumed = (Path(row['sensor_root']) / frames[-1]['cams'][camera]['data_path']).resolve()
                assert consumed.is_file()
                assert consumed == Path(current[0]['image_paths'][camera]).resolve()
                assert consumed == Path(visual['image_paths'][camera]).resolve()
            target = np.load(row['teacher_path'])['teacher']
            assert target.shape == (8, 3) and np.isfinite(target).all()
        assert row['research_split'] == 'train' and row['test_data_used'] is False
        assert row['parent_session'] in optimize and row['parent_session'] not in holdout
        assert train_session(row['parent_session'])
        assert row['noise_token'] == row['source_train_token']
        assert row['key'] not in records
        records[row['key']] = row
    assert records and all(key in records for key in plan['schedule'])
    kinds = [records[key]['pilot_kind'] for key in plan['schedule']]
    if plan['arm'] == 'real_only':
        assert set(kinds) == {'qualified_real_rehearsal'}
    else:
        assert len(kinds) % 2 == 0
        assert all(kind == ('qualified_real_rehearsal' if i % 2 == 0 else 'qualified_joint_recovery')
                   for i, kind in enumerate(kinds))
    return plan, records


def observation(model, row):
    if row['pilot_kind'] == 'qualified_real_rehearsal':
        return model.observation(row)
    with Path(row['metadata_path']).open('rb') as f:
        frames = pickle.load(f)
    result = model.history_observation(frames, Path(row['sensor_root']), row)
    import torch
    teacher = np.load(row['teacher_path'])['teacher']
    result['teacher'] = torch.tensor(teacher, dtype=torch.float32)[None]
    return result
