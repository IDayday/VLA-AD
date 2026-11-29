"""CPU causal-input check of a joint-world diagnostic observation."""
import argparse
import json
import os
import pickle
import sys
from pathlib import Path
import numpy as np
from pyquaternion import Quaternion

os.environ['CUDA_VISIBLE_DEVICES'] = ''
ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / 'repos/ChainFlow-VLA'
sys.path.insert(0, str(REPO / 'nuplan-devkit'))
sys.path.insert(0, str(REPO))
import torch
from omegaconf import OmegaConf
from navsim.agents.chainflow_vla.builders.feature_builder import ChainFlowVLAFeatureBuilder
from navsim.agents.internvl_agent import InternVLHiddenStateFeatureBuilder
from navsim.common.dataclasses import AgentInput, SensorConfig
from c1_data_contract import train_session


def main():
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument('--observation-summary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    report = json.loads(args.observation_summary.read_text())
    assert report['status'] == 'diagnostic_observation_built_pending_causal_feature_check'
    assert report['research_split'] == 'train' and train_session(report['parent_session'])
    assert report['official_navtrain_membership'] and report['test_data_used'] is False
    assert report['teacher_created'] is False and report['accepted_for_training'] is False
    assert report.get('ego_dynamics_contract_version') == 2, 'Retired absolute-yaw ego-dynamics inputs must not be reused'
    with Path(report['metadata_path']).open('rb') as stream:
        frames = pickle.load(stream)
    assert len(frames) == 4
    worlds = json.loads(Path(report['world_source']).read_text())
    sequence = worlds['branches']['route_follow']['world']
    body_errors = []
    for frame, binding in zip(frames,report['checks']):
        k = binding['step']
        state = np.asarray(sequence[k]['ego_rear_axle_state'])
        assert frame['timestamp'] == sequence[k]['timestamp_us']
        # Independent backward-only kinematic oracle: past world XY displacements, not a
        # round trip through the observation conversion being checked.
        previous,following = sequence[k-1],sequence[k]
        interval = (following['timestamp_us']-previous['timestamp_us'])/1e6
        global_velocity = (np.asarray(following['ego_rear_axle_state'][:2])-
                           np.asarray(previous['ego_rear_axle_state'][:2]))/interval
        yaw = Quaternion(frame['ego2global_rotation']).yaw_pitch_roll[0]
        rot = np.asarray([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
        finite_difference_body = global_velocity @ rot
        observed = np.asarray(frame['ego_dynamic_state'][:2])
        error = float(np.linalg.norm(observed-finite_difference_body))
        # Integrator truncation allowance scales with acceleration/turn rate.
        allowance = .2 + .1*(float(np.linalg.norm(state[5:7]))+
                            float(np.linalg.norm(state[3:5]))*abs(float(state[9])))
        assert error < allowance, (k, observed.tolist(),finite_difference_body.tolist(),error,allowance)
        body_errors.append({'step':k,'error_mps':error,'allowance_mps':allowance,
                            'observed_body_velocity':observed.tolist(),
                            'finite_difference_body_velocity':finite_difference_body.tolist()})
    cfg = OmegaConf.load(REPO / 'navsim/planning/script/config/common/agent/chainflow_vla_stage2.yaml').config
    sensors = SensorConfig(**{k: list(cfg[k]) for k in
        ['cam_f0', 'cam_l0', 'cam_l1', 'cam_l2', 'cam_r0', 'cam_r1', 'cam_r2', 'cam_b0', 'lidar_pc']})
    image_builder = ChainFlowVLAFeatureBuilder(cfg)
    vlm_builder = InternVLHiddenStateFeatureBuilder(cache_hidden_state=False, cache_mode=False)
    outputs = []
    for items in [frames, frames + [{'forbidden_future': True}] * 8]:
        inp = AgentInput.from_scene_dict_list(items, Path(report['sensor_root']), 4, sensors)
        paths = AgentInput.from_scene_dict_list(items, Path(report['sensor_root']), 4, sensors, load_image_path=True)
        outputs.append((image_builder.compute_features(inp), vlm_builder.compute_features(paths)))
    assert outputs[0][0]['image'].shape == (4, 3, 672, 1148)
    assert outputs[0][0]['ego_status'].shape == (4, 11)
    for a, b in zip(outputs[0], outputs[1]):
        assert a.keys() == b.keys()
        assert all(torch.equal(v, b[k]) and torch.isfinite(v).all() for k, v in a.items())
    assert not torch.cuda.is_initialized()
    result = {'status': 'passed_CPU_causal_observation_inputs', 'source_observation': str(args.observation_summary.resolve()),
              'DINO_image_shape': list(outputs[0][0]['image'].shape),
              'ego_status_shape': list(outputs[0][0]['ego_status'].shape),
              'DINO_poisoned_future_equal': True, 'VLM_history_navigation_imagepath_poisoned_future_equal': True,
              'history_count': 4, 'future_count': 0, 'teacher_created': False,
              'ego_dynamics_contract_version':2,'ego_body_dynamics_finite_difference_check_passed':True,
              'ego_body_velocity_checks':body_errors,
              'accepted_for_training': False, 'complete_actor_visual_consistency_qualified': False,
              'CUDA_initialized': False, 'GPU_hours': 0, 'test_data_used': False,
              'scope': 'Backward-only finite-difference validation and model input contract only; no neural VLM forward, policy inference, teacher, quality acceptance, or training'}
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
