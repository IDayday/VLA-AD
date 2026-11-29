"""Public VLA planning on one new joint-world diagnostic takeover image set."""
import argparse
import json
import pickle
import signal
import socket
import time
import traceback
from pathlib import Path

from chainflow_online_learning import OnlineChainFlow, torch, np
from c1_data_contract import train_session
from pyquaternion import Quaternion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--observation', type=Path, required=True)
    parser.add_argument('--causal-check', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allocator-cap-gib', type=int, default=12, choices=[12])
    args = parser.parse_args()
    assert socket.gethostname() in ['training-vlawm-tsinghua-zt4-worker-0',
        'zhangt-tsinghua-worker-7-worker-0', 'zhangt-tsinghua-worker-4-worker-0', 'training-vlawm-tsinghua-zt5-worker-0']
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    result = {'schema': 'chainflow_joint_state_prediction_v1', 'status': 'running',
        'source_observation': str(args.observation.resolve()), 'test_data_used': False,
        'optimizer_updates': 0, 'accepted_for_training': False,
        'complete_actor_visual_consistency_qualified': False,
        'scope': 'Public VLA on new joint-world diagnostic pixels; no training/official result or visual quality acceptance'}
    def terminate(signum, frame):
        raise TimeoutError(f'Joint-state prediction terminated by signal {signum}')
    signal.signal(signal.SIGTERM, terminate)
    try:
        observation = json.loads(args.observation.read_text())
        check = json.loads(args.causal_check.read_text())
        assert observation['status'] == 'diagnostic_observation_built_pending_causal_feature_check'
        assert check['status'] == 'passed_CPU_causal_observation_inputs'
        assert observation.get('ego_dynamics_contract_version') == check.get('ego_dynamics_contract_version') == 2
        assert check['ego_body_dynamics_finite_difference_check_passed']
        assert Path(check['source_observation']).resolve() == args.observation.resolve()
        assert observation['research_split'] == 'train' and train_session(observation['parent_session'])
        assert observation['official_navtrain_membership'] and observation['test_data_used'] is False
        assert observation['accepted_for_training'] is False and observation['teacher_created'] is False
        with Path(observation['metadata_path']).open('rb') as stream:
            frames = pickle.load(stream)
        assert len(frames) == 4
        torch.set_num_threads(4); torch.manual_seed(20261125); torch.cuda.manual_seed_all(20261125)
        cap = args.allocator_cap_gib * 1024**3
        torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory, 0)
        model = OnlineChainFlow().eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        obs = model.history_observation(frames, Path(observation['sensor_root']), observation)
        assert 'teacher' not in obs
        assert model.config.proposal_num == 64 and model.config.diffusion_num_inference_steps == 12
        with torch.no_grad():
            prediction, features = model(obs)
            proposals = prediction['proposals'].float().cpu().numpy()[0]
            scores = prediction['pdm_score'].float().cpu().numpy()[0]
            selected = prediction['trajectory'].float().cpu().numpy()[0]
        assert proposals.shape == (64, 8, 3) and scores.shape == (64,) and selected.shape == (8, 3)
        assert all(np.isfinite(x).all() for x in [proposals, scores, selected])
        index = int(scores.argmax())
        assert np.array_equal(selected, proposals[index])
        target = args.output / 'prediction.npz'
        np.savez_compressed(target, proposals=proposals, composite_scores=scores,
                            selected=selected, selected_index=np.asarray(index))
        torch.cuda.synchronize()
        result.update(status='passed', prediction_path=str(target.resolve()),
            ego_dynamics_contract_version=2,input_ego_dynamics_contract_valid=True,
            selected_index=index, noise_token=observation['noise_token'],
            source_train_token=observation['source_train_token'],
            native_observation_xy_heading=[*frames[-1]['ego2global_translation'][:2],
                Quaternion(frames[-1]['ego2global_rotation']).yaw_pitch_roll[0]],
            planner_configuration={'K': 64, 'DDIM_steps': 12, 'noise_seed': 27,
                'selection': 'native six-head composite argmax',
                'public_initialization': 'stage2_navtrainval_9485 plus public ReCogDrive VLM2B'},
            VLM_hidden_shape=list(features['vlm_hidden_state'].shape),
            torch_allocator_cap_bytes=cap, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved())
    except Exception:
        result.update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        result['wall_seconds'] = time.monotonic() - start
        (args.output / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
