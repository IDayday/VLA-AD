"""Native fixed-64 joint-state inference from public or actual pilot weights.

Each state gets the existing single-state prediction format, so physical
evaluation remains in its separate NAVSIM-v2 process. No teacher enters forward.
"""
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
from vla_navigation_contract import require_public_prompt_navigation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--trainable-checkpoint', type=Path)
    parser.add_argument('--parity-summary', type=Path)
    parser.add_argument('--allocator-cap-gib', type=int, default=12, choices=[12])
    args = parser.parse_args()
    assert socket.gethostname() in ['training-vlawm-tsinghua-zt4-worker-0', 'zhangt-tsinghua-worker-7-worker-0', 'zhangt-tsinghua-worker-4-worker-0']
    manifest = json.loads(args.manifest.read_text())
    assert manifest['schema'] == 'joint_vla_policy_inputs_v1' and manifest['test_data_used'] is False
    assert 1 <= len(manifest['rows']) <= 64
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report = {'status': 'running', 'test_data_used': False, 'optimizer_updates': 0, 'records': [],
              'trained_policy_checkpoint': str(args.trainable_checkpoint.resolve()) if args.trainable_checkpoint else None,
              'scope': 'Fixed native64/12/27 actual-pixel policy inference, no teacher, no official score or training admission.'}
    def terminate(signum, frame):
        raise TimeoutError(f'Batch policy inference terminated by signal {signum}')
    signal.signal(signal.SIGTERM, terminate)
    try:
        # Check every actual current command on CPU before reserving model
        # memory, rather than discovering a native prompt crash mid-batch.
        for entry in manifest['rows']:
            data = json.loads(Path(entry['observation']).read_text())
            with Path(data['metadata_path']).open('rb') as stream:
                require_public_prompt_navigation(pickle.load(stream))
        torch.set_num_threads(4); torch.manual_seed(20261125); torch.cuda.manual_seed_all(20261125)
        cap = args.allocator_cap_gib * 1024**3
        torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory)
        model = OnlineChainFlow()
        policy_updates = 0
        if args.trainable_checkpoint:
            saved = torch.load(args.trainable_checkpoint, map_location='cpu', weights_only=False)
            assert saved['schema'] == 'joint_vla_g_first_checkpoint_v1'
            assert saved['total_optimizer_updates'] > 0
            model.configure_recovery_training()
            model.load_trainable_state(saved['trainable_state'])
            policy_updates = saved['total_optimizer_updates']
            del saved
        model.eval()
        for parameter in model.parameters(): parameter.requires_grad_(False)
        assert model.config.proposal_num == 64 and model.config.diffusion_num_inference_steps == 12
        assert model.config.diffusion_eval_noise_seed == 27
        reference = json.loads(args.parity_summary.read_text()) if args.parity_summary else None
        if reference:
            assert args.trainable_checkpoint is None
            assert reference['status'] == 'passed' and reference['input_ego_dynamics_contract_valid']
        parity_done = False
        seen = set()
        for entry in manifest['rows']:
            path = Path(entry['observation']).resolve()
            observation = json.loads(path.read_text())
            check = json.loads(Path(entry['causal_check']).read_text())
            assert observation['key'] not in seen
            seen.add(observation['key'])
            assert observation['status'] == 'diagnostic_observation_built_pending_causal_feature_check'
            assert observation['accepted_for_training'] is False and observation['teacher_created'] is False
            assert observation['history_count'] == 4 and observation['future_count'] == 0
            assert check['status'] == 'passed_CPU_causal_observation_inputs'
            assert check['test_data_used'] is False
            assert observation['ego_dynamics_contract_version'] == check['ego_dynamics_contract_version'] == 2
            assert check['ego_body_dynamics_finite_difference_check_passed']
            assert check['DINO_poisoned_future_equal'] and check['VLM_history_navigation_imagepath_poisoned_future_equal']
            assert Path(check['source_observation']).resolve() == path
            assert observation['research_split'] == 'train' and train_session(observation['parent_session'])
            assert observation['official_navtrain_membership'] and observation['test_data_used'] is False
            with Path(observation['metadata_path']).open('rb') as stream: frames = pickle.load(stream)
            assert len(frames) == 4
            obs = model.history_observation(frames, Path(observation['sensor_root']), observation)
            assert 'teacher' not in obs
            with torch.no_grad():
                prediction, features = model(obs)
                proposals = prediction['proposals'].float().cpu().numpy()[0]
                scores = prediction['pdm_score'].float().cpu().numpy()[0]
                selected = prediction['trajectory'].float().cpu().numpy()[0]
            assert proposals.shape == (64,8,3) and scores.shape == (64,) and selected.shape == (8,3)
            assert all(np.isfinite(x).all() for x in [proposals,scores,selected])
            index = int(scores.argmax()); assert np.array_equal(selected,proposals[index])
            out = args.output / observation['key']; out.mkdir()
            prediction_path = out/'prediction.npz'
            np.savez_compressed(prediction_path,proposals=proposals,composite_scores=scores,selected=selected,selected_index=np.asarray(index))
            result = {'schema':'chainflow_joint_state_prediction_v1','status':'passed','source_observation':str(path),
                      'test_data_used':False,'optimizer_updates':0,'accepted_for_training':False,
                      'complete_actor_visual_consistency_qualified':False,
                      'ego_dynamics_contract_version':2,'input_ego_dynamics_contract_valid':True,
                      'prediction_path':str(prediction_path.resolve()),'selected_index':index,
                      'noise_token':observation['noise_token'],'source_train_token':observation['source_train_token'],
                      'policy_checkpoint':report['trained_policy_checkpoint'],'policy_total_training_updates':policy_updates,
                      'native_observation_xy_heading':[*frames[-1]['ego2global_translation'][:2],Quaternion(frames[-1]['ego2global_rotation']).yaw_pitch_roll[0]],
                      'planner_configuration':{'K':64,'DDIM_steps':12,'noise_seed':27,'selection':'native six-head composite argmax'},
                      'scope':report['scope']}
            if reference and Path(reference['source_observation']).resolve() == path:
                original = np.load(reference['prediction_path'])
                assert np.array_equal(proposals,original['proposals'])
                assert np.array_equal(scores,original['composite_scores'])
                assert np.array_equal(selected,original['selected'])
                result['public_single_state_parity_exact'] = True
                parity_done = True
            (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
            report['records'].append({'key':observation['key'],'prediction_summary':str(out/'summary.json'),'selected_index':index})
            (args.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
            print(json.dumps(report['records'][-1]),flush=True)
            del prediction,features,obs
        assert not reference or parity_done
        torch.cuda.synchronize()
        report.update(status='passed',policy_total_training_updates=policy_updates,torch_allocator_cap_bytes=cap,
                      public_single_state_parity_exact=parity_done if reference else None)
    except Exception:
        report.update(status='failed',traceback=traceback.format_exc())
        raise
    finally:
        report['wall_seconds'] = time.monotonic()-start
        if torch.cuda.is_initialized():
            report['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
            report['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        (args.output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
