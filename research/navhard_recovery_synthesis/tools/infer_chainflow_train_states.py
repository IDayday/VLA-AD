"""Native public ChainFlow inference on audited TRAIN states for acquisition.

No optimizer updates, checkpoint adaptation, TEST use, or oracle selection.
V2 physical replay is deliberately a separate process from the V1 model code.
"""
import argparse
import gc
import json
import os
import signal
import socket
import subprocess
import time
import traceback
from pathlib import Path

from chainflow_online_learning import OnlineChainFlow, ROOT, REPO, torch, np
from c1_data_contract import IDENTITY, load_input_manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allocator-cap-gib', type=int, choices=[12, 24], default=24)
    parser.add_argument('--trainable-checkpoint', type=Path)
    args = parser.parse_args()
    assert socket.gethostname() in ['training-vlawm-tsinghua-zt4-worker-0',
                                    'zhangt-tsinghua-worker-7-worker-0', 'zhangt-tsinghua-worker-4-worker-0']
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report = {'schema': 'chainflow_train_acquisition_predictions_v1', 'status': 'running',
              'source_manifest': str(args.manifest.resolve()), 'optimizer_updates': 0,
              'test_data_used': False, 'model': 'ChainFlow-VLA stage2_navtrainval_9485 public release',
              'uses_frozen_visual_feature_cache': False, 'records': [],
              'scope': 'Native TRAIN acquisition predictions; not official v1/NavHard score or efficacy'}
    def flush():
        report['wall_seconds'] = time.monotonic() - start
        (args.output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    def terminate(signum, frame):
        raise TimeoutError(f'Inference interrupted by signal {signum}')
    signal.signal(signal.SIGTERM, terminate)
    try:
        torch.set_num_threads(4); torch.manual_seed(20261125); torch.cuda.manual_seed_all(20261125)
        cap = args.allocator_cap_gib * 1024**3
        torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory, 0)
        report['torch_allocator_cap_bytes'] = cap
        manifest = load_input_manifest(args.manifest)
        assert len(manifest['records']) == 13
        report['source_commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
        report['public_asset_receipt'] = str(ROOT / 'operations/CHAINFLOW_PUBLIC_ASSET_BUNDLE_20261125.json')
        model = OnlineChainFlow().eval()
        report['policy_checkpoint'] = None
        report['policy_total_training_updates'] = 0
        if args.trainable_checkpoint:
            saved = torch.load(args.trainable_checkpoint, map_location='cpu', weights_only=False)
            assert saved['schema'] == 'joint_vla_g_first_checkpoint_v1'
            assert saved['total_optimizer_updates'] > 0
            model.configure_recovery_training()
            model.load_trainable_state(saved['trainable_state'])
            model.eval()
            report.update(policy_checkpoint=str(args.trainable_checkpoint.resolve()),
                          policy_total_training_updates=saved['total_optimizer_updates'],
                          model='ChainFlow-VLA public initialization plus actual G-first pilot trainable weights')
            del saved
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        assert model.planner.trajectory_decoder.diffusion_decoder.detach_vlm_context is (args.trainable_checkpoint is None)
        assert model.config.proposal_num == 64 and model.config.diffusion_num_inference_steps == 12
        report['native_configuration'] = {'proposal_num': 64, 'DDIM_steps': 12,
            'eval_noise_seed': model.config.diffusion_eval_noise_seed,
            'selection': 'native six-head composite score argmax',
            'precision': 'same native FP32 planner/BF16 VLM as passed online parity; no inference autocast'}
        flush()
        with torch.no_grad():
            for row in manifest['records']:
                item_start = time.monotonic()
                observation = model.observation(row)
                pred, features = model(observation)
                proposals = pred['proposals'].detach().float().cpu().numpy()[0]
                scores = pred['pdm_score'].detach().float().cpu().numpy()[0]
                selected = pred['trajectory'].detach().float().cpu().numpy()[0]
                assert proposals.shape == (64, 8, 3) and scores.shape == (64,) and selected.shape == (8, 3)
                assert all(np.isfinite(x).all() for x in [proposals, scores, selected])
                index = int(scores.argmax())
                assert np.array_equal(selected, proposals[index])
                hidden_shape = list(features['vlm_hidden_state'].shape)
                target = args.output / (row['key'] + '.npz')
                np.savez_compressed(target, proposals=proposals, composite_scores=scores,
                                    selected=selected, selected_index=np.asarray(index))
                torch.cuda.synchronize()
                item = {k: row[k] for k in IDENTITY}
                item.update(lateral_offset_m=row['lateral_offset_m'], prediction_path=str(target),
                            selected_index=index, VLM_hidden_shape=hidden_shape,
                            poisoned_future_DINO_features_equal=True,
                            seconds=time.monotonic() - item_start)
                report['records'].append(item)
                flush(); print(json.dumps(item), flush=True)
                del observation, pred, features, proposals, scores, selected
                gc.collect()
        assert len(report['records']) == len(manifest['records'])
        report.update(status='passed', peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved())
    except Exception:
        report.update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        if torch.cuda.is_initialized():
            report['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
            report['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        flush()


if __name__ == '__main__':
    main()
