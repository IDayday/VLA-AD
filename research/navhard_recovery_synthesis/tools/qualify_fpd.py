"""Qualify native FPD-Pro inference on real TRAIN inputs; no optimizer or scoring."""
import argparse
import json
import os
import pickle
import signal
import socket
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'repos/DrivoR'))
sys.path.insert(0, str(ROOT / 'repos/FPD-Drive'))

import torch
from omegaconf import OmegaConf
from fpd_drive.model import FPDDriveModel, load_checkpoint
from fpd_drive.navsim import _move_features
from fpd_drive.selection import select_adaptive_top8
from navsim.common.dataclasses import AgentInput, SensorConfig
from navsim.agents.drivoR.drivor_features import DrivoRFeatureBuilder

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-samples', type=int, default=1)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.max_samples < 1:
        raise ValueError('max-samples must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    summary = {'status': 'running', 'scope': 'native_inference_qualification_not_benchmark',
               'hostname': socket.gethostname(), 'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
               'optimizer_updates': 0, 'test_data_used': False, 'actual_batch_size': 1,
               'device': args.device, 'samples': []}
    def terminate(signum, frame):
        raise TimeoutError(f'Qualification terminated by signal {signum}')
    signal.signal(signal.SIGTERM, terminate)
    try:
        torch.set_num_threads(4)
        torch.manual_seed(0)
        rows = json.loads(args.manifest.read_text())['rows'][:args.max_samples]
        if not rows or any(x['source_split'] != 'navtrain' or x['stage_id'] != 0 for x in rows):
            raise ValueError('Qualification requires real navtrain observations')
        cfg = OmegaConf.load(ROOT / 'repos/FPD-Drive/configs/inference/pro_v2.yaml')
        # The public release uses stage metadata, not a learned stage predictor.
        # Replace only the token-to-stage lookup for TRAIN observations. Do not read the test split.
        cfg.evaluation.source = 'research_manifest'
        cfg.evaluation.batch_size = 1
        cfg.evaluation.device = args.device
        cfg.evaluation.dtype = 'bf16' if torch.device(args.device).type == 'cuda' else 'fp32'
        summary['dtype'] = cfg.evaluation.dtype
        cfg.evaluation.checkpoint_path = str(ROOT / 'checkpoints/fpd/pro_v2.pt')
        cfg.model.config.image_backbone.model_weights = str(ROOT / 'checkpoints/dinov2/model.safetensors')
        OmegaConf.save(cfg, args.output / 'effective_config.yaml')
        device = torch.device(args.device)
        dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
        model = FPDDriveModel(cfg)
        load_checkpoint(model, cfg.evaluation.checkpoint_path)
        model.stages = {row['token']: row['stage_id'] for row in rows}
        model.to(device=device, dtype=dtype).eval()
        sensor_cfg = SensorConfig(**{name: list(cfg.model.config[name]) for name in
             ['cam_f0','cam_l0','cam_l1','cam_l2','cam_r0','cam_r1','cam_r2','cam_b0','lidar_pc']})
        builder = DrivoRFeatureBuilder(cfg.model.config)
        capture = {}
        def hook(module, inputs, outputs):
            capture['proposals'] = inputs[0].detach().clone()
            capture['scorer_tokens'] = inputs[1].detach().clone()
            capture['logits'] = {key: value.detach().clone() for key, value in outputs[0].items()}
        handle = model.fpd_planner.scorer.register_forward_hook(hook)
        for row in rows:
            with Path(row['log_path']).open('rb') as file:
                full_log = pickle.load(file)
            index = row['current_index']
            history = full_log[index - 3:index + 1]
            assert history[-1]['token'] == row['token'] and len(history) == 4
            sensor_root = Path(row['sensor_root'])
            features = builder.compute_features(AgentInput.from_scene_dict_list(
                history, sensor_root, 4, sensor_cfg))
            # Actual source-data exclusion check: appending logged future cannot alter model input.
            with_future = builder.compute_features(AgentInput.from_scene_dict_list(
                full_log[index - 3:index + 11], sensor_root, 4, sensor_cfg))
            if not all(torch.equal(features[key], with_future[key]) for key in features):
                raise AssertionError('Future frames changed observed input')
            batch = _move_features({key: value.unsqueeze(0) for key, value in features.items()}, device, dtype)
            if device.type == 'cuda':
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            sample_start = time.monotonic()
            with torch.inference_mode(), torch.amp.autocast(
                    device_type=device.type, dtype=dtype, enabled=device.type == 'cuda'):
                selected = model(batch, [row['token']])
                exported = select_adaptive_top8(capture['logits'], capture['proposals'],
                                               [row['stage_id']], cfg.evaluation.stage_ranking_weights)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            elapsed = time.monotonic() - sample_start
            if not torch.equal(selected, exported):
                raise AssertionError('Exported score/selection path differs from native forward')
            if selected.shape != (1, 8, 3) or capture['proposals'].shape != (1, 64, 8, 3):
                raise AssertionError('Unexpected released-policy tensor layout')
            if not torch.isfinite(selected).all() or not torch.isfinite(capture['proposals']).all():
                raise AssertionError('Nonfinite trajectory')
            if not all(torch.isfinite(x).all() for x in capture['logits'].values()):
                raise AssertionError('Nonfinite scorer outputs')
            torch.save({'token': row['token'], 'stage_id': row['stage_id'],
                        'ego_status': batch['ego_status'].cpu(), 'selected': selected.cpu(),
                        'proposals': capture['proposals'].cpu(),
                        'scorer_tokens': capture['scorer_tokens'].cpu(),
                        'logits': {k: v.cpu() for k, v in capture['logits'].items()}},
                       args.output / (row['token'] + '.pt'))
            record = {'token': row['token'], 'parent_session': row['parent_session'],
                      'inference_seconds': elapsed, 'future_exclusion': True,
                      'native_selection_equal': True, 'finite': True,
                      'max_memory_allocated_bytes': torch.cuda.max_memory_allocated() if device.type == 'cuda' else None}
            summary['samples'].append(record)
            print(json.dumps(record), flush=True)
        handle.remove()
        summary['status'] = 'passed'
    except Exception:
        summary['status'] = 'failed'
        summary['traceback'] = traceback.format_exc()
        raise
    finally:
        summary['wall_seconds'] = time.monotonic() - start
        summary['gpu_hours_upper_bound'] = summary['wall_seconds'] / 3600 if args.device.startswith('cuda') else 0
        (args.output / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(json.dumps({k: v for k, v in summary.items() if k != 'samples'}), flush=True)

if __name__ == '__main__':
    main()
