"""Native frozen FPD representations for explicitly qualified new TRAIN states."""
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

from c1_data_contract import ROOT, RELEASE_SHA256, IDENTITY, load_input_manifest, sha256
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
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    start = time.monotonic()
    manifest = load_input_manifest(args.manifest)
    manifest_sha = sha256(args.manifest)
    assert sha256(ROOT / 'checkpoints/fpd/pro_v2.pt') == RELEASE_SHA256
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {'status': 'running', 'schema': 'c1_frozen_cache_v1',
        'source_manifest': str(args.manifest), 'input_manifest_sha256': manifest_sha,
        'release_checkpoint_sha256': RELEASE_SHA256,
        'hostname': socket.gethostname(), 'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'optimizer_updates': 0, 'test_data_used': False, 'records': [],
        'scope': 'Exact qualified TRAIN states; no metric labels, selection or optimizer updates'}
    def terminate(signum, frame):
        raise TimeoutError(f'Cache interrupted by signal {signum}')
    signal.signal(signal.SIGTERM, terminate)
    try:
        torch.set_num_threads(4)
        torch.manual_seed(0)
        device, dtype = torch.device('cuda'), torch.bfloat16
        cfg = OmegaConf.load(ROOT / 'repos/FPD-Drive/configs/inference/pro_v2.yaml')
        cfg.evaluation.source = 'research_manifest'
        cfg.evaluation.batch_size = 1
        cfg.evaluation.device = 'cuda'
        cfg.evaluation.dtype = 'bf16'
        cfg.evaluation.checkpoint_path = str(ROOT / 'checkpoints/fpd/pro_v2.pt')
        cfg.model.config.image_backbone.model_weights = str(ROOT / 'checkpoints/dinov2/model.safetensors')
        OmegaConf.save(cfg, args.output / 'effective_config.yaml')
        model = FPDDriveModel(cfg)
        load_checkpoint(model, cfg.evaluation.checkpoint_path)
        model.to(device=device, dtype=dtype).eval()
        model.stages = {}
        builder = DrivoRFeatureBuilder(cfg.model.config)
        sensors = SensorConfig(**{k: list(cfg.model.config[k]) for k in
            ['cam_f0', 'cam_l0', 'cam_l1', 'cam_l2', 'cam_r0', 'cam_r1', 'cam_r2', 'cam_b0', 'lidar_pc']})
        capture = {}
        def scene_hook(module, inputs, kwargs):
            capture['scene_features'] = kwargs['scene_features'].detach().clone()
        def proposals_hook(module, inputs, outputs):
            capture['base_proposals'] = outputs['proposals'].detach().clone()
        def score_hook(module, inputs, outputs):
            capture['proposals'] = inputs[0].detach().clone()
            capture['logits'] = {k: v.detach().clone() for k, v in outputs[0].items()}
        handles = [model.fpd_planner.register_forward_pre_hook(scene_hook, with_kwargs=True),
                   model.fpd_planner.register_forward_hook(proposals_hook),
                   model.fpd_planner.scorer.register_forward_hook(score_hook)]
        for row in manifest['records']:
            item_start = time.monotonic()
            frames = pickle.load(open(row['metadata_path'], 'rb'))
            sensor_root = Path(row['sensor_root'])
            def features_for(items):
                return builder.compute_features(AgentInput.from_scene_dict_list(items, sensor_root, 4, sensors))
            features = features_for(frames[:4])
            full_features = features_for(frames)
            poison_features = features_for(frames[:4] + [{'forbidden_future': True}] * 8)
            assert features.keys() == full_features.keys() == poison_features.keys()
            assert all(torch.equal(v, full_features[k]) and torch.equal(v, poison_features[k])
                       and torch.isfinite(v).all() for k, v in features.items())
            assert features['image'].shape == (4, 3, 672, 1148)
            batch = _move_features({k: v.unsqueeze(0) for k, v in features.items()}, device, dtype)
            # All interventions on a source use the same deterministic initial
            # DDIM noise. This token is not a network feature; retain the actual
            # state token separately for geometry and provenance joins.
            model.stages[row['noise_token']] = row['stage_id']
            capture.clear()
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode(), torch.amp.autocast('cuda', dtype=dtype):
                selected = model(batch, [row['noise_token']])
                replay = select_adaptive_top8(capture['logits'], capture['proposals'],
                                             [row['stage_id']], cfg.evaluation.stage_ranking_weights)
            torch.cuda.synchronize()
            assert torch.equal(selected, replay)
            assert capture['scene_features'].shape == (1, 64, 256)
            assert capture['proposals'].shape == capture['base_proposals'].shape == (1, 64, 8, 3)
            assert selected.shape == (1, 8, 3) and batch['ego_status'].shape == (1, 4, 11)
            tensors = {k: v.cpu() for k, v in capture.items() if k != 'logits'}
            tensors.update(ego_status=batch['ego_status'].cpu(), selected=selected.cpu(),
                           logits={k: v.cpu() for k, v in capture['logits'].items()})
            assert all(torch.isfinite(v).all() for v in tensors.values() if isinstance(v, torch.Tensor))
            assert all(torch.isfinite(v).all() for v in tensors['logits'].values())
            identity = {k: row[k] for k in IDENTITY}
            output = args.output / (row['key'] + '.pt')
            torch.save(dict(tensors, **identity, input_manifest_sha256=manifest_sha,
                            release_checkpoint_sha256=RELEASE_SHA256), output)
            record = dict(identity, path=str(output), sha256=sha256(output),
                seconds=time.monotonic()-item_start, native_selection_equal=True,
                complete_and_poisoned_future_equal=True, peak_allocated_bytes=torch.cuda.max_memory_allocated())
            summary['records'].append(record)
            print(json.dumps(record), flush=True)
        for handle in handles:
            handle.remove()
        assert {r['key'] for r in summary['records']} == {r['key'] for r in manifest['records']}
        summary['status'] = 'passed'
    except Exception:
        summary.update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        summary['wall_seconds'] = time.monotonic() - start
        (args.output / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(json.dumps({k: v for k, v in summary.items() if k != 'records'}), flush=True)


if __name__ == '__main__':
    main()
