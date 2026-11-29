"""CPU-only qualification of public ChainFlow weights and audited TRAIN images.

No policy inference, optimizer update, official TEST access or performance claim.
"""
import argparse
import json
import os
import pickle
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / 'repos/ChainFlow-VLA'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.path.insert(0, str(REPO / 'nuplan-devkit'))
    sys.path.insert(0, str(REPO))
    start = time.monotonic()
    report = {'status': 'running', 'scope': 'CPU checkpoint and observation contract only',
              'test_data_used': False, 'optimizer_updates': 0, 'gpu_inference': False}
    try:
        import numpy as np
        import torch
        from omegaconf import OmegaConf
        from navsim.agents.chainflow_vla.chainflow_vla_model import ChainFlowVLAModel
        from navsim.agents.chainflow_vla.builders.feature_builder import ChainFlowVLAFeatureBuilder
        from navsim.agents.chainflow_vla.encoders.vlm.utils.internvl_preprocess import load_image
        from navsim.common.dataclasses import AgentInput, SensorConfig
        from c1_data_contract import load_input_manifest

        torch.set_num_threads(4)
        torch.manual_seed(20261125)
        cfg = OmegaConf.load(REPO / 'navsim/planning/script/config/common/agent/chainflow_vla_stage2.yaml').config
        cfg.image_backbone.model_weights = str(ROOT / 'checkpoints/dinov2/model.safetensors')
        model = ChainFlowVLAModel(cfg)
        asset_receipt = json.loads((ROOT / 'operations/VLA_EXISTING_WEIGHT_QUALIFICATION_20261125.json').read_text())
        asset = next(x for x in asset_receipt['assets'] if x['repo'] == 'AFARI-Research/ChainFlow-VLA')
        assert asset['exact_upstream_match'] is True
        checkpoint = torch.load(asset['local_path'], map_location='cpu', weights_only=False)
        # This public release stores the agent state directly, without the
        # optional outer Lightning ``agent.`` prefix.
        prefix = '_chainflow_vla_model.'
        raw = checkpoint['state_dict']
        assert raw and all(k.startswith(prefix) for k in raw), 'Unaccounted checkpoint keys'
        state = {k[len(prefix):]: v for k, v in raw.items()}
        model.load_state_dict(state, strict=True)
        assert all(torch.equal(v, state[k]) for k, v in model.state_dict().items())
        report['checkpoint'] = asset
        report['state_tensor_count'] = len(state)
        report['strict_load'] = True
        report['loaded_values_exact'] = True
        report['parameter_count'] = sum(p.numel() for p in model.parameters())
        report['native_trainable_parameter_count'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        report['source_commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
        report['release_settings'] = {k: OmegaConf.to_container(cfg[k]) if OmegaConf.is_config(cfg[k]) else cfg[k]
            for k in ['proposal_num', 'num_poses', 'full_history_status', 'image_size',
                      'diffusion_num_inference_steps', 'diffusion_eval_noise_seed',
                      'diffusion_vlm_hidden_dim', 'scorer_use_serial_vlm_context']}
        manifest = load_input_manifest(ROOT / 'data/manifests/c1_source7cb_state_inputs_v1.json')
        rows = [next(r for r in manifest['records'] if r['source_kind'] == 'source_real'),
                min((r for r in manifest['records'] if r['source_kind'] == 'shifted_render'),
                    key=lambda r: r['lateral_offset_m'])]
        builder = ChainFlowVLAFeatureBuilder(cfg)
        sensor_keys = ['cam_f0', 'cam_l0', 'cam_l1', 'cam_l2', 'cam_r0', 'cam_r1', 'cam_r2', 'cam_b0', 'lidar_pc']
        sensors = SensorConfig(**{k: list(cfg[k]) for k in sensor_keys})
        observations = []
        images = []
        for row in rows:
            with Path(row['metadata_path']).open('rb') as f:
                frames = pickle.load(f)
            def build(items):
                return builder.compute_features(AgentInput.from_scene_dict_list(items, Path(row['sensor_root']), 4, sensors))
            features = build(frames[:4])
            poisoned = build(frames[:4] + [{'forbidden_future': True}] * 8)
            assert all(torch.equal(v, poisoned[k]) for k, v in features.items())
            assert features['image'].shape == (4, 3, 672, 1148)
            assert features['ego_status'].shape == (4, 11)
            assert all(torch.isfinite(v).all() for v in features.values())
            # VLM uses its native front image, not the DINO-resized tensor.
            paths = AgentInput.from_scene_dict_list(frames[:4], Path(row['sensor_root']), 4, sensors, load_image_path=True)
            front = Path(paths.cameras[-1].cam_f0.image)
            vlm_patches = load_image(str(front), input_size=448, max_num=12, use_thumbnail=True)
            assert vlm_patches.ndim == 4 and tuple(vlm_patches.shape[1:]) == (3, 448, 448)
            teacher = np.load(row['teacher_path'])['teacher']
            assert teacher.shape == (8, 3) and np.isfinite(teacher).all()
            observations.append({'key': row['key'], 'split': row['research_split'],
                'source_kind': row['source_kind'], 'image_shape': list(features['image'].shape),
                'ego_status_shape': list(features['ego_status'].shape), 'vlm_front_image': str(front),
                'vlm_patch_shape_max12': list(vlm_patches.shape),
                'poisoned_future_features_equal': True, 'teacher_shape': list(teacher.shape)})
            images.append(features['image'])
        assert not torch.equal(images[0], images[1]), 'Real and shifted render must be distinct'
        report['observations'] = observations
        report['camera_mean_abs_input_change'] = (images[0] - images[1]).abs().mean(dim=(1,2,3)).tolist()
        report['vlm_max_patches_note'] = '12 matches the pinned cache script and agent config; published-cache numerical parity remains untested.'
        report['cuda_initialized'] = torch.cuda.is_initialized()
        assert not report['cuda_initialized']
        report['status'] = 'passed_cpu_only'
    except Exception:
        report.update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        report['wall_seconds'] = time.monotonic() - start
        (args.output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
