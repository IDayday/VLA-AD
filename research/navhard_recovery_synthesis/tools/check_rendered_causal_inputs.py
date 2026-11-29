"""CPU check of actual FPD feature construction on new rendered histories."""
import argparse
import copy
import hashlib
import json
import os
import pickle
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from cache_fpd_inputs import ROOT, DrivoRFeatureBuilder, SensorConfig, AgentInput, OmegaConf, torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--qualification', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    assert not args.output.exists()
    report = json.loads(args.qualification.read_text())
    assert report['status'] == 'passed' and report['test_data_used'] is False
    cfg = OmegaConf.load(ROOT / 'repos/FPD-Drive/configs/inference/pro_v2.yaml')
    builder = DrivoRFeatureBuilder(cfg.model.config)
    sensors = SensorConfig(**{k: list(cfg.model.config[k]) for k in
        ['cam_f0', 'cam_l0', 'cam_l1', 'cam_l2', 'cam_r0', 'cam_r1', 'cam_r2', 'cam_b0', 'lidar_pc']})
    torch.set_num_threads(2)
    results = []
    for row in report['records']:
        if not row.get('metadata_teacher_qualified'):
            continue
        frames = pickle.load(open(ROOT / row['metadata_path'], 'rb'))
        assert len(frames) == 12
        sensor_root = Path(row.get('sensor_root', '/unused'))
        causal = builder.compute_features(AgentInput.from_scene_dict_list(frames[:4], sensor_root, 4, sensors))
        full = builder.compute_features(AgentInput.from_scene_dict_list(frames, sensor_root, 4, sensors))
        poisoned = copy.deepcopy(frames[:4]) + [{'forbidden_future': 'Must never be read'} for _ in range(8)]
        poisoned_features = builder.compute_features(AgentInput.from_scene_dict_list(poisoned, sensor_root, 4, sensors))
        assert set(causal) == set(full) == set(poisoned_features)
        assert all(torch.isfinite(value).all() for value in causal.values())
        assert all(torch.equal(causal[k], full[k]) and torch.equal(causal[k], poisoned_features[k]) for k in causal)
        assert tuple(causal['image'].shape) == (4, 3, 672, 1148)
        results.append({'key': row['key'], 'feature_shapes': {k: list(v.shape) for k, v in causal.items()},
                        'complete_vs_history_equal': True, 'poisoned_future_equal': True,
                        'status': 'passed', 'full_history_status': bool(cfg.model.config.get('full_history_status', False))})
    assert results
    args.output.write_text(json.dumps({'status': 'passed', 'records': results, 'gpu_hours': 0,
        'source_qualification': str(args.qualification.resolve()),
        'source_qualification_sha256': hashlib.sha256(args.qualification.read_bytes()).hexdigest(),
        'model_forward_or_optimizer_calls': 0, 'test_data_used': False,
        'scope': 'Pinned FPD release feature input causality, not visual fidelity or training acceptance'}, indent=2))
    print(json.dumps({'status': 'passed', 'records': len(results), 'gpu_hours': 0}))


if __name__ == '__main__':
    main()
