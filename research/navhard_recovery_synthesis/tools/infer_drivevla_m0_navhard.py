"""Inference-only M0 Base on observation-only NAVSIM v2 exports."""
import argparse
import json
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from smoke_drivevla_m0_navhard import ROOT, REPO, torch, instantiate, OmegaConf

CHECKPOINT = '/mnt/project/DriveVLA-M0-modelscope/best-epoch_26-step_174312.server_merged.ckpt'

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--observations', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--shard-count', type=int, default=1)
    p.add_argument('--exclude-summary', type=Path)
    args = p.parse_args()
    source = json.loads(args.observations.read_text())
    assert source['schema'] == 'navhard_observation_only_v1' and source['status'] == 'passed'
    assert 0 <= args.shard_index < args.shard_count and args.limit >= 0
    rows = source['records'][args.shard_index::args.shard_count]
    if args.exclude_summary:
        previous = json.loads(args.exclude_summary.read_text())
        assert previous['status'] == 'passed' and previous['source'] == str(args.observations.resolve())
        assert previous['model_variant'] == 'DriveVLA-M0 Base with native trajectory output compatibility adapter'
        assert previous['optimizer_updates'] == 0 and previous['uses_test_for_training'] is False
        keys = {(x['stage'], x['token']) for x in previous['records']}
        assert len(keys) == len(previous['records']) and all(Path(x['path']).is_file() for x in previous['records'])
        rows = [r for r in rows if (r['stage'], r['token']) not in keys]
    if args.limit:
        rows = rows[:args.limit]
    assert rows
    args.output.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'source': str(args.observations.resolve()), 'records': [],
              'uses_test_for_baseline_selection': True, 'uses_test_for_training': False, 'optimizer_updates': 0,
              'model_variant': 'DriveVLA-M0 Base with native trajectory output compatibility adapter',
              'source_commit': '7fabe160fc9bb41f9278845b36d457bf871f697a',
              'checkpoint_sha256': '7f7ce61b9492936d9af15c7bb68dc57d53c6629fccd23ac5ae530058286a807d',
              'expected_records': len(rows), 'shard_index': args.shard_index, 'shard_count': args.shard_count}
    started = time.monotonic()
    try:
        torch.set_num_threads(4); torch.manual_seed(20261125); torch.cuda.manual_seed_all(20261125)
        torch.cuda.set_per_process_memory_fraction(16 * 1024**3 / torch.cuda.get_device_properties(0).total_memory, 0)
        cfg = OmegaConf.load(REPO/'configs/base_model_navtest.yaml')
        cfg.checkpoint_path = CHECKPOINT
        cfg.vlm_config.vlm_path = '/mnt/project/DriveVLA-M0-models/InternVL3-2B'
        cfg.action_head_config.image_backbone.model_weights = str(ROOT/'checkpoints/dinov2/model.safetensors')
        agent = instantiate(cfg); agent.initialize(); agent.to('cuda'); agent.eval()
        agent.feature_builders = agent.get_feature_builders(); agent.evaluation = True
        with torch.inference_mode():
            for row in rows:
                statuses = [SimpleNamespace(**{k: np.asarray(v) for k, v in e.items()}) for e in row['ego_statuses']]
                command = statuses[-1].driving_command
                assert command.shape == (4,) and np.isin(command, [0, 1]).all() and command.sum() == 1
                front = SimpleNamespace(image=row['cameras']['cam_f0']['image_path'])
                obs = SimpleNamespace(ego_statuses=statuses, cameras=[None, None, None, SimpleNamespace(cam_f0=front)])
                features = {}
                for builder in agent.feature_builders: features.update(builder.compute_features(obs))
                features = {k: v.unsqueeze(0) if isinstance(v, torch.Tensor) else v for k, v in features.items()}
                poses = agent.forward(features)['trajectory'].detach().float().cpu().squeeze(0).numpy()
                assert poses.shape == (8, 3) and np.isfinite(poses).all()
                dest = args.output/(row['stage']+'_'+row['token']+'.npz')
                np.savez_compressed(dest, trajectory=poses)
                report['records'].append({'token': row['token'], 'stage': row['stage'], 'path': str(dest.resolve()),
                                          'unknown_command': bool(command[3])})
                if len(report['records']) % 50 == 0:
                    report['wall_seconds'] = time.monotonic() - started
                    (args.output/'summary.partial.json').write_text(json.dumps(report, indent=2)+'\n')
                    print(json.dumps({'completed': len(report['records']), 'total': len(rows), 'wall_seconds': report['wall_seconds']}), flush=True)
        report['status'] = 'passed' if len(report['records']) == len(rows) else 'failed'
        report['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
        report['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
    except Exception:
        report['status'] = 'failed'; report['traceback'] = traceback.format_exc()
    report['wall_seconds'] = time.monotonic() - started
    (args.output/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'status': report['status'], 'count': len(report['records']), 'wall_seconds': report['wall_seconds'],
                      'traceback': report.get('traceback')}), flush=True)
    if report['status'] != 'passed': raise SystemExit(1)

if __name__ == '__main__': main()
