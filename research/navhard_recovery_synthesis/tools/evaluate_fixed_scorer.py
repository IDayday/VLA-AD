"""Qualify exact native S-only inference reuse on TRAIN-derived causal caches.

This engineering path never opens metric labels, future supervision or official
test inputs. Frozen checkpoint state and cache configuration must match release.
"""
import argparse
import hashlib
import json
import signal
import time
import traceback
from pathlib import Path

from train_recovery import ROOT, SCORER_PREFIXES, cached_inference
from train_recovery import FPDDriveModel, load_checkpoint, OmegaConf, torch


def frozen_fingerprints(model):
    result = {}
    for name, value in model.state_dict().items():
        if name.startswith(SCORER_PREFIXES):
            continue
        value = value.detach().cpu().contiguous()
        result[name] = (str(value.dtype), tuple(value.shape),
                       hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cache-summary', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--split', choices=['train', 'dev'], default='dev')
    p.add_argument('--max-records', type=int, default=8)
    args = p.parse_args()
    assert 1 <= args.max_records <= 180, 'Engineering qualification, no official evaluation'
    source = json.loads(args.cache_summary.read_text())
    assert source['status'] == 'passed' and source['test_data_used'] is False
    assert source['optimizer_updates'] == 0
    source_manifest = json.loads(Path(source['source_manifest']).read_text())
    assert all(r['source_split'] == 'navtrain' for r in source_manifest['rows'])
    records = [r for r in source['records'] if r['research_split'] == args.split][:args.max_records]
    assert len(records) == args.max_records
    assert len({r['key'] for r in records}) == len(records)
    manifest_rows = {r['scene_id']: r for r in source_manifest['rows']}
    assert len(manifest_rows) == len(source_manifest['rows'])
    for r in records:
        parent = manifest_rows[r['scene_id']]
        assert r['source_kind'] in ['nominal', 'recovery']
        nominal = r['source_kind'] == 'nominal'
        assert r['token'] == parent['nominal_token' if nominal else 'token']
        assert r['stage_id'] == (0 if nominal else 1)
        assert r['parent_session'] == parent['parent_session']
        assert r['research_split'] == parent['research_split'] == args.split
        assert r['key'] == r['scene_id'] + '_' + r['source_kind']
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    summary = {'status': 'running', 'scope': 'TRAIN-derived S-only native inference reuse qualification',
        'source_cache': str(args.cache_summary), 'checkpoint': str(args.checkpoint),
        'test_data_used': False, 'optimizer_updates': 0, 'split': args.split,
        'all_requested_records_full_native_parity': False, 'records': []}
    def terminate(signum, frame):
        raise TimeoutError(f'Qualification terminated by signal {signum}')
    signal.signal(signal.SIGTERM, terminate)
    try:
        torch.set_num_threads(4)
        cfg = OmegaConf.load(ROOT / 'repos/FPD-Drive/configs/inference/pro_v2.yaml')
        cached_cfg = OmegaConf.load(args.cache_summary.parent / 'effective_config.yaml')
        cfg.model.config.image_backbone.model_weights = str(ROOT / 'checkpoints/dinov2/model.safetensors')
        cfg.evaluation.source = 'research_manifest'
        for key in ['model', 'joint']:
            assert OmegaConf.to_container(cfg[key], resolve=True) == OmegaConf.to_container(cached_cfg[key], resolve=True)
        for key in ['selection_method', 'stage_ranking_weights', 'adaptive_ranking_precision', 'adaptive_top_k', 'adaptive_temperature']:
            assert cfg.evaluation[key] == cached_cfg.evaluation[key], key
        released = ROOT / 'checkpoints/fpd/pro_v2.pt'
        expected = '0b84b325e5006902aa1cebf931f9f1d8e5b10d8e1be02386992e17ba49c68c7d'
        assert hashlib.sha256(released.read_bytes()).hexdigest() == expected
        assert Path(cached_cfg.evaluation.checkpoint_path).resolve() == released.resolve()
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        assert checkpoint['training_config']['arm'] == 'S', 'Only S-trained checkpoints qualify'
        model = FPDDriveModel(cfg)
        load_checkpoint(model, released)
        model.to(dtype=torch.bfloat16).eval()
        baseline_frozen = frozen_fingerprints(model)
        load_checkpoint(model, args.checkpoint)
        model.to(dtype=torch.bfloat16).eval()
        assert frozen_fingerprints(model) == baseline_frozen, 'Non-S inference state differs from released cache producer'
        summary['frozen_inference_state_tensors_verified'] = len(baseline_frozen)
        summary['release_sha256'] = expected
        model.cuda()
        capture = {}
        def hook(module, inputs, outputs):
            capture.clear()
            capture.update({k: v.detach().cpu() for k, v in outputs[0].items()})
        handle = model.fpd_planner.scorer.register_forward_hook(hook)
        direct_seconds, full_seconds = [], []
        for r in records:
            data = torch.load(r['path'], map_location='cpu', weights_only=False)
            assert data['research_split'] == args.split and data['token'] == r['token']
            assert data['stage_id'] == r['stage_id']
            assert all(data[k] == r[k] for k in ['scene_id', 'parent_session', 'source_kind'])
            scene, ego, proposals = [data[k].cuda() for k in ['scene_features', 'ego_status', 'proposals']]
            assert all(torch.isfinite(x).all() for x in [scene, ego, proposals])
            torch.cuda.synchronize()
            t = time.monotonic()
            with torch.inference_mode(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
                direct = model._score_proposals({'ego_status': ego}, scene, proposals, [data['stage_id']])
            torch.cuda.synchronize()
            direct_seconds.append(time.monotonic() - t)
            logits = dict(capture)
            assert all(torch.isfinite(x).all() for x in logits.values()), 'Nonfinite scorer logits'
            t = time.monotonic()
            with torch.inference_mode(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
                full, fresh_proposals = cached_inference(model, scene, ego, [data['token']], [data['stage_id']])
            torch.cuda.synchronize()
            full_seconds.append(time.monotonic() - t)
            assert torch.equal(proposals, fresh_proposals), 'Frozen candidate parity failed'
            assert torch.equal(direct, full), 'Selected/blended trajectory parity failed'
            assert all(torch.equal(logits[k], capture[k]) for k in logits), 'Native scorer logits parity failed'
            assert all(torch.isfinite(x).all() for x in capture.values()), 'Nonfinite full-path logits'
            assert torch.isfinite(direct).all()
            path = args.output / (r['key'] + '.pt')
            torch.save({'token': data['token'], 'stage_id': data['stage_id'], 'source_kind': data['source_kind'],
                'scene_id': data['scene_id'], 'parent_session': data['parent_session'],
                'research_split': data['research_split'], 'selected': direct.cpu(),
                'proposals': proposals.cpu(), 'logits': logits}, path)
            summary['records'].append({'key': r['key'], 'path': str(path), 'token': r['token'],
                'source_kind': r['source_kind'], 'stage_id': r['stage_id'],
                'scene_id': r['scene_id'], 'parent_session': r['parent_session'], 'research_split': r['research_split'],
                'original_input_cache_path': r['path'], 'full_native_proposal_parity': True,
                'full_native_logits_parity': True, 'full_native_selected_parity': True,
                'scorer_seconds': direct_seconds[-1], 'full_cached_model_seconds': full_seconds[-1]})
        handle.remove()
        summary.update(status='passed', all_requested_records_full_native_parity=True,
            scorer_compute_seconds=direct_seconds, full_model_compute_seconds=full_seconds,
            timing_scope='GPU-synchronized compute, excluding disk IO/model import; full command separately charged',
            peak_allocated_bytes=torch.cuda.max_memory_allocated())
    except Exception:
        summary.update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        summary['wall_seconds'] = time.monotonic() - started
        (args.output / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(json.dumps({k:v for k,v in summary.items() if k != 'records'}), flush=True)


if __name__ == '__main__':
    main()
