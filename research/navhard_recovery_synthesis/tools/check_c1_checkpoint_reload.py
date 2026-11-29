"""Engineering-only BF16 native reload and fixed-G inference parity for R/Z/U/E.

No labels, future states, TEST inputs, optimizer, or checkpoint selection are
used. The five input identities are fixed by source kind, not learner scores.
"""
import argparse
import json
import signal
import time
import traceback
from pathlib import Path

from c1_data_contract import ROOT, RELEASE_SHA256, sha256, verify_ref, load_input_manifest
from train_recovery import FPDDriveModel, load_checkpoint, OmegaConf, torch, cached_inference
from evaluate_fixed_scorer import frozen_fingerprints


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pool', type=Path, required=True)
    p.add_argument('--training-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    pool = json.loads(args.pool.read_text())
    assert pool['schema'] == 'c1_fixed_scorer_pool_v1' and pool['status'] == 'complete_finite_candidate_pool'
    assert pool['test_data_used'] is False and pool['learner_outcomes_used_for_selection'] is False
    for name in ['new_cache', 'input_manifest', 'legacy_cache']:
        verify_ref(pool[name])
    manifest = load_input_manifest(pool['input_manifest']['path'])
    assert len(manifest['records']) == 4, 'Exact first four-state engineering pool only'
    assert len(pool['rehearsal_keys']) == len(set(pool['rehearsal_keys'])) == 348
    keys = sorted(r['key'] for r in manifest['records']) + [sorted(pool['rehearsal_keys'])[0]]
    assert len(set(keys)) == 5
    inputs = {}
    for key in keys:
        row = pool['records'][key]
        verify_ref(row['cache'])
        data = torch.load(row['cache']['path'], map_location='cpu', weights_only=False)
        for name in ['token', 'stage_id', 'source_kind', 'scene_id', 'parent_session', 'research_split']:
            assert data[name] == row['identity'][name]
        assert data['research_split'] == 'train'
        if row['format'] == 'c1_qualified_state':
            assert data['key'] == key and data['noise_token'] == row['identity']['noise_token']
            assert data['input_manifest_sha256'] == pool['input_manifest']['sha256']
            assert data['release_checkpoint_sha256'] == RELEASE_SHA256
        else:
            assert row['format'] == 'legacy_qualified_nominal' and key == data['scene_id'] + '_nominal'
        assert data['scene_features'].shape == (1, 64, 256)
        assert data['ego_status'].shape == (1, 4, 11)
        assert data['proposals'].shape == (1, 64, 8, 3)
        assert all(torch.isfinite(data[n]).all() for n in ['scene_features', 'ego_status', 'proposals'])
        inputs[key] = data
    assert sha256(ROOT / 'checkpoints/fpd/pro_v2.pt') == RELEASE_SHA256
    checkpoints = {}
    for arm in 'RZUE':
        folder = args.training_root / arm
        summary = json.loads((folder / 'summary.json').read_text())
        assert summary['status'] == 'passed' and summary['optimizer_updates'] == 3
        path = folder / 'checkpoint.pt'
        state = torch.load(path, map_location='cpu', weights_only=False)
        config = state['training_config']
        assert config == summary['config'] and config['mode'] == 'engineering'
        assert config['arm'] == arm and config['seed'] == 20261201 and config['steps'] == 3
        assert config['pool_path'] == str(args.pool.resolve()) and config['pool_sha256'] == sha256(args.pool)
        assert config['release_checkpoint_sha256'] == RELEASE_SHA256
        assert state['completed_steps'] == 3
        checkpoints[arm] = (path, sha256(path))
        del state
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    summary = {'status': 'running', 'test_data_used': False, 'optimizer_updates': 0,
        'scope': 'Four exact engineering checkpoints, five TRAIN inputs, native BF16 reload and fixed-G parity',
        'pool': str(args.pool), 'pool_sha256': sha256(args.pool), 'records': [],
        'input_keys': keys, 'formal_training_approved': False}
    def terminate(signum, frame):
        raise TimeoutError(f'Reload check interrupted by signal {signum}')
    signal.signal(signal.SIGTERM, terminate)
    try:
        torch.set_num_threads(4)
        cfg = OmegaConf.load(ROOT / 'repos/FPD-Drive/configs/inference/pro_v2.yaml')
        cfg.evaluation.source = 'research_manifest'
        cfg.model.config.image_backbone.model_weights = str(ROOT / 'checkpoints/dinov2/model.safetensors')
        model = FPDDriveModel(cfg)
        load_checkpoint(model, ROOT / 'checkpoints/fpd/pro_v2.pt')
        model.to(dtype=torch.bfloat16).eval()
        baseline = frozen_fingerprints(model)
        model.cuda()
        capture = {}
        def hook(module, args, output):
            capture.clear()
            capture.update({k: v.detach().cpu() for k, v in output[0].items()})
        handle = model.fpd_planner.scorer.register_forward_hook(hook)
        for arm, (path, digest) in checkpoints.items():
            state = torch.load(path, map_location='cpu', weights_only=False)
            # Strict state loading proves complete native-key coverage; native
            # loader is then independently checked to produce the same tensors.
            model.load_state_dict(state['state_dict'], strict=True)
            model.to(dtype=torch.bfloat16).eval()
            expected = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            load_checkpoint(model, path)
            assert all(torch.equal(v.detach().cpu(), expected[k]) for k, v in model.state_dict().items())
            assert frozen_fingerprints(model) == baseline
            del state, expected
            for key in keys:
                data = inputs[key]
                scene, ego, proposals = [data[n].cuda() for n in ['scene_features', 'ego_status', 'proposals']]
                torch.cuda.synchronize()
                start = time.monotonic()
                with torch.inference_mode(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    direct = model._score_proposals({'ego_status': ego}, scene, proposals, [data['stage_id']])
                torch.cuda.synchronize()
                scorer_seconds = time.monotonic() - start
                direct_logits = dict(capture)
                start = time.monotonic()
                with torch.inference_mode(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    native, generated = cached_inference(model, scene, ego,
                        [data.get('noise_token', data['token'])], [data['stage_id']])
                torch.cuda.synchronize()
                full_seconds = time.monotonic() - start
                assert torch.equal(proposals, generated)
                assert torch.equal(direct, native) and torch.isfinite(native).all()
                assert capture.keys() == direct_logits.keys()
                assert all(torch.equal(capture[k], direct_logits[k]) and torch.isfinite(capture[k]).all()
                           for k in capture)
                output = args.output / (arm + '__' + key + '.pt')
                torch.save({'arm': arm, 'key': key, 'checkpoint_sha256': digest,
                    'selected': native.cpu(), 'proposals': generated.cpu(), 'logits': direct_logits}, output)
                summary['records'].append({'arm': arm, 'key': key, 'source_kind': data['source_kind'],
                    'stage_id': data['stage_id'], 'checkpoint': str(path), 'checkpoint_sha256': digest,
                    'cache': pool['records'][key]['cache'], 'output': str(output),
                    'native_proposals_equal': True, 'native_selection_equal': True,
                    'native_logits_equal': True, 'scorer_seconds': scorer_seconds,
                    'cached_full_seconds': full_seconds})
        handle.remove()
        assert len(summary['records']) == 20
        summary.update(status='passed', frozen_state_tensors=len(baseline),
            native_loader_equal_strict_loader=True, peak_allocated_bytes=torch.cuda.max_memory_allocated())
    except Exception:
        summary.update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        summary['wall_seconds'] = time.monotonic() - started
        (args.output / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(json.dumps({k: v for k, v in summary.items() if k != 'records'}), flush=True)


if __name__ == '__main__':
    main()
