"""Paired R/Z/U/E scorer-only fits with exactly shared nominal/block schedules.

Without a hash-bound frozen formal protocol this permits at most three updates
for engineering checks. It never selects a checkpoint by DEV or test outcomes.
"""
import argparse
import collections
import hashlib
import json
import math
import random
import signal
import sys
import time
import traceback
from pathlib import Path

from c1_data_contract import ROOT, RELEASE_SHA256, sha256, verify_ref, load_verified_json
sys.path.insert(0, str(ROOT / 'repos/DrivoR'))
sys.path.insert(0, str(ROOT / 'repos/FPD-Drive'))
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from fpd_drive.model import FPDDriveModel, load_checkpoint
from train_recovery import group, HEADS, EXPECTED_LABELS, cached_inference

HP = {'batch_size': 16, 'nominal_per_batch': 8, 'arm_per_batch': 8,
      'lr': 2e-5, 'weight_decay': .01, 'warmup_steps': 50, 'clip_grad_norm': 1.,
      'cosine_floor': .05, 'formal_updates': 500}


def state_digest(model, scorer=False):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if (group(name) == 'S') != scorer:
            continue
        value = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def scorer_loss(model, scene, ego, proposals, labels):
    assert not proposals.requires_grad and not scene.requires_grad and not ego.requires_grad
    ego_token = model.fpd_planner.hist_encoding(ego[:, -1])[:, None]
    embedded = model.fpd_planner.pos_embed(proposals.flatten(-2))
    tokens = model.fpd_planner.scorer_attention(embedded, scene) + ego_token
    logits = model.fpd_planner.scorer(proposals, tokens)[0]
    terms = {h: F.binary_cross_entropy_with_logits(logits[h].float(), labels[..., i])
             for i, h in enumerate(HEADS)}
    return sum(terms.values()), terms


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pool', type=Path, required=True)
    p.add_argument('--arm', choices=['R', 'Z', 'U', 'E'], required=True)
    p.add_argument('--seed', type=int, choices=[20261201, 20261202, 20261203], required=True)
    p.add_argument('--steps', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--protocol', type=Path)
    p.add_argument('--resume', type=Path)
    p.add_argument('--stop-after-updates', type=int)
    args = p.parse_args()
    assert args.steps > 0
    if args.stop_after_updates is not None:
        assert 0 < args.stop_after_updates <= args.steps
    pool_sha = sha256(args.pool)
    pool = json.loads(args.pool.read_text())
    assert pool['schema'] in ['c1_fixed_scorer_pool_v1', 'c1_fixed_scorer_pool_v2']
    assert pool['status'] == 'complete_finite_candidate_pool'
    assert pool['test_data_used'] is False and pool['learner_outcomes_used_for_selection'] is False
    protocol_sha = None
    if args.protocol is None:
        assert args.steps <= 3, 'More than three engineering updates requires a frozen formal protocol'
        mode = 'engineering'
    else:
        protocol = json.loads(args.protocol.read_text())
        assert protocol['schema'] == 'c1_formal_training_protocol_v1'
        assert protocol['status'] == 'frozen_for_formal' and protocol['formal_launch_ready'] is True
        assert protocol['pool'] == {'path': str(args.pool.resolve()), 'sha256': pool_sha}
        assert protocol['hyperparameters'] == HP and args.steps == HP['formal_updates']
        assert protocol['replicate_seeds'] == [20261201, 20261202, 20261203]
        assert protocol['test_data_used_for_design'] is False
        review = load_verified_json(protocol['scientific_review'])
        assert review['formal_training_ready'] is True and review['blocking_issues'] == []
        protocol_sha, mode = sha256(args.protocol), 'formal'
    upstream = ['rehearsal_labels', 'legacy_cohort', 'legacy_cache']
    if pool['schema'] == 'c1_fixed_scorer_pool_v1':
        upstream += ['new_labels', 'input_manifest', 'new_cache']
        manifests = [pool['input_manifest']]
    else:
        assert pool['new_sources']
        manifests = [source['manifest'] for source in pool['new_sources']]
        for source in pool['new_sources']:
            for ref in source.values():
                verify_ref(ref)
    for name in upstream:
        verify_ref(pool[name])
    replicate = next(r for r in pool['replicates'] if r['seed'] == args.seed)
    arm_keys = replicate['arms'][args.arm]
    nominal_keys = pool['rehearsal_keys']
    assert len(arm_keys) == len(pool['blocks']) > 0
    assert len(nominal_keys) == len(set(nominal_keys)) == 348
    selected_keys = sorted(set(nominal_keys + arm_keys))
    assert set(selected_keys) <= set(pool['records'])
    assert sha256(ROOT / 'checkpoints/fpd/pro_v2.pt') == RELEASE_SHA256
    args.output.mkdir(parents=True, exist_ok=False)
    config = {'pool_path': str(args.pool.resolve()), 'pool_sha256': pool_sha, 'arm': args.arm,
              'seed': args.seed, 'steps': args.steps, 'hyperparameters': HP, 'mode': mode,
              'protocol_sha256': protocol_sha, 'release_checkpoint_sha256': RELEASE_SHA256}
    (args.output / 'training_config.json').write_text(json.dumps(config, indent=2))
    start, completed, stop_requested = time.monotonic(), 0, False
    report = {'status': 'running', 'config': config, 'optimizer_updates': 0,
        'test_data_used': False, 'parameter_scope': 'S_only_all_G_visual_and_ego_state_frozen',
        'scope': 'Engineering update check' if mode == 'engineering' else 'Prospectively frozen additional-supervision fit'}
    def terminate(signum, frame):
        nonlocal stop_requested
        stop_requested = True
    signal.signal(signal.SIGTERM, terminate)
    try:
        torch.set_num_threads(4)
        random.seed(args.seed); np.random.seed(args.seed)
        torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
        arrays = {k: [] for k in ['scene_features', 'ego_status', 'proposals', 'labels']}
        cache_data = {}
        for key in selected_keys:
            row = pool['records'][key]
            for name in ['cache', 'labels', 'producer_item']:
                verify_ref(row[name])
            data = torch.load(row['cache']['path'], map_location='cpu', weights_only=False)
            identity = row['identity']
            for name in ['token', 'stage_id', 'source_kind', 'scene_id', 'parent_session', 'research_split']:
                assert data[name] == identity[name]
            assert data['research_split'] == 'train'
            if row['format'] == 'c1_qualified_state':
                assert data['key'] == key and data['noise_token'] == identity['noise_token']
                manifest = row.get('input_manifest', pool.get('input_manifest'))
                assert manifest in manifests
                assert data['input_manifest_sha256'] == manifest['sha256']
                assert data['release_checkpoint_sha256'] == RELEASE_SHA256
            else:
                assert row['format'] == 'legacy_qualified_nominal' and key == data['scene_id'] + '_nominal'
            target = np.load(row['labels']['path'])
            assert list(target['head_metrics']) == EXPECTED_LABELS
            assert target['labels'].shape == (64, 6)
            assert np.isfinite(target['labels']).all() and (target['labels'] >= 0).all() and (target['labels'] <= 1).all()
            for name in ['scene_features', 'ego_status', 'proposals']:
                arrays[name].append(data[name][0].float())
            arrays['labels'].append(torch.tensor(target['labels'], dtype=torch.float32))
            cache_data.setdefault(data['source_kind'], data)
        arrays = {k: torch.stack(v).cuda() for k, v in arrays.items()}
        assert all(torch.isfinite(v).all() for v in arrays.values())
        cfg = OmegaConf.load(ROOT / 'repos/FPD-Drive/configs/inference/pro_v2.yaml')
        cfg.evaluation.source = 'research_manifest'
        cfg.model.config.image_backbone.model_weights = str(ROOT / 'checkpoints/dinov2/model.safetensors')
        model = FPDDriveModel(cfg)
        load_checkpoint(model, ROOT / 'checkpoints/fpd/pro_v2.pt')
        model.to(device='cuda', dtype=torch.bfloat16).eval()
        with torch.inference_mode(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
            for kind, data in cache_data.items():
                native, proposals = cached_inference(model, data['scene_features'].cuda(), data['ego_status'].cuda(),
                    [data.get('noise_token', data['token'])], [data['stage_id']])
                assert torch.equal(native.cpu(), data['selected']), f'Native initial selection mismatch: {kind}'
                assert torch.equal(proposals.cpu(), data['proposals']), f'Native initial generator mismatch: {kind}'
        # Start every arm from the same released BF16 policy, using FP32 optimizer
        # tensors. No non-S schedule/buffer is reinitialized after this conversion.
        model.float()
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(group(name) == 'S')
        trainable = [p for p in model.parameters() if p.requires_grad]
        assert trainable and all(group(n) == 'S' for n, p in model.named_parameters() if p.requires_grad)
        frozen_digest, initial_scorer_digest = state_digest(model), state_digest(model, True)
        optimizer = torch.optim.AdamW(trainable, lr=HP['lr'], weight_decay=HP['weight_decay'])
        key_to_index = {key: i for i, key in enumerate(selected_keys)}
        # Separate CPU generators make schedules independent of arm size/model
        # initialization and exactly paired across R/Z/U/E for each replicate.
        nominal_rng = torch.Generator().manual_seed(args.seed)
        block_rng = torch.Generator().manual_seed(args.seed + 100000)
        nominal_schedule = torch.randint(len(nominal_keys), (args.steps, 8), generator=nominal_rng)
        block_schedule = torch.randint(len(arm_keys), (args.steps, 8), generator=block_rng)
        schedule = {'nominal_indices': nominal_schedule.tolist(), 'block_indices': block_schedule.tolist()}
        schedule_bytes = json.dumps(schedule, sort_keys=True, separators=(',', ':')).encode()
        schedule_sha = hashlib.sha256(schedule_bytes).hexdigest()
        (args.output / 'batch_schedule.json').write_bytes(schedule_bytes)
        if args.resume:
            state = torch.load(args.resume, map_location='cpu', weights_only=False)
            assert state['training_config'] == config and state['batch_schedule_sha256'] == schedule_sha
            assert state['frozen_state_sha256'] == frozen_digest
            model.load_state_dict(state['state_dict'], strict=True)
            optimizer.load_state_dict(state['optimizer'])
            completed = int(state['completed_steps'])
            assert 0 <= completed <= args.steps and state_digest(model) == frozen_digest
            torch.set_rng_state(state['torch_rng']); torch.cuda.set_rng_state_all(state['cuda_rng'])
            np.random.set_state(state['numpy_rng']); random.setstate(state['python_rng'])
        model.train()
        model.fpd_planner.image_backbone.eval(); model.fpd_planner.hist_encoding.eval()
        peak_grad, last_loss = 0., None
        with (args.output / 'steps.jsonl').open('w') as log:
            for step in range(completed, args.steps):
                if stop_requested or (args.stop_after_updates is not None and completed >= args.stop_after_updates):
                    break
                keys = [nominal_keys[i] for i in nominal_schedule[step].tolist()] + [arm_keys[i] for i in block_schedule[step].tolist()]
                indices = torch.tensor([key_to_index[k] for k in keys], device='cuda')
                batch = {k: v[indices] for k, v in arrays.items()}
                warm = min(1., (step + 1) / HP['warmup_steps'])
                decay = .5 * (1 + math.cos(math.pi * max(0, step - HP['warmup_steps']) / max(1, args.steps - HP['warmup_steps'])))
                lr = HP['lr'] * warm * max(HP['cosine_floor'], decay)
                for pg in optimizer.param_groups:
                    pg['lr'] = lr
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    loss, terms = scorer_loss(model, batch['scene_features'], batch['ego_status'], batch['proposals'], batch['labels'])
                assert torch.isfinite(loss)
                loss.backward()
                assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
                norm = float(torch.nn.utils.clip_grad_norm_(trainable, HP['clip_grad_norm'], error_if_nonfinite=True))
                assert norm > 0
                optimizer.step(); completed = step + 1
                peak_grad, last_loss = max(peak_grad, norm), float(loss.detach())
                item = {'step': completed, 'loss': last_loss, 'head_losses': {k: float(v.detach()) for k, v in terms.items()},
                        'lr': lr, 'gradient_norm_before_clip': norm, 'nominal_keys': keys[:8], 'arm_keys': keys[8:]}
                log.write(json.dumps(item) + '\n'); log.flush()
                if completed <= 3 or completed % 50 == 0:
                    print(json.dumps({k: v for k, v in item.items() if k not in ['nominal_keys', 'arm_keys']}), flush=True)
        torch.cuda.synchronize()
        assert state_digest(model) == frozen_digest, 'A frozen parameter or buffer changed'
        final_scorer_digest = state_digest(model, True)
        if completed and not args.resume:
            assert final_scorer_digest != initial_scorer_digest and peak_grad > 0
        state = {'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
            'optimizer': optimizer.state_dict(), 'completed_steps': completed, 'training_config': config,
            'batch_schedule_sha256': schedule_sha, 'frozen_state_sha256': frozen_digest,
            'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
            'numpy_rng': np.random.get_state(), 'python_rng': random.getstate()}
        torch.save(state, args.output / 'checkpoint.tmp')
        (args.output / 'checkpoint.tmp').rename(args.output / 'checkpoint.pt')
        counts = collections.Counter(arm_keys[i] for row in block_schedule[:completed].tolist() for i in row)
        report.update(status='passed' if completed == args.steps else 'stopped_at_boundary', optimizer_updates=completed,
            native_initialization_checked_kinds=sorted(cache_data), frozen_state_sha256=frozen_digest,
            initial_scorer_sha256=initial_scorer_digest, final_scorer_sha256=final_scorer_digest,
            batch_schedule_sha256=schedule_sha, unique_arm_inputs=len(set(arm_keys)),
            unique_arm_inputs_exposed=len(counts), arm_input_exposures=dict(counts),
            nominal_exposures=completed * 8, arm_exposures=completed * 8, peak_gradient_norm=peak_grad,
            last_loss=last_loss, checkpoint=str(args.output / 'checkpoint.pt'), peak_allocated_bytes=torch.cuda.max_memory_allocated())
    except Exception:
        report.update(status='failed', optimizer_updates=completed, traceback=traceback.format_exc())
        raise
    finally:
        report['wall_seconds'] = time.monotonic() - start
        (args.output / 'summary.json').write_text(json.dumps(report, indent=2))
        print(json.dumps({k: v for k, v in report.items() if k != 'arm_input_exposures'}), flush=True)


if __name__ == '__main__':
    main()
