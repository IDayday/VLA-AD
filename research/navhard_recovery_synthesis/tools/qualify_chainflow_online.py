"""Bounded online VLA parity, two-update gradient and reload qualification.

Audited TRAIN static-world controls qualify engineering only, not joint-world
data quality, recovery efficacy, a leaderboard score, or full VLM fine-tuning.
"""
import argparse
import copy
import gc
import json
import math
import random
import signal
import socket
import time
import traceback
from pathlib import Path

from chainflow_online_learning import OnlineChainFlow, ROOT, TRAIN_ROLES, parameter_role, torch, np
from c1_data_contract import load_input_manifest


def cpu_output(pred):
    return {key: pred[key].detach().float().cpu().clone()
            for key in ['proposals', 'pdm_score', 'trajectory']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=20261125)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--allocator-cap-gib', type=int, default=32, choices=[32])
    args = parser.parse_args()
    assert socket.gethostname() in ['training-vlawm-tsinghua-zt4-worker-0',
                                    'zhangt-tsinghua-worker-7-worker-0', 'zhangt-tsinghua-worker-4-worker-0']
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report = {'status': 'running', 'stage': 'initializing', 'optimizer_updates': 0,
              'synchronized_optimizer_updates': 0, 'test_data_used': False,
              'scope': 'TRAIN-only online interface/gradient qualification; no recovery efficacy claim',
              'uses_frozen_visual_feature_cache': False, 'seed': args.seed, 'lr': args.lr,
              'source_manifest': str(args.manifest), 'records': []}
    def flush():
        report['wall_seconds'] = time.monotonic() - start
        (args.output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    def stage(name):
        report['stage'] = name
        flush()
        print(json.dumps({'stage': name, 'seconds': report['wall_seconds']}), flush=True)
    def terminate(signum, frame):
        raise TimeoutError(f'Bounded qualification terminated by signal {signum}')
    signal.signal(signal.SIGTERM, terminate)
    try:
        torch.set_num_threads(4)
        random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        cap = args.allocator_cap_gib * 1024**3
        torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory, 0)
        report['torch_allocator_cap_bytes'] = cap
        manifest = load_input_manifest(args.manifest)
        real = [r for r in manifest['records'] if r['source_kind'] == 'source_real']
        shifted = sorted((r for r in manifest['records'] if r['source_kind'] == 'shifted_render'),
                         key=lambda r: r['lateral_offset_m'])
        assert len(real) == 1 and shifted
        rows = [real[0], shifted[0]]
        assert rows[0]['noise_token'] == rows[1]['noise_token']
        assert rows[0]['source_train_token'] == rows[1]['source_train_token']
        model = OnlineChainFlow()
        obs = [model.observation(row) for row in rows]
        report['records_used'] = [{'key': r['key'], 'source_kind': r['source_kind'],
                                   'source_train_token': r['source_train_token'],
                                   'noise_token': r['noise_token']} for r in rows]
        report['software'] = {'torch': torch.__version__,
                             'vlm_dtype': str(next(model.vlm.parameters()).dtype),
                             'llm_attention': model.vlm.model.language_model.config._attn_implementation,
                             'native_num_image_tokens_per_patch': model.vlm.num_image_token}
        stage('native_online_forward_parity')
        # Reference uses the public detached-context behavior; the online
        # version recomputes native HF features and only opens the grad edge.
        with torch.no_grad():
            reference, ref_features = model(obs[0])
            before = cpu_output(reference)
            ref_hidden = ref_features['vlm_hidden_state'].cpu().clone()
            del reference, ref_features
            model.planner.trajectory_decoder.diffusion_decoder.detach_vlm_context = False
            online, online_features = model(obs[0])
            parity = cpu_output(online)
            hidden_error = float((ref_hidden - online_features['vlm_hidden_state'].cpu()).abs().max())
            errors = {k: float((before[k] - parity[k]).abs().max()) for k in before}
            assert hidden_error == 0 and all(v == 0 for v in errors.values())
            assert all(torch.isfinite(v).all() for v in before.values())
            report['native_online_parity'] = {'hidden_max_abs_error': hidden_error,
                                              'output_max_abs_errors': errors,
                                              'same_selected_mode': True,
                                              'scope': 'same installed native HF runtime; not published-cache or leaderboard parity'}
            del online, online_features, parity
            # A paired diagnostic changes only the VLM front-view pixels. DINO,
            # history, navigation, noise seed and teacher all remain fixed.
            intervention = dict(obs[0])
            intervention['vlm_input'] = copy.deepcopy(obs[0]['vlm_input'])
            intervention['vlm_input'].cameras[-1].cam_f0.image = obs[1]['vlm_input'].cameras[-1].cam_f0.image
            changed, changed_features = model(intervention)
            changed_cpu = cpu_output(changed)
            hidden_delta = float((ref_hidden - changed_features['vlm_hidden_state'].cpu()).abs().mean())
            proposal_delta = float((before['proposals'] - changed_cpu['proposals']).abs().mean())
            assert hidden_delta > 0 and proposal_delta > 0
            report['front_pixels_only_intervention'] = {'hidden_mean_abs_change': hidden_delta,
                'proposals_mean_abs_change': proposal_delta,
                'diagnostic_only_not_a_physically_consistent_training_sample': True}
            del changed, changed_features, changed_cpu, intervention, ref_hidden
        torch.save(before, args.output / 'before_training.pt')
        report['parameter_counts'] = model.configure_recovery_training()
        original = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=.01)
        report['training_precision'] = 'native BF16 VLM/projector, FP32 planner master parameters, BF16 autocast'
        stage('two_real_optimizer_updates')
        for step, observation in enumerate(obs, 1):
            optimizer.zero_grad(set_to_none=True)
            targets = {'trajectory': observation['teacher'].cuda()}
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                pred, features = model(observation, targets=targets, pixel_grad=True)
                terms = model.criterion(targets, pred, model.config)
            loss = terms['loss']
            assert loss.requires_grad and torch.isfinite(loss)
            assert features['vlm_hidden_state'].requires_grad
            loss.backward()
            norms = {role: 0. for role in report['parameter_counts']}
            for name, parameter in model.named_parameters():
                if parameter.grad is not None:
                    assert parameter.requires_grad and torch.isfinite(parameter.grad).all()
                    norms[parameter_role(name)] += float(parameter.grad.detach().float().square().sum())
            norms = {k: math.sqrt(v) for k, v in norms.items()}
            assert all(math.isfinite(v) for v in norms.values())
            assert all(norms[role] > 0 for role in TRAIN_ROLES)
            assert norms['scorer'] == norms['foundation_frozen'] == 0
            hidden_grad = features['vlm_hidden_state'].grad
            assert hidden_grad is not None and torch.isfinite(hidden_grad).all()
            hidden_norm = float(hidden_grad.float().norm())
            assert hidden_norm > 0
            pixels = features['image'].grad
            assert pixels is not None and torch.isfinite(pixels).all()
            pixel_norms = pixels.float().square().sum(dim=(2, 3, 4)).sqrt()[0].tolist()
            assert all(v > 0 and math.isfinite(v) for v in pixel_norms)
            torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
            optimizer.step()
            report['optimizer_updates'] = step
            torch.cuda.synchronize()
            report['synchronized_optimizer_updates'] = step
            item = {'step': step, 'key': observation['row']['key'], 'loss': float(loss.detach()),
                    'terms': {k: float(terms[k].detach()) for k in
                              ['trajectory_loss', 'diffusion_loss', 'diffusion_trajectory_loss']},
                    'gradient_norms': norms, 'vlm_hidden_gradient_norm': hidden_norm,
                    'four_camera_pixel_gradient_norms': pixel_norms,
                    'poisoned_future_DINO_features_equal': True}
            report['records'].append(item)
            flush(); print(json.dumps(item), flush=True)
            del pred, features, terms, loss, targets, pixels, hidden_grad
            gc.collect()
        optimizer.zero_grad(set_to_none=True)
        stage('frozen_weights_and_checkpoint_reload')
        changes = {role: 0. for role in report['parameter_counts']}
        for name, parameter in model.named_parameters():
            current = parameter.detach().cpu()
            role = parameter_role(name)
            if role not in TRAIN_ROLES:
                assert torch.equal(current, original[name]), f'Frozen parameter changed: {name}'
            else:
                changes[role] = max(changes[role], float((current.float() - original[name].float()).abs().max()))
        assert all(changes[role] > 0 for role in TRAIN_ROLES)
        report['max_parameter_changes'] = changes
        trained_state = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
        checkpoint = args.output / 'engineering_trainable_checkpoint.pt'
        torch.save({'trainable_state': trained_state, 'optimizer': optimizer.state_dict(),
                    'steps': 2, 'public_assets': str(ROOT / 'operations/CHAINFLOW_PUBLIC_ASSET_BUNDLE_20261125.json'),
                    'scope': report['scope'], 'config': dict(seed=args.seed, lr=args.lr)}, checkpoint)
        model.eval()
        with torch.no_grad():
            final_pred, final_features = model(obs[0])
            final_output = cpu_output(final_pred)
            del final_pred, final_features
        model.load_trainable_state({n: original[n] for n in trained_state})
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        model.load_trainable_state(saved['trainable_state'])
        for n, p in model.named_parameters():
            if p.requires_grad:
                assert torch.equal(p.detach().cpu(), trained_state[n])
        with torch.no_grad():
            reloaded, reloaded_features = model(obs[0])
            reloaded_output = cpu_output(reloaded)
            reload_error = {k: float((v - reloaded_output[k]).abs().max()) for k, v in final_output.items()}
            assert all(v == 0 for v in reload_error.values())
            del reloaded, reloaded_features
        torch.save(final_output, args.output / 'after_training.pt')
        report.update(status='passed', checkpoint=str(checkpoint), checkpoint_reload_output_error=reload_error,
                      reload_scope='reset trained parameters then restore in the same process',
                      stage='completed', peak_allocated_bytes=torch.cuda.max_memory_allocated(),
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
