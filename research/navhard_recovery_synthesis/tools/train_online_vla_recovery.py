"""Bounded actual-image G-first pilot; comparative plans are reviewed separately."""
import argparse
import json
import math
import random
import signal
import socket
import time
import traceback
from pathlib import Path

from chainflow_online_learning import OnlineChainFlow, TRAIN_ROLES, parameter_role, torch, np
from joint_vla_training_data import load_plan, observation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allocator-cap-gib', type=int, default=32, choices=[32])
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    assert socket.gethostname() in ['training-vlawm-tsinghua-zt4-worker-0', 'zhangt-tsinghua-worker-7-worker-0', 'zhangt-tsinghua-worker-4-worker-0']
    plan, records = load_plan(args.plan)
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report = {'status': 'running', 'plan': str(args.plan.resolve()), 'arm': plan['arm'],
              'test_data_used': False, 'formal_experiment': False, 'optimizer_updates': 0,
              'uses_frozen_visual_feature_cache': False, 'pixel_gradient_diagnostic': False,
              'resume': str(args.resume.resolve()) if args.resume else None, 'records': [],
              'scope': 'Online image/VLM G-learning pilot; no official NavHard or efficacy claim from training loss.'}
    def flush():
        report['wall_seconds'] = time.monotonic() - start
        if torch.cuda.is_initialized():
            report['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
            report['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        (args.output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    def interrupted(signum, frame):
        raise TimeoutError('Bounded pilot interrupted')
    signal.signal(signal.SIGTERM, interrupted)
    try:
        torch.set_num_threads(4)
        random.seed(plan['seed']); np.random.seed(plan['seed']); torch.manual_seed(plan['seed'])
        torch.cuda.manual_seed_all(plan['seed'])
        cap = args.allocator_cap_gib * 1024**3
        torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory)
        report['torch_allocator_cap_bytes'] = cap
        model = OnlineChainFlow()
        report['parameter_counts'] = model.configure_recovery_training()
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=plan['lr'], weight_decay=.01)
        start_updates = 0
        if args.resume:
            saved = torch.load(args.resume, map_location='cpu', weights_only=False)
            assert saved['schema'] == 'joint_vla_g_first_checkpoint_v1'
            assert saved['arm'] == plan['arm'] and saved['seed'] == plan['seed']
            assert saved['optimization_sessions'] == plan['optimization_sessions']
            assert saved['optimization_holdout_sessions'] == plan['optimization_holdout_sessions']
            model.load_trainable_state(saved['trainable_state'])
            optimizer.load_state_dict(saved['optimizer'])
            random.setstate(saved['rng_python']); np.random.set_state(saved['rng_numpy'])
            torch.set_rng_state(saved['rng_torch']); torch.cuda.set_rng_state_all(saved['rng_cuda'])
            start_updates = saved['total_optimizer_updates']
        report['initial_optimizer_updates'] = start_updates
        report['initial_trainable_parameter_max_abs'] = max(float(p.detach().abs().max()) for p in trainable)
        cache = {key: observation(model, row) for key, row in records.items()}
        for step, key in enumerate(plan['schedule'], 1):
            optimizer.zero_grad(set_to_none=True)
            targets = {'trajectory': cache[key]['teacher'].cuda()}
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                prediction, features = model(cache[key], targets=targets, pixel_grad=False)
                terms = model.criterion(targets, prediction, model.config)
            loss = terms['loss']
            assert torch.isfinite(loss) and loss.requires_grad
            loss.backward()
            group_norms = {k: 0. for k in report['parameter_counts']}
            for name, parameter in model.named_parameters():
                if parameter.grad is not None:
                    assert parameter.requires_grad
                    group_norms[parameter_role(name)] += float(parameter.grad.detach().float().square().sum())
            group_norms = {k: math.sqrt(v) for k, v in group_norms.items()}
            assert all(math.isfinite(v) for v in group_norms.values())
            assert all(group_norms[k] > 0 for k in TRAIN_ROLES)
            assert group_norms['scorer'] == group_norms['foundation_frozen'] == 0
            torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
            optimizer.step(); torch.cuda.synchronize()
            report['optimizer_updates'] = step
            item = {'step': step, 'total_step': start_updates + step, 'key': key,
                    'kind': records[key]['pilot_kind'], 'loss': float(loss.detach()),
                    'terms': {name: float(terms[name].detach()) for name in
                              ['trajectory_loss', 'diffusion_loss', 'diffusion_trajectory_loss']},
                    'gradient_norms': group_norms}
            report['records'].append(item)
            del prediction, features, terms, targets, loss
            flush()
            print(json.dumps(item), flush=True)
        checkpoint = args.output / 'trainable_optimizer_checkpoint.pt'
        torch.save({'schema': 'joint_vla_g_first_checkpoint_v1', 'arm': plan['arm'], 'seed': plan['seed'],
                    'trainable_state': {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
                    'optimizer': optimizer.state_dict(), 'total_optimizer_updates': start_updates + len(plan['schedule']),
                    'plan': plan, 'optimization_sessions': plan['optimization_sessions'],
                    'optimization_holdout_sessions': plan['optimization_holdout_sessions'],
                    'rng_python': random.getstate(), 'rng_numpy': np.random.get_state(),
                    'rng_torch': torch.get_rng_state(), 'rng_cuda': torch.cuda.get_rng_state_all()}, checkpoint)
        report.update(status='passed', total_optimizer_updates=start_updates + len(plan['schedule']),
                      checkpoint=str(checkpoint.resolve()))
    except Exception:
        report.update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        flush()


if __name__ == '__main__':
    main()
