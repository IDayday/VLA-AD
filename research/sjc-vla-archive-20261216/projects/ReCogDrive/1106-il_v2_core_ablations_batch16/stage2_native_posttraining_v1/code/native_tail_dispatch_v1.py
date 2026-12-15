"""Continue a still-rising full-TUNE curve at its existing minimum LR.

This adds no model/data/seed choice. The initial review remains immutable.
Only an explicit EXTENSION_REQUIRED review can unlock this finite tail.
"""
from native_common_v1 import *
import argparse, subprocess


def submit(ident, script, args, gpus=0, cpus=8, mem=32,
           priority=120, requirements=(), after=()):
    cmd = ['/mnt/workspace/compute-pool/bin/pool', 'submit', '--id', ident,
           '--group', 'b16_native_posttraining_v1', '--gpus', str(gpus),
           '--cpus', str(cpus), '--mem-gb', str(mem), '--priority', str(priority),
           '--cwd', str(W)]
    for source in ['native_common_v1.py', 'native_model_v1.py', 'native_model_v3.py']:
        cmd += ['--code', str(ROOT / 'code' / source)]
    for path, status in requirements:
        cmd += ['--require-status', str(path) + '=' + status]
    for previous in after:
        cmd += ['--after', previous]
    cmd += ['--', 'python', '-u', '-B', str(ROOT / 'code' / script)] + list(map(str, args))
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    save(ROOT / 'resources/submitted' / (ident + '.json'), json.loads(result.stdout))
    return ident


def main(exp, start, extra, previous_version):
    previous = ROOT / f'selection/{exp}/CURVE_REVIEW_V{previous_version}.json'
    review = read(previous)
    assert review['status'] == 'NATIVE_CURVE_EXTENSION_REQUIRED'
    assert not review['decision_uses_TEST'] and len(review['curves']) == start
    assert extra == 3, 'One bounded three-checkpoint tail, then review again.'
    alias = exp in ['S221_S10', 'S222_H25']
    scope = 'formal' if alias else read(ROOT / 'resources/ACTIVE_TRAINING_SCOPES_V1.json')[exp]
    trainer = 'native_train_v5.py' if alias else 'native_train_v4.py'
    tasks = []
    version = previous_version + 1
    for segment in range(start, start + extra):
        prefix = f'b16_{exp.lower()}_tail{version}_seg{segment:02d}'
        ready = ROOT / f'runs/{exp}/{scope}/segment{segment:02d}/COMPLETE.json'
        req = [(previous, 'NATIVE_CURVE_EXTENSION_REQUIRED'),
               (ROOT / f'runs/{exp}/{scope}/segment{segment-1:02d}/COMPLETE.json',
                'COMPLETE_NATIVE_TRAINING_SEGMENT'),
               (ROOT / f'evaluation/{exp}/segment{segment-2:02d}/TUNE/COMPLETE.json',
                'PASS_NATIVE_POLICY_FULL_OFFICIAL_V2_POPULATION')]
        tasks.append(submit(prefix + '_train', trainer,
            ['pool', '--experiment', exp, '--scope', scope, '--segment', segment],
            gpus=16, cpus=96, mem=384, priority=125, requirements=req))
        previous_task = None
        for action, gpus, cpus, mem in [('gpu_pool', 16, 96, 384),
                                      ('metric', 0, 64, 160), ('merge', 0, 8, 96)]:
            name = 'plans' if action == 'gpu_pool' else action
            ident = prefix + '_TUNE_' + name
            args = [action, '--experiment', exp, '--population', 'TUNE',
                    '--segment', segment, '--training-scope', scope]
            if action == 'metric':
                args += ['--workers', 56]
            tasks.append(submit(ident, 'native_evaluate_v4.py', args,
                gpus=gpus, cpus=cpus, mem=mem, priority=115 if gpus else 110,
                requirements=[(ready, 'COMPLETE_NATIVE_TRAINING_SEGMENT'),
                    (ROOT / 'acceptance/REAL16_EVALUATION_V2.json',
                     'PASS_UPDATED_NATIVE_POLICY_FULL16_EVALUATION')],
                after=[previous_task] if previous_task else []))
            previous_task = ident
    ident = f'b16_{exp.lower()}_curve_review_v{version}'
    tasks.append(submit(ident, 'native_curve_review_extended_v1.py',
        [exp, '--segments', start + extra, '--version', version], priority=100,
        requirements=[(ROOT / f'evaluation/{exp}/segment{j:02d}/TUNE/COMPLETE.json',
                       'PASS_NATIVE_POLICY_FULL_OFFICIAL_V2_POPULATION')
                      for j in range(start + extra)]))
    tasks.append(submit(f'b16_{exp.lower()}_tail{version}_selected_dispatch',
        'native_selected_pointer_dispatch_v1.py', [exp], priority=100,
        requirements=[(ROOT / f'selection/{exp}/CURVE_REVIEW_V{version}.json',
                       'FROZEN_NATIVE_UPDATED_CHECKPOINT_BY_FULL_TUNE')],
        after=[ident]))
    save(ROOT / f'resources/{exp}_TAIL_V{version}_TASK_GRAPH.json', dict(
        status='FINITE_MINIMUM_LR_TAIL_SUBMITTED_FROM_FULL_TUNE_REVIEW',
        experiment=exp, start_segment=start, additional_segments=extra,
        previous_review=ref(previous), tasks=tasks,
        same_model_data_seed_optimizer_and_rng=True, TEST_used=False,
        stop_or_extend_decision_after_complete_tail=True))
    print('NATIVE_BOUNDED_TAIL_QUEUED', exp, start, extra, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('experiment')
    parser.add_argument('--start', type=int, default=6)
    parser.add_argument('--extra', type=int, default=3)
    parser.add_argument('--previous-version', type=int, default=1)
    args = parser.parse_args()
    main(args.experiment, args.start, args.extra, args.previous_version)
