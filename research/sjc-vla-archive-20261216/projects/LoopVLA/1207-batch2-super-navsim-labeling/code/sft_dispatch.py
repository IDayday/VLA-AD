"""Submit immutable SFT jobs to the public pool and select checkpoints on TUNE."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import subprocess

from full_navtest import RUN, SEED, read, utc
from prepare import TASK, write_json
from sft_data import GOALS, RELEASE, SFT, digest

POOL = TASK.parents[1] / 'compute-pool'
CLI = POOL / 'bin/pool'
JOBS = POOL / 'pools/main/tasks'
RESULTS = POOL / 'pools/main/results'
HIGH = -100
NORMAL = 10
SHARDS = 3
NODE_ASSIGNMENT = SFT / 'records/node-assignment.json'
TRAIN_FILES = ('sft_run_train.sh', 'sft_environment.sh', 'sft_data.py', 'sft_train.py', 'prepare.py',
               'annotate.py', 'plan_probe.py', 'full_navtest.py')
EVAL_FILES = TRAIN_FILES[1:] + ('sft_eval.py', 'sft_run_eval.sh', 'concurrency_probe.py', 'score_probe.py')


def queue(job, group, priority, gpus, cpus, memory, command, *, gates=(), after=(), files=(), paths=(), stall=2400):
    receipt_folder = SFT / 'records/queue'
    receipt_folder.mkdir(parents=True, exist_ok=True)
    receipt_path = receipt_folder / f'{job}.json'
    if (JOBS / f'{job}.json').exists():
        receipt = read(JOBS / f'{job}.json')
        registered = [arg.replace('{workspace}', str(POOL.parent)) for arg in receipt['argv']]
        if (receipt['group'], receipt['priority'], registered) != (group, priority, list(map(str, command))):
            raise ValueError(f'Conflicting immutable queue identity {job}')
    else:
        argv = [CLI, 'submit', '--id', job, '--group', group, '--priority', priority, '--gpus', gpus,
                '--cpus', cpus, '--mem-gb', memory, '--label', 'mode=production', '--stall-seconds', stall,
                '--require-path', '/dev/shm/loopvla-1207-batch1', '--require-path', SFT / 'deps/deepspeed/__init__.py']
        if gpus:
            argv += ['--require-path', Path(RELEASE) / 'model.safetensors.index.json']
        if NODE_ASSIGNMENT.is_file():
            paths = (*paths, read(NODE_ASSIGNMENT)['required_path'])
        for path in paths:
            argv += ['--require-path', path]
        for prerequisite in after:
            argv += ['--after', prerequisite]
        for gate in gates:
            argv += ['--require-status', f'{gate}=PASS']
        for file in files:
            argv += ['--code', TASK / 'code' / file]
        receipt = json.loads(subprocess.check_output(list(map(str, argv + ['--', *command])), text=True))
    write_json(receipt_path, receipt)
    return job


def train(stage, name, mode, offload=False, vlm=None, requires=(), resume=None, serial_comm=False):
    output = SFT / name
    group = 'loopvla-b2-super-sft-' + name
    command = ['/bin/bash', TASK / 'code/sft_run_train.sh', stage, output, mode]
    if offload:
        command += ['--offload']
    if serial_comm:
        command += ['--serial-comm']
    if vlm is not None:
        command += ['--vlm', vlm]
    if resume is not None:
        if mode != 'full' or resume.parent != output:
            raise ValueError('A resumed run must target the original full-run output directory')
        command += ['--resume', resume]
        group += f'-resume-{resume.name}'
    if mode == 'full' and not requires:
        raise ValueError('Formal training needs a passed engineering smoke test')
    gates = (SFT / 'dsw-forward-accepted.json', SFT / 'input-accepted.json', *requires)
    if mode == 'full':
        gates += (SFT / 'train-navigation.json',)
    recipe_config = '../work/sft/source/alpamayo-recipes/recipes/alpamayo2_sft/configs/deepspeed/'
    files = (*TRAIN_FILES, recipe_config + ('zero3_optimizer_offload.json' if offload else 'zero3.json'))
    return queue(group, group, HIGH, 16, 100, 1100, command, gates=gates, files=files)


def evaluation(split, name, vlm, expert, gates, group=None, attempt=None, wait_paths=None):
    output = SFT / 'evaluations' / name
    output.mkdir(parents=True, exist_ok=True)
    priority = HIGH if split == 'tune' else NORMAL
    shards = read(NODE_ASSIGNMENT).get('shards', 1) if NODE_ASSIGNMENT.is_file() else SHARDS
    original = 'loopvla-b2-super-sft-eval-' + name
    identity = f'{original}-{attempt}' if attempt else original
    group = group or identity
    prerequisites = (*gates, SFT / f'{split}-cache-accepted.json')
    runner = TASK / 'code/sft_run_eval.sh'
    files = EVAL_FILES
    if split == 'tune':
        runner = TASK / 'code/sft_run_eval_recovered.sh'
        files += ('sft_run_eval_recovered.sh', 'sft_eval_recovered.py', 'sft_tune_history.py')
        prerequisites += (SFT / 'tune-recovered-history.json',)
    jobs = []
    for shard in range(shards):
        command = ['/bin/bash', runner, 'infer', split, output, '--shard', shard, '--shards', shards]
        if vlm:
            command += ['--vlm', vlm]
        if expert:
            command += ['--expert', expert]
        preceding = (wait_paths or {}).get(f'{original}-p{shard + 1}')
        job = queue(f'{identity}-p{shard + 1}', group, priority, 16, 64, 320, command,
                    gates=prerequisites, files=files, paths=(preceding,) if preceding else ())
        jobs.append(job)
    score = f'{identity}-score'
    execution = output / 'execution.json'
    write_json(execution, {'status': 'SUBMITTED', 'seed': SEED, 'split': split, 'groups': [group],
               'vlm': str(vlm) if vlm else None, 'expert': str(expert) if expert else None,
               'predict_jobs': jobs, 'score_job': score, 'shards': shards, 'priority': priority, 'time': utc()})
    queue(score, group, priority, 0, 20, 64,
          ['/bin/bash', TASK / 'code/sft_run_eval.sh', 'score', split, output, '--shards', shards, '--pipeline'],
          gates=(*prerequisites, output / 'shard-00/pipeline-ready.json'), paths=(execution,), files=EVAL_FILES)
    return group


def tune(stage, name, vlm=None, attempt=None, wait_paths=None):
    train_root = SFT / name
    group = 'loopvla-b2-super-sft-tune-' + name
    if attempt:
        group += '-' + attempt
    score_jobs = []
    for gate in range(1, 5):
        checkpoint = train_root / f'checkpoint-{gate:02d}'
        candidate = f'{name}-q{gate}'
        evaluation('tune', candidate, checkpoint / 'weights' if stage == 'vlm' else vlm,
                   checkpoint / 'weights' if stage == 'expert' else None, (checkpoint / 'accepted.json',), group,
                   attempt, wait_paths)
        score_jobs.append(read(SFT / 'evaluations' / candidate / 'execution.json')['score_job'])
    queue(group + '-select', group, HIGH, 0, 4, 12,
          ['/bin/bash', TASK / 'code/sft_run_select.sh', name, stage],
          gates=(train_root / 'accepted.json',), after=score_jobs,
          files=('sft_run_select.sh', 'sft_dispatch.py', 'sft_environment.sh', 'full_navtest.py', 'sft_data.py'), stall=2400)
    return group


def select(stage, name):
    train_root = SFT / name
    final = read(train_root / 'accepted.json')
    if (final['status'], final['stage'], final['seed'], final['train_scenes'], final['gates']) != (
        'PASS', stage, SEED, GOALS[-1], len(GOALS)
    ):
        raise ValueError('TUNE selection requires one full accepted TRAIN epoch')
    results = []
    for gate, threshold in enumerate(GOALS, start=1):
        checkpoint = train_root / f'checkpoint-{gate:02d}'
        train_receipt = read(checkpoint / 'accepted.json')
        output = SFT / 'evaluations' / f'{name}-q{gate}'
        score = read(output / 'accepted.json')
        execution = read(output / 'execution.json')
        if (score['status'], score['seed'], score['split'], score['scenes']) != ('PASS', SEED, 'tune', 17475):
            raise ValueError(f'Missing full TUNE evaluation for {checkpoint}')
        if read(RESULTS / (execution['score_job'] + '.json'))['status'] != 'COMPLETE':
            raise ValueError(f'Public pool has not accepted the TUNE scorer for {checkpoint}')
        if train_receipt['unique_scenes'] < threshold or train_receipt['unique_scenes'] > final['train_scenes']:
            raise ValueError(f'Checkpoint saved outside its unique-scene threshold: {checkpoint}')
        item = {'gate': gate, 'epoch_fraction': gate / 4, 'checkpoint': str(checkpoint),
                'weights': str(checkpoint / 'weights'), 'TUNE': str(output),
                'unique_scenes': train_receipt['unique_scenes'], 'update': train_receipt['step'],
                'PDMS': score['PDMS'], 'ePDMS': score['ePDMS']}
        results.append(item)
    winner = max(results, key=lambda row: (row['ePDMS'], row['PDMS'], -row['gate']))
    selection = {'status': 'PASS', 'stage': stage, 'seed': SEED, 'time': utc(), 'run': name,
                 'selected': winner, 'candidates': results}
    write_json(train_root / 'selection.json', selection)
    return selection


def pair_test(name):
    output = SFT / 'evaluations' / name
    execution = read(output / 'execution.json')
    test = read(output / 'accepted.json')
    if (test['status'], test['seed'], test['split'], test['scenes']) != ('PASS', SEED, 'test', 12146):
        raise ValueError('Pairwise acceptance requires full scored NAVTEST')
    if read(RESULTS / (execution['score_job'] + '.json'))['status'] != 'COMPLETE':
        raise ValueError('Public pool has not accepted the NAVTEST scorer')
    expected = {item['token'] for item in read(SFT / 'test.json')}
    pairs = {}
    for version, field in ((1, 'PDMS'), (2, 'ePDMS')):
        def scores(root):
            with (root / f'v{version}-per-scene.csv').open() as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == len(expected) and {row['seed'] for row in rows} == {str(SEED)}
            mapping = {row['token']: float(row['score']) * 100 for row in rows}
            assert set(mapping) == expected
            return mapping

        before, after = scores(RUN), scores(output)
        deltas = {token: after[token] - before[token] for token in expected}
        path = output / f'paired-{field}.csv'
        with path.open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(('token', 'seed', 'released_super', 'sft_super', 'difference'))
            writer.writerows((token, SEED, before[token], after[token], deltas[token]) for token in sorted(expected))
        pairs[field] = {'baseline': math.fsum(before.values()) / len(expected),
                        'sft': math.fsum(after.values()) / len(expected),
                        'difference': math.fsum(deltas.values()) / len(expected), 'csv': str(path),
                        'improved': sum(delta > 1e-8 for delta in deltas.values()),
                        'worse': sum(delta < -1e-8 for delta in deltas.values())}
    result = {'status': 'PASS', 'name': name, 'seed': SEED, 'time': utc(), 'scenes': len(expected), 'metrics': pairs}
    write_json(SFT / 'accepted.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('train', 'tune', 'select', 'test', 'pair'))
    parser.add_argument('name')
    parser.add_argument('--stage', choices=('vlm', 'expert'), default='vlm')
    parser.add_argument('--mode', choices=('smoke', 'full'), default='full')
    parser.add_argument('--offload', action='store_true')
    parser.add_argument('--serial-comm', action='store_true')
    parser.add_argument('--vlm', type=Path)
    parser.add_argument('--expert', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--attempt')
    parser.add_argument('--wait-from', type=Path)
    parser.add_argument('--require', type=Path, action='append', default=[])
    args = parser.parse_args()
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]*', args.name):
        parser.error('A lowercase run name is required')
    if args.attempt and not re.fullmatch(r'[a-z0-9][a-z0-9-]*', args.attempt):
        parser.error('A lowercase attempt name is required')
    if args.action == 'train':
        value = train(args.stage, args.name, args.mode, args.offload, args.vlm, args.require, args.resume, args.serial_comm)
    elif args.action == 'tune':
        value = tune(args.stage, args.name, args.vlm, args.attempt,
                     read(args.wait_from)['active_wait'] if args.wait_from else None)
    elif args.action == 'select':
        value = select(args.stage, args.name)
    elif args.action == 'test':
        if not args.expert or not args.require:
            parser.error('NAVTEST requires the selected expert and TUNE acceptance')
        value = evaluation('test', args.name, args.vlm, args.expert, args.require)
    else:
        value = pair_test(args.name)
    print(json.dumps(value, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
