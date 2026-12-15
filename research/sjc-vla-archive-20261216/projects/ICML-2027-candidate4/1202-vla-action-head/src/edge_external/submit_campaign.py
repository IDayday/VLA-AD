"""Submit independently verifiable paired and supplementary DLC campaigns."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
DLC = 'dlc1y655hnd6ohva'
SECOND_DLC = 'dlch36bkb1sl1c3u'
BASELINE = ('native-soft-mix', 'winner')
EXTRA = ('teacher-native-soft-mix', 'expert')
GUARD = ('six-components-guard', 'drivor-mean')


def submit(task, command, paths, *, gpus, priority, deps=(), gates=(), job=DLC):
    argv = [sys.executable, '-B', 'src/edge_cluster/submit.py', task, '--job', job,
            '--gpus', str(gpus), '--cpus', '112' if gpus else '20', '--mem-gb', '420' if gpus else '72',
            '--priority', str(priority)]
    for path in paths:
        argv.extend(('--code', str(path.relative_to(TASK))))
    for need in deps:
        argv.extend(('--after', need))
    for produced in gates:
        argv.extend(('--require-input', str(produced)))
    entry = subprocess.check_output([*argv, '--', *map(str, command)], cwd=TASK, text=True)
    data = json.loads(entry)
    if data['id'] != task or '/dev/shm/icml-candidate4-1202-edge-20261204/' + job not in data['required_paths']:
        raise ValueError(f'Unexpected DLC task binding: {task}')
    if data['resources']['gpus'] != gpus:
        raise ValueError(f'GPU allocation receipt changed: {task}')
    print(task, flush=True)


def stage(benchmark, engineering, role):
    name = 'alpa' if benchmark == 'alpasim' else 'navsafe'
    root = Path('runtime/edge-external') / benchmark
    evidence = root / engineering / 'accepted.json'
    rpc_engineering = root / engineering / 'native-rpc-proof.json'
    if not (TASK / evidence).is_file():
        raise FileNotFoundError(f'Real single-card paired evidence is required before submission: {evidence}')
    sources = [HERE / 'policy.py']
    if name == 'alpa':
        sources += [HERE / filename for filename in ('alpa.sh', 'alpa_policy_server.py', 'alpa_runner.py')]
        command = ['bash', 'src/edge_external/alpa.sh']
        shards = 4
    else:
        sources += sorted(HERE.glob('navsafe*'))
        command = ['{python}', '-B', 'src/edge_external/navsafe_runner.py']
        shards = 8
    if role == 'guard':
        root = root / 'source-b'
        sources += [HERE / filename for filename in ('actor_extension.py', 'extension_entry.py', 'extension_actor.py',
                    'extension_alpa_python.sh', 'extension_alpa_runner.sh', 'extension_navsafe_scene.py', 'extension_navsafe.sh')]
        command = ['env', f'C4_EXTERNAL_EXTENSION_DOMAIN={benchmark}', *command]
        if name == 'alpa':
            command[-1] = 'src/edge_external/extension_alpa_runner.sh'
        else:
            command[-1] = 'src/edge_external/extension_entry.py'
    for path in sources:
        if not path.is_file():
            raise FileNotFoundError(path)
    arms = {'paired': BASELINE, 'extra': EXTRA, 'guard': GUARD}[role]
    gate_label = f'{role}-gate-v1'
    gate_id = f'c4-e4-{name}-{gate_label}'
    gate_root = root / gate_label if name == 'alpa' else gate_label
    required = [evidence] + ([root / 'freeze.json'] if name == 'navsafe' else [rpc_engineering])
    if role == 'guard':
        required += [Path('runtime/edge-external/source-b-guard.json'), Path('runtime/edge-external/source-b-feature-readout.json')]
    priority = (-15 if name == 'alpa' else -14) if role == 'paired' else (10 if role == 'guard' else 12)
    ref_primary = [f'c4-e4-{name}-paired-aggregate-v1'] if role != 'paired' else []
    submit(gate_id, [*command, 'gate', gate_root, '--arms', *arms], sources, gpus=16, priority=priority,
           deps=ref_primary, gates=required)
    full = [gate_id]
    batch_paths = [gate_root]
    gate_dependency = gate_id
    if name == 'alpa':
        rpc = HERE / 'alpa_accept_rpc.py'
        gate_dependency = f'{gate_id}-rpc'
        launcher = HERE / 'alpa_cpu.sh'
        submit(gate_dependency, ['bash', launcher.relative_to(TASK), rpc.name, gate_root], [launcher, rpc],
               gpus=0, priority=priority, deps=[gate_id])
        required_gate = root / gate_label / 'native-rpc-proof.json'
    else:
        required_gate = root / gate_label / 'accepted.json'
    for index in range(shards):
        label = f'{role}-shard-{index:02}-v1'
        task = f'c4-e4-{name}-{label}'
        path = root / label if name == 'alpa' else label
        priority = (-8 if name == 'navsafe' else -7) if role == 'paired' else (11 if role == 'guard' else 13)
        job = SECOND_DLC if name == 'navsafe' and index >= shards // 2 else DLC
        submit(task, [*command, 'full', path, '--shard', index, '--shards', shards, '--arms', *arms], sources,
               gpus=16, priority=priority, deps=[gate_dependency], gates=[required_gate], job=job)
        full.append(task)
        batch_paths.append(path)
    if role == 'extra':
        full.append(f'c4-e4-{name}-paired-aggregate-v1')
        labels = ['paired-gate-v1', *(f'paired-shard-{index:02}-v1' for index in range(shards))]
        batch_paths += [root / label if name == 'alpa' else label for label in labels]
        arms = (*BASELINE, *EXTRA)
    label = f'{role}-aggregate-v1'
    result = root / label if name == 'alpa' else label
    aggregation = [*command, 'aggregate', result, '--arms', *arms, '--batches', *batch_paths]
    if role == 'extra' and name == 'alpa':
        combined = HERE / 'alpa_extended_report.py'
        sources.append(combined)
        launcher = HERE / 'alpa_cpu.sh'
        sources.append(launcher)
        aggregation = ['bash', launcher.relative_to(TASK), combined.name,
                       result, root / 'paired-aggregate-v1', *batch_paths[:shards+1]]
    submit(f'c4-e4-{name}-{label}', aggregation,
           sources, gpus=0, priority=-6 if role == 'paired' else 14, deps=full)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('benchmark', choices=('navsafe', 'alpasim'))
    parser.add_argument('engineering')
    parser.add_argument('role', choices=('paired', 'extra', 'guard'))
    args = parser.parse_args()
    if Path(args.engineering).name != args.engineering:
        raise ValueError('Engineering evidence must name a task-local run')
    stage(args.benchmark, args.engineering, args.role)


if __name__ == '__main__':
    main()
