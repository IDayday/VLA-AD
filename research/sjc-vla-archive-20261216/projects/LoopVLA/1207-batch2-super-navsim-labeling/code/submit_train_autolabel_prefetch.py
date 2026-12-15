"""Submit conditioned successor jobs and minimal on-node checkpoint tasks."""
import subprocess

from dlc_train_autolabel import LANES, load_shard
from dlc_train_autolabel_prefetch import GROUP, POOL, PROBE, RUN, SERIAL_GROUP, SHARDS, shard_dir
from train_autolabel import TASK, digest, read, utc_now, write

SPECS = POOL / 'pools/main/tasks'
CLAIMS = POOL / 'pools/main/claims'
RESULTS = POOL / 'pools/main/results'
RELEASE = RUN / 'release.json'
CONTROL = GROUP + '-cutover'
SOURCE_FILES = (
    'run-dlc-train-autolabel-prefetch.sh', 'dlc_train_autolabel_prefetch.py', 'dlc_train_autolabel.py',
    'annotate_prefetch.py', 'annotate.py', 'prepare.py', 'train_autolabel.py', 'environment.sh',
)


def submit(ident, group, gpus, cpus, memory, action, number, files, conditions):
    args = ['/bin/bash', '{workspace}/' + str((TASK / 'code' / SOURCE_FILES[0]).relative_to(TASK.parents[1])),
            action, str(number)]
    spec = SPECS / f'{ident}.json'
    if spec.exists():
        old = read(spec)
        if (old['id'] != ident or old['group'] != group or old['argv'] != args
                or old['resources']['gpus'] != gpus
                or old['required_paths'] != [str(p) for p in files]
                or old['requires_status'] != [{'path': str(p), 'status': status} for p, status in conditions]):
            raise ValueError(f'Different queue task already exists with ID {ident}')
        return
    command = [POOL / 'bin/pool', 'submit', '--id', ident, '--group', group, '--gpus', str(gpus),
               '--cpus', str(cpus), '--mem-gb', str(memory), '--priority', '100', '--label', 'mode=production']
    if gpus:
        command.extend(['--stall-seconds', '1800'])
    for path in files:
        command.extend(['--require-path', str(path)])
    for path, status in conditions:
        command.extend(['--require-status', f'{path}={status}'])
    for name in SOURCE_FILES:
        command.extend(['--code', TASK / 'code' / name])
    subprocess.run(command + ['--'] + args, check=True, stdout=subprocess.DEVNULL)


def main():
    probe = read(PROBE)
    if probe['status'] != 'PASS' or probe['mismatches'] or probe['speedup_pct'] <= 0:
        raise ValueError('The paired TRAIN probe did not establish faster equivalent labels')
    RUN.mkdir(exist_ok=True)
    old = {}
    for number in SHARDS:
        ident = f'{SERIAL_GROUP}-{number:02d}'
        if (RESULTS / f'{ident}.json').exists():
            raise ValueError(f'Expected active serial task {ident}. Reconcile its exit before switching')
        old[number] = read(CLAIMS / ident / 'STARTED.json')
    posted = []
    controls = []
    for number in SHARDS:
        part, _ = load_shard(number)
        ident = f'{GROUP}-{number:02d}'
        files = ['/mnt/LLM_weight/alpamayo2/model.safetensors.index.json',
                 '/mnt/data/navsim/trainval_sensor_blobs/trainval', TASK / 'work/ppu-runtime/bin/python']
        submit(ident, GROUP, LANES, 64, 320, 'shard', number, files,
               [(shard_dir(number) / 'READY.json', 'CHECKPOINT_VERIFIED')])
        posted.append({'task_id': ident, 'shard': number, 'total': part['total']})
    for number, started in old.items():
        ident = f'{CONTROL}-{number:02d}'
        # The current task is the only process the on-node helper can signal.
        submit(ident, CONTROL, 0, 2, 2, 'cutover', number,
               [f"/proc/{started['identity']['pid']}/cmdline"], [(PROBE, 'PASS'), (RELEASE, 'APPROVED')])
        controls.append({'task_id': ident, 'shard': number, 'expected_node': started['owner']['node'],
                         'serial_task': started['task']})
    write(RUN / 'submitted.json', {
        'status': 'SUBMITTED', 'time': utc_now(), 'group': GROUP, 'tasks': posted, 'gpus_per_shard': LANES,
        'priority': 100, 'control_group': CONTROL, 'control_tasks': controls, 'probe_sha256': digest(PROBE),
    })
    write(RELEASE, {'status': 'APPROVED', 'time': utc_now(), 'probe_sha256': digest(PROBE)})
    print(f'Queued {len(posted)} prefetch successors and {len(controls)} checkpoint tasks', flush=True)


if __name__ == '__main__':
    main()
