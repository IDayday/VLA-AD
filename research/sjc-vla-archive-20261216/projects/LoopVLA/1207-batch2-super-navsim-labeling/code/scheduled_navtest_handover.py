"""At the requested local time, move pending NAVTEST inference to the public pool."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import time

from dlc_navtest import GROUP, HANDOVER, LANES, POOL, shard_dir
from full_navtest import MANIFEST, PRED, RUN, SEED, TOTAL, check_prediction, read, utc
from prepare import TASK, write_json

PRIORITY = 100
CPU_SESSION = 'loopvla-super-navtest-dlc-scoring'
N_SHARDS = 3


def process(pid):
    path = Path(f'/proc/{pid}')
    try:
        fields = (path / 'stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z':
            return None
        args = (path / 'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
        return [os.fsdecode(item) for item in args]
    except (FileNotFoundError, ProcessLookupError):
        return None


def old_local_workers():
    progress = read(RUN / 'prediction-progress.json')
    predictor = progress.get('pid')
    runner = int((RUN / 'runner.pid').read_text())
    command = process(predictor) if predictor else None
    if command is not None and command[-2:] != [str(TASK / 'code/full_navtest.py'), 'predict']:
        raise ValueError(f'Unexpected owner of the advertised predictor PID {predictor}')
    parent = process(runner)
    if parent is not None and str(TASK / 'code/run-full-navtest.sh') not in parent:
        raise ValueError(f'Unexpected owner of the advertised runner PID {runner}')
    return predictor if command else None, runner if parent else None


def stop_local():
    predictor, runner = old_local_workers()
    monitor_scripts = {str(path) for path in RUN.glob('.dsw-monitor.*/wait.py')}
    monitors = []
    if monitor_scripts:
        for path in Path('/proc').iterdir():
            if not path.name.isdigit():
                continue
            pid = int(path.name)
            args = process(pid)
            if args and len(args) >= 3 and args[-2] in monitor_scripts and args[-1] == str(RUN):
                monitors.append(pid)
    sent = utc()
    for pid in monitors + ([predictor] if predictor else []):
        try:
            os.kill(pid, signal.SIGINT)
        except ProcessLookupError:
            continue
    stop = time.monotonic() + 90
    for pid in [p for p in (predictor, runner) if p is not None] + monitors:
        while process(pid) is not None:
            if time.monotonic() > stop:
                raise RuntimeError(f'Old local process {pid} did not retire after the handover signal')
            time.sleep(0.2)
    return {'signal_at_utc': sent, 'retired_at_utc': utc(), 'predictor_pid': predictor, 'runner_pid': runner,
            'monitor_pids': monitors, 'monitor_scripts_remaining': [path for path in monitor_scripts if Path(path).is_file()]}


def partition(rows, committed):
    remaining = [case for case in rows if case['token'] not in committed]
    return [remaining[offset::N_SHARDS] for offset in range(N_SHARDS)]


def freeze(stop):
    rows = read(MANIFEST)
    expected = {case['token'] for case in rows}
    files = {path.stem: path for path in PRED.glob('*.json')}
    if set(files) - expected or len(expected) != TOTAL:
        raise ValueError('Unexpected committed prediction or NAVTEST manifest coverage')
    for token, file in files.items():
        check_prediction(read(file), token)
    cases = partition(rows, files)
    if not all(cases):
        raise ValueError('There are fewer pending scenes than the three requested shards')
    seen = set(files)
    entries = []
    for number, part in enumerate(cases, start=1):
        expected_here = {item['token'] for item in part}
        if seen & expected_here:
            raise ValueError('Handover would overlap prediction ownership')
        seen |= expected_here
        root = shard_dir(number)
        root.mkdir(parents=True, exist_ok=True)
        manifest = root / 'manifest.json'
        write_json(manifest, part)
        entries.append({'number': number, 'scenes': len(part), 'sha256': hashlib.sha256(manifest.read_bytes()).hexdigest()})
    if seen != expected or max(x['scenes'] for x in entries) - min(x['scenes'] for x in entries) > 1:
        raise ValueError('Handover coverage is incomplete or the shards are unbalanced')
    probe = RUN / 'concurrency-check'
    parity_cases = {row['token']: row for row in read(probe / 'cohort.json')}
    baselines = read(probe / 'prefetch.json')[:LANES]
    if len(baselines) != LANES or read(probe / 'accepted.json')['mode'] != 'prefetch':
        raise ValueError('Missing single-card prefetch acceptance for the DLC parity probes')
    for sample in baselines:
        check_prediction(sample, sample['token'])
    write_json(HANDOVER / 'parity-reference.json', [{'case': parity_cases[item['token']], 'reference': item} for item in baselines])
    write_json(HANDOVER / 'dsw-committed-tokens.json', sorted(files))
    result = {'status': 'FROZEN', 'time': utc(), 'seed': SEED, 'total': TOTAL, 'dsw_committed': len(files),
              'remaining': TOTAL - len(files), 'shards': entries, 'stop': stop,
              'inference_exit': read(RUN / 'inference-exit.json') if (RUN / 'inference-exit.json').exists() else None}
    write_json(HANDOVER / 'checkpoint.json', result)
    return result


def submit(shard):
    number = shard['number']
    task_id = f'{GROUP}-s{SEED}-{number:02d}'
    store = POOL / 'pools/main/tasks' / f'{task_id}.json'
    if store.is_file():
        existing = read(store)
        if (existing['group'], existing['priority'], existing['resources']['gpus'], existing['argv'][-1]) != (
            GROUP, PRIORITY, LANES, str(number)
        ):
            raise ValueError(f'Conflicting queue identity {task_id}')
        return existing
    cli = POOL / 'bin/pool'
    argv = [str(cli), 'submit', '--id', task_id, '--group', GROUP, '--priority', str(PRIORITY),
            '--gpus', str(LANES), '--cpus', '64', '--mem-gb', '320', '--label', 'mode=production',
            '--require-path', '/dev/shm/loopvla-1207-batch1',
            '--require-path', '/mnt/LLM_weight/alpamayo2/model.safetensors.index.json',
            '--require-status', f'{HANDOVER / "checkpoint.json"}=FROZEN', '--stall-seconds', '1200']
    names = ('run-dlc-navtest.sh', 'dlc_navtest.py', 'full_navtest.py', 'environment.sh', 'prepare.py',
             'plan_probe.py', 'annotate.py', 'concurrency_probe.py')
    for name in names:
        argv.extend(('--code', str(TASK / 'code' / name)))
    argv.extend(('--', '/bin/bash', str(TASK / 'code/run-dlc-navtest.sh'), str(number)))
    return json.loads(subprocess.check_output(argv, text=True))


def start_cpu_scoring():
    existing = subprocess.run(['tmux', 'has-session', '-t', f'={CPU_SESSION}'], capture_output=True).returncode == 0
    if existing:
        return
    script = TASK / 'code/run-dsw-score-after-handover.sh'
    command = f'exec /bin/bash {shlex.quote(str(script))} >> {shlex.quote(str(HANDOVER / "dsw-scoring.log"))} 2>&1'
    subprocess.run(['tmux', 'new-session', '-d', '-s', CPU_SESSION, '-c', str(TASK), command], check=True)


def wait_until(deadline):
    while True:
        delay = (deadline - datetime.now(timezone.utc)).total_seconds()
        if delay <= 0:
            return
        time.sleep(min(delay, 30))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--at', type=datetime.fromisoformat, required=True)
    args = parser.parse_args()
    if args.at.utcoffset() is None:
        parser.error('The handover time must include its UTC offset')
    HANDOVER.mkdir(parents=True, exist_ok=True)
    with (HANDOVER / 'handover.lock').open('a') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = {'status': 'ARMED', 'deadline': args.at.isoformat(), 'scheduled_at_utc': utc(), 'pid': os.getpid(),
                  'seed': SEED, 'priority': PRIORITY, 'group': GROUP}
        write_json(HANDOVER / 'scheduled.json', status)
        print(status, flush=True)
        wait_until(args.at)
        if (RUN / 'ACCEPTED.json').is_file():
            print('NAVTEST was completely accepted before the handover', flush=True)
            return
        checkpoint = HANDOVER / 'checkpoint.json'
        snapshot = read(checkpoint) if checkpoint.is_file() else freeze(stop_local())
        submissions = []
        for part in snapshot['shards']:
            task = submit(part)
            submissions.append({'id': task['id'], 'scenes': part['scenes'], 'priority': task['priority']})
            write_json(shard_dir(part['number']) / 'submission.json', task)
        start_cpu_scoring()
        receipt = {'status': 'SUBMITTED', 'time': utc(), 'seed': SEED, 'deadline': args.at.isoformat(),
                   'dsw_committed': snapshot['dsw_committed'], 'remaining': snapshot['remaining'], 'tasks': submissions,
                   'group': GROUP, 'dsw_scoring_session': CPU_SESSION}
        write_json(HANDOVER / 'submitted.json', receipt)
        print(receipt, flush=True)


if __name__ == '__main__':
    main()
