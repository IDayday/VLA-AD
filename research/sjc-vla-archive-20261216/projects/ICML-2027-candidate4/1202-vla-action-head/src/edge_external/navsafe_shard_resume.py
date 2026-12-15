"""Resume one timed-out NavSafe arm while the other cards score the frozen native expert."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from queue import Queue
import socket
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import navsafe_balanced as scheduler
import navsafe_runner as native
from local_c4_entry import ARMS, navsafe as local_navsafe
from navsafe_expert_comparison import EXPERT_NAMES, LOCAL, LOCAL_NAMES
from navsafe_live_comparisons import ready_episodes


HARD_TOKEN = '18b5995484435fbe'
PAIR_TIMEOUT_SECONDS = 5400
ROOT = scheduler.ROOT
GATE = ROOT / 'expert-matched-gate-v1/accepted.json'


def frozen_group(args):
    freeze = scheduler.ROOT / 'freeze.json'
    certificate = native.sha(freeze)
    lock = native.read(freeze)
    schedule = native.read(scheduler.FORECAST)
    if (schedule['phase_freeze_sha256'] != certificate or scheduler.weights() != lock['frozen_weights']
            or any(native.sha(path) != expected for path, expected in lock['sources_sha256'].items())):
        raise ValueError('Scene, cameras, native execution or model binding changed for a resumed NavSafe group')
    roster = schedule['layouts']['4']['shards'][args.shard]
    rows = {row['token']: row for row in lock['rows']}
    return certificate, roster, rows


def accept(root, args, certificate, roster, devices):
    observed = {arm: ready_episodes(scheduler.ROOT, root.name, arm, roster, certificate) for arm in args.arms}
    for case in roster:
        if any(case not in values for values in observed.values()):
            raise ValueError(f'Missing a native receipt at resumption: {case}')
        if len(args.arms) > 1 and observed[args.arms[0]][case]['observed']['first'] != observed[args.arms[1]][case]['observed']['first']:
            raise ValueError(f'Resumed NavSafe raw inputs differ on {case}')
    native.write(root/'accepted.json', {'status': 'VERIFIED_REAL_NAVSAFE_ROLLOUTS', 'mode': 'full', 'arms': args.arms,
                                        'scenes': sorted(roster), 'devices': devices, 'hostname': socket.gethostname(),
                                        'freeze_sha256': certificate, 'schedule_sha256': native.sha(scheduler.FORECAST)})


def recover_pair(args):
    certificate, roster, rows = frozen_group(args)
    root = scheduler.ROOT / args.output
    device, = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    found = {arm: ready_episodes(scheduler.ROOT, root.name, arm, roster, certificate) for arm in args.arms}
    missing = {(case, arm) for arm, present in found.items() for case in roster if case not in present}
    if not missing.issubset({(HARD_TOKEN, ARMS[1])}):
        raise ValueError(f'Unexpected missing episode outside the precisely frozen timeout recovery: {missing}')
    if missing:
        original_run = native.subprocess.run

        def longer_wallclock(command, **kwargs):
            kwargs['timeout'] = PAIR_TIMEOUT_SECONDS
            return original_run(command, **kwargs)

        with patch.object(native, 'subprocess', SimpleNamespace(run=longer_wallclock, STDOUT=subprocess.STDOUT)):
            native.settle(root, rows[HARD_TOKEN], ARMS[1], device, 16, False)
    accept(root, args, certificate, roster, [device])


def run_expert():
    proof = native.read(GATE)
    if proof['status'] != 'VERIFIED_REAL_NAVSAFE_ROLLOUTS' or proof['arms'] != ['expert'] or len(proof['scenes']) != 16:
        raise ValueError('Expect the accepted same-input native expert gate')
    args = SimpleNamespace(shard=0, output=EXPERT_NAMES[1], arms=['expert'])
    devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(devices) != 15 or len(set(devices)) != 15 or not all(devices):
        raise ValueError('Run the expert on the 15 remaining physical PPUs')
    certificate, roster, rows = frozen_group(args)
    work = Queue()
    for case in roster:
        work.put_nowait(rows[case])
    root = scheduler.ROOT / args.output
    root.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=len(devices)) as executor:
        futures = [executor.submit(scheduler.run_lane, work, slot, device, args.arms, root) for slot, device in enumerate(devices)]
        for future in futures:
            future.result()
    accept(root, args, certificate, roster, devices)


def run_joint():
    devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if len(devices) != 16 or len(set(devices)) != 16 or not all(devices):
        raise ValueError('Run the local-duplicate-free queue with the original 16 physical PPUs')
    cases = ('resume-pair', 'expert-shard')
    allocations = (devices[:1], devices[1:])
    with ThreadPoolExecutor(max_workers=2) as executor:
        runs = [executor.submit(subprocess.run, [sys.executable, '-B', __file__, process],
                                env=dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(pool)), check=True)
                for process, pool in zip(cases, allocations, strict=True)]
        for future in runs:
            future.result()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('joint', 'resume-pair', 'expert-shard'))
    mode = parser.parse_args().mode
    if mode == 'joint':
        run_joint()
    elif mode == 'expert-shard':
        run_expert()
    else:
        if not (LOCAL / LOCAL_NAMES[1]).is_dir():
            raise ValueError('Expected the unchanged native data from the original failed shard')
        with patch.object(scheduler, 'launch', recover_pair):
            local_navsafe(['balanced', LOCAL_NAMES[1], '--shard', '0'])
