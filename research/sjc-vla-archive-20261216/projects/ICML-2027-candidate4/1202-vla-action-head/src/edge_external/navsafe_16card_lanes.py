"""Validate two genuine independently rendered NavSafe lanes per physical PPU."""

import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, sleep

from local_c4_entry import ARMS
from navsafe_runner import HERE, ROOT, read, sha, write
from submit_campaign import BASELINE
from throughput_navsafe import compare


OUTPUT = ROOT / 'two-lane-physical-v1'
PLAN = ROOT / 'two-lane-physical-cases.json'
DSW = ROOT / 'two-lane-dsw-finish-v2/comparison.json'
CONTROL_ARMS = (*BASELINE, *ARMS, 'expert')
SOURCE_GROUPS = ('paired-gate-v1', 'paired-interleave-00-v3', 'paired-interleave-02-v3')


def prepare():
    witness = read(DSW)
    if not witness['same_all'] or witness['speedup'] <= 1 or len(witness['comparisons']) != 2:
        raise ValueError('Need two fully closed, numerically equivalent distinct-scene DSW episodes')
    freeze = ROOT / 'freeze.json'
    lock = read(freeze)
    inputs = {row['token']: row for row in lock['rows']}
    all_cases = {True: [], False: []}
    sizes = {}
    for label in SOURCE_GROUPS:
        batch = ROOT / label
        signed = read(batch / 'accepted.json')
        if signed['status'] != 'VERIFIED_REAL_NAVSAFE_ROLLOUTS' or signed['freeze_sha256'] != sha(freeze):
            raise ValueError(f'Cannot use absent verified throughput planning durations: {batch}')
        for token in signed['scenes']:
            outcomes = [read(batch/'episodes'/token/arm/'accepted.json') for arm in BASELINE]
            if any(outcome['state'] != 'SCORED' for outcome in outcomes):
                continue
            frames = []
            for outcome in outcomes:
                native = Path(outcome['run']) / 'navsafe_metrics.json'
                if sha(native) != outcome['metric_sha256']:
                    raise ValueError(f'Changed case timing source: {native}')
                frames.append(read(native)['frames']['total'])
            sizes[token] = frames
            all_cases[inputs[token]['edited']].append(token)
    if any(len(rows) < 16 for rows in all_cases.values()):
        raise ValueError('Need 16 distinct physically edited and 16 distinct unedited timing witnesses')
    cases = [sorted(all_cases[flag], key=lambda token: (abs(max(sizes[token]) - 70), token))[:16] for flag in (False, True)]
    order = [token for p in zip(*cases, strict=True) for token in p]
    rows = [{'token': token, 'arm': CONTROL_ARMS[i%len(CONTROL_ARMS)], 'edited': inputs[token]['edited'],
             'earlier_running_frames': sizes[token]} for i,token in enumerate(order)]
    result = {'cases': rows, 'basis': 'Previously accepted episode durations and edited/unedited source status, scores unused',
              'freeze_sha256': sha(freeze), 'dsw_proof_sha256': sha(DSW)}
    if PLAN.exists() and read(PLAN) != result:
        raise ValueError('Throughput witnesses were already frozen')
    write(PLAN, result)


def used_memory(devices):
    data = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,memory.total', '--format=csv,noheader,nounits'],
                                   text=True, timeout=10)
    result = {}
    for line in data.splitlines():
        idx, used, total = (value.strip() for value in line.split(','))
        result[idx] = int(used), int(total)
    if set(result) != set(devices) or any(total - used < 10240 for used,total in result.values()):
        raise ValueError('All 16 physically assigned PPUs must be visible and leave at least 10 GiB free')
    return [result[idx][0] for idx in devices]


def run(root, phase, tasks, devices, deadline):
    children = []
    peak = [0] * len(devices)
    cores = sorted(os.sched_getaffinity(0))
    start = monotonic()
    try:
        for i, row in enumerate(tasks):
            out = root / phase / row['token']
            out.mkdir(parents=True)
            device_slot = (i + i // len(devices)) % len(devices)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[device_slot], NAVSAFE_PPU_SCENE=row['token'],
                       EDGE_NAVSAFE_ENGINEERING='0', EDGE_NAVSAFE_CACHE=str(out/'cache'), EDGE_NAVSAFE_THROUGHPUT_CAMERA_TRACE=str(out/'frames.jsonl'))
            affinity = ','.join(map(str, cores[i::len(tasks)]))
            with (out/'run.log').open('x') as log:
                child = subprocess.Popen(['taskset', '-c', affinity, HERE/'throughput_navsafe.sh', row['token'], out, row['arm']],
                                         env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            children.append(child)
        while True:
            peak = list(map(max, peak, used_memory(devices)))
            states = [child.poll() for child in children]
            if any(code not in (None, 0) for code in states):
                raise RuntimeError(f'NavSafe physical throughput phase {phase} ended unexpectedly: {states}')
            if all(code == 0 for code in states):
                return monotonic() - start, peak
            if monotonic() > deadline:
                raise TimeoutError(f'Incomplete full native NavSafe physics in bounded phase {phase}')
            sleep(4)
    finally:
        unfinished = [child for child in children if child.poll() is None]
        for child in unfinished:
            os.killpg(child.pid, signal.SIGTERM)
        for child in unfinished:
            try:
                child.wait(timeout=12)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()


def validate():
    plan = read(PLAN)
    if plan['freeze_sha256'] != sha(ROOT/'freeze.json') or plan['dsw_proof_sha256'] != sha(DSW):
        raise ValueError('Changed source freeze or previously measured single-card witness')
    tasks = plan['cases']
    if len({row['token'] for row in tasks}) != 32 or set(row['arm'] for row in tasks) != set(CONTROL_ARMS):
        raise ValueError('Expected 32 distinct scene reconstructions and each scheduled actor')
    devices = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if len(devices) != 16 or len(set(devices)) != 16 or not all(devices):
        raise ValueError('This check requires the genuinely assigned 16 physical PPUs')
    OUTPUT.mkdir(exist_ok=False)
    expiry = monotonic() + 2400
    serial_1, _ = run(OUTPUT, 'serial', tasks[:16], devices, expiry)
    serial_2, _ = run(OUTPUT, 'serial', tasks[16:], devices, expiry)
    parallel, memory = run(OUTPUT, 'dual', tasks, devices, expiry)
    rows = [compare(OUTPUT/'serial'/item['token'], OUTPUT/'dual'/item['token'], item['token'], item['arm']) for item in tasks]
    same = all(all(value for name, value in case.items() if name.startswith('same_')) for case in rows)
    speedup = (serial_1 + serial_2) / parallel
    result = {'status': 'NAVSAFE_PHYSICAL_TWO_LANES_EQUIVALENT_FASTER' if same and speedup > 1 else 'KEEP_NAVSAFE_SINGLE_LANE',
              'full_scenes': len(rows), 'devices': devices, 'arms': CONTROL_ARMS, 'same_outputs': same, 'serial_wall_s': serial_1 + serial_2,
              'concurrent_wall_s': parallel, 'speedup': speedup, 'peak_hbm_mib': memory, 'plan_sha256': sha(PLAN), 'scenes': rows}
    write(OUTPUT/'comparison.json', result)
    if result['status'] == 'NAVSAFE_PHYSICAL_TWO_LANES_EQUIVALENT_FASTER':
        write(OUTPUT/'accepted.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'gate'))
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    if args.mode == 'prepare':
        prepare()
    else:
        validate()
