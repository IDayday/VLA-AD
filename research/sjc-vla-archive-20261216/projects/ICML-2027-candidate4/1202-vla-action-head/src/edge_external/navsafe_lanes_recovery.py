"""Complete the 16-PPU NavSafe throughput check with its original serial witnesses."""

import argparse
from datetime import datetime
import os
import signal
import sys
from time import monotonic

import promote_navsafe_lanes
from interleave_campaigns import NAV_SRC, RUNTIME
from local_c4_entry import ADAPTER
from navsafe_16card_lanes import CONTROL_ARMS, DSW, OUTPUT as PREVIOUS, PLAN, ROOT, run
from navsafe_runner import actions, read, sha, write
from promote_navsafe_balanced import POOL
from submit_campaign import HERE, SECOND_DLC, submit
from throughput_navsafe import compare


ORIGINAL = 'c4-e4-navsafe-two-lane-physical-v1'
RECOVERY = 'c4-e4-navsafe-two-lane-physical-reuse-v2'
PROMOTION = 'c4-e4-navsafe-two-lane-promote-reuse-v2'
NEXT_OLD = 'c4-e4-navsafe-paired-interleave-03-v3-navprio'
NEXT_NEW = 'c4-e4-lc-navsafe-balanced-shard-00-v1-navprio'
OUTPUT = ROOT / 'two-lane-physical-reuse-v2'
WITNESS = RUNTIME / 'navsafe-two-lane-serial-witness.json'
SHARD_RESUME = RUNTIME / 'navsafe-shard-resume-v1.json'
NATIVE_FILES = ('frames.jsonl', 'policy.jsonl', 'navsafe_metrics.json', 'plan_records.json',
                'trajectory.npy', 'vehicle_states.npy', 'run_meta.json')


def serial_witness():
    receipt = POOL / 'results' / f'{ORIGINAL}.json'
    log = POOL / 'claims' / ORIGINAL / 'output.log'
    stop = read(receipt)
    if (stop['status'] != 'FAILED' or stop['node'] != SECOND_DLC + '-master-0'
            or 'TimeoutError: Incomplete full native NavSafe physics in bounded phase dual' not in log.read_text()):
        raise ValueError('Only reuse the original physical pair stopped after both serial waves')
    plan = read(PLAN)
    if (plan['freeze_sha256'] != sha(ROOT/'freeze.json') or plan['dsw_proof_sha256'] != sha(DSW)
            or len({row['token'] for row in plan['cases']}) != 32 or set(row['arm'] for row in plan['cases']) != set(CONTROL_ARMS)):
        raise ValueError('Unexpected 32-scene serial witness configuration')
    elapsed_bounds, files = [], {}
    for rows in (plan['cases'][:16], plan['cases'][16:]):
        starts, scores = [], []
        for row in rows:
            case = row['token']
            root = PREVIOUS / 'serial' / case
            metrics, meta = [read(root / filename) for filename in ('navsafe_metrics.json', 'run_meta.json')]
            if metrics['status'] != 'scored' or metrics['scenario']['token'] != case or metrics['source'] != str(root) or not actions(root, False)['decisions']:
                raise ValueError(f'Serial native execution was not complete for {case}')
            files[case] = {name: sha(root / name) for name in NATIVE_FILES}
            starts.append(datetime.fromisoformat(meta['timestamp_utc']).timestamp())
            scores.append((root / 'navsafe_metrics.json').stat().st_mtime)
        elapsed_bounds.append(max(scores) - min(starts))
    if min(elapsed_bounds) <= 0:
        raise ValueError('Invalid in-process serial timing')
    return {'status': 'NAVSAFE_PHYSICAL_SERIAL_NATIVE_WITNESSES', 'failed_attempt': ORIGINAL,
            'source_receipt_sha256': sha(receipt), 'source_log_sha256': sha(log), 'node': stop['node'],
            'serial_native_files': files, 'serial_wave_lower_bounds_s': elapsed_bounds, 'plan_sha256': sha(PLAN),
            'timing': 'Earliest in-process run metadata timestamp to latest native file write per completed serial wave'}


def validate():
    locked = read(WITNESS)
    if locked != serial_witness():
        raise ValueError('Original serial witness files or timing changed since recovery was locked')
    devices = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if len(devices) != 16 or len(set(devices)) != 16 or not all(devices):
        raise ValueError('Recovery requires sixteen physical PPUs')
    OUTPUT.mkdir(exist_ok=False)
    cases = read(PLAN)['cases']
    lower_bound = sum(locked['serial_wave_lower_bounds_s'])
    concurrent, memory = run(OUTPUT, 'dual', cases, devices, monotonic() + lower_bound + 5)
    compared = [compare(PREVIOUS/'serial'/case['token'], OUTPUT/'dual'/case['token'], case['token'], case['arm']) for case in cases]
    same = all(all(v for k, v in row.items() if k.startswith('same_')) for row in compared)
    status = 'NAVSAFE_PHYSICAL_TWO_LANES_EQUIVALENT_FASTER' if same and concurrent < lower_bound else 'KEEP_NAVSAFE_SINGLE_LANE'
    result = {'status': status, 'full_scenes': len(compared), 'devices': devices, 'arms': CONTROL_ARMS,
              'same_outputs': same, 'serial_wall_lower_bound_s': lower_bound, 'concurrent_wall_s': concurrent,
              'speedup': lower_bound / concurrent, 'throughput_is_lower_bound': True, 'peak_hbm_mib': memory,
              'plan_sha256': sha(PLAN), 'serial_witness_sha256': sha(WITNESS), 'scenes': compared}
    write(OUTPUT/'comparison.json', result)
    if status == 'NAVSAFE_PHYSICAL_TWO_LANES_EQUIVALENT_FASTER':
        write(OUTPUT/'accepted.json', result)


def stage():
    accepted_serial = serial_witness()
    if WITNESS.exists() and read(WITNESS) != accepted_serial:
        raise ValueError('The serial witness was already locked to different data')
    write(WITNESS, accepted_serial)
    code = list(dict.fromkeys((*NAV_SRC, *ADAPTER, 'navsafe_lanes_recovery.py', 'navsafe_16card_lanes.py', 'throughput_navsafe.py',
                             'promote_navsafe_lanes.py', 'navsafe_balanced_lanes.py', 'promote_navsafe_balanced.py',
                             'prioritize_navsafe.py', 'stage_navsafe_expert.py')))
    command = ['{python}', '-B', 'src/edge_external/navsafe_lanes_recovery.py']
    submit(RECOVERY, [*command, 'gate'], [HERE/x for x in code], gpus=16, priority=-17, job=SECOND_DLC,
           deps=[NEXT_OLD, NEXT_NEW], gates=[WITNESS, PLAN])
    submit(PROMOTION, [*command, 'promote'], [HERE/x for x in code], gpus=0, priority=-17, job=SECOND_DLC,
           deps=[RECOVERY], gates=[WITNESS, PLAN])


def promote():
    promote_navsafe_lanes.GATE = RECOVERY
    promote_navsafe_lanes.OUTPUT = OUTPUT
    if SHARD_RESUME.is_file():
        previous = promote_navsafe_lanes.frozen_tasks
        resumed = read(SHARD_RESUME)

        def frozen_tasks():
            definitions, aggregates = previous()
            for original in resumed['replacements']:
                definitions.pop(original, None)
            for aggregate in aggregates.keys() & resumed['new_task_sha256'].keys():
                aggregates[aggregate] = resumed['new_task_sha256'][aggregate]
            return definitions, aggregates

        promote_navsafe_lanes.frozen_tasks = frozen_tasks
    promote_navsafe_lanes.promote()


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'stage', 'gate', 'promote'))
    mode = parser.parse_args().mode
    if mode == 'prepare':
        write(WITNESS, serial_witness())
    elif mode == 'stage':
        stage()
    elif mode == 'gate':
        validate()
    else:
        promote()
