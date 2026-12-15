"""Run unchanged balanced NavSafe shards on the two physically verified lanes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from queue import Queue
import socket
from unittest.mock import patch

import navsafe_balanced as scheduler
from local_c4_entry import ARMS, navsafe as local_navsafe
from navsafe_16card_lanes import OUTPUT
from navsafe_runner import read, sha, write


ACCEPTED = OUTPUT / 'accepted.json'
RECOVERED = OUTPUT.with_name('two-lane-physical-reuse-v2') / 'accepted.json'
SINGLE = scheduler.launch


def launch(args):
    proof = ACCEPTED if ACCEPTED.is_file() else RECOVERED
    gate = read(proof)
    if (gate['status'] != 'NAVSAFE_PHYSICAL_TWO_LANES_EQUIVALENT_FASTER' or gate['full_scenes'] != 32 or len(gate['devices']) != 16
            or not gate['same_outputs'] or gate['speedup'] <= 1 or not set(args.arms).issubset(gate['arms'])):
        raise ValueError('Need the accepted physical throughput gate for these exact NavSafe readouts')
    freeze = scheduler.ROOT / 'freeze.json'
    certificate = sha(freeze)
    lock = read(freeze)
    schedule = read(scheduler.FORECAST)
    if (schedule['phase_freeze_sha256'] != certificate or scheduler.weights() != lock['frozen_weights']
            or any(sha(path) != expected for path, expected in lock['sources_sha256'].items())):
        raise ValueError('The production scene, sensor or frozen policy bindings changed')
    names = schedule['layouts'][str(args.shards)]['shards'][args.shard]
    frozen_scenes = {row['token']: row for row in lock['rows']}
    devices = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if len(devices) != 16 or len(set(devices)) != 16 or not all(devices):
        raise ValueError('Expected sixteen separately assigned physical PPUs')
    work = Queue()
    for token in names:
        work.put_nowait(frozen_scenes[token])
    root = scheduler.ROOT / args.output
    root.mkdir(exist_ok=True)
    errors = []
    with ThreadPoolExecutor(max_workers=32) as executor:
        futures = [executor.submit(scheduler.run_lane, slot, device, args.arms, root, work)
                   for slot, device in enumerate(devices + devices)]
        for future in futures:
            try:
                future.result()
            except RuntimeError as error:
                errors.append(str(error))
    if errors:
        # Re-enter the original single-lane path once all lane processes have
        # exited. It verifies completed native receipts and only reruns gaps.
        write(root/'two-lane-resume.json', {'failed_children': errors, 'retry': 'original single-lane scheduler'})
        SINGLE(args)
        return
    write(root/'accepted.json', {'status': 'VERIFIED_REAL_NAVSAFE_ROLLOUTS', 'mode': 'full', 'arms': args.arms, 'scenes': sorted(names),
                                'devices': devices, 'hostname': socket.gethostname(), 'freeze_sha256': certificate,
                                'schedule_sha256': sha(scheduler.FORECAST), 'physical_lane_gate_sha256': sha(proof)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output')
    parser.add_argument('--shard', type=int, choices=range(4), required=True)
    parser.add_argument('--arms', nargs='+', required=True)
    parser.add_argument('--local', action='store_true')
    args = parser.parse_args()
    args.shards = 4
    if args.local:
        if tuple(args.arms) != ARMS:
            raise ValueError('Use both frozen local-consensus actors in their declared order')
        with patch.object(scheduler, 'launch', launch):
            local_navsafe(['balanced', args.output, '--shard', str(args.shard)])
    else:
        launch(args)


if __name__ == '__main__':
    main()
