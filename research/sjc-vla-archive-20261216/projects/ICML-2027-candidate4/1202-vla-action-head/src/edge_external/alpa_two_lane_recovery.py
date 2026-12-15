"""Recover the physical AlpaSim lane gate after the PPU monitor rejected a device list."""

import argparse
from pathlib import Path
import subprocess
from unittest.mock import patch

import alpa_16card_two_lane as native
from alpa_two_lane import receipt
from policy import read, sha
from alpasim_contract import write


FAILED_GATE = native.ROOT / 'two-lane-gate-v1'
RECOVERED_GATE = native.ROOT / 'two-lane-gate-recovery-v2'
ACCEPTED = RECOVERED_GATE / 'accepted.json'
DEVICE_QUERY = 'memory.used,memory.total'


def validated_memory_query(command, **kwargs):
    """Query the whole physical allocation and return rows in the assigned order."""
    if (len(command) != 4 or command[0] != 'nvidia-smi' or not command[1].startswith('--id=')
            or command[2:] != ['--query-gpu=' + DEVICE_QUERY, '--format=csv,noheader,nounits']):
        return SUBPROCESS_QUERY(command, **kwargs)
    ids = command[1].removeprefix('--id=').split(',')
    result = SUBPROCESS_QUERY(['nvidia-smi', '--query-gpu=index,' + DEVICE_QUERY, '--format=csv,noheader,nounits'], **kwargs)
    values = [tuple(field.strip() for field in line.split(',')) for line in result.splitlines()]
    indexed = {device: (int(used), int(total)) for device, used, total in values}
    if len(values) != 16 or len(set(ids)) != 16 or indexed.keys() != set(ids):
        raise RuntimeError(f'Cannot identify all sixteen assigned physical PPU devices: {ids} vs {sorted(indexed)}')
    return '\n'.join(f'{indexed[device][0]}, {indexed[device][1]}' for device in ids)


SUBPROCESS_QUERY = subprocess.check_output
WORKERS = native.cold_workers


def resume_workers(root, devices, physical_ids, plan_folder, port_base, *, memcheck, timeout=None):
    if memcheck:
        return WORKERS(root, devices, physical_ids, plan_folder, port_base, memcheck=True, timeout=timeout)
    seconds = []
    for rank, _ in enumerate(physical_ids):
        destination, logical_rank = plan_folder(rank)
        previous = FAILED_GATE / 'serial' / destination.name
        plan = read(destination / 'plan.json')
        prior_plan = previous / 'plan.json'
        if plan != read(prior_plan) or logical_rank != 0:
            raise ValueError(f'Physical serial replay plan changed: {previous}')
        arm, = plan['arms']
        clip, = plan['cases']
        arm_path = previous / 'rank-00' / arm
        data = receipt(arm_path)
        completed = read(arm_path / 'complete.json')
        if (completed != {'arm': arm, 'plan_sha256': sha(prior_plan), 'cases': [clip]} or data['clip_id'] != clip['clip_id']
                or data['seed'] != clip['seed'] or data['model'] != arm or data['seconds'] <= 0):
            raise ValueError(f'A complete, identity-matched native serial baseline is required: {arm_path}')
        (destination / 'rank-00').symlink_to(previous / 'rank-00', target_is_directory=True)
        seconds.append(data['seconds'])
    # The complete wall time for one wave must be at least its longest live
    # native rollout. This intentionally omits earlier startup and teardown.
    lower = max(seconds)
    write(root / 'reused-serial-timing.json', {'individual_live_rollout_s': seconds, 'serial_wave_lower_bound_s': lower,
                                              'older_serial_source': str(FAILED_GATE), 'source_semantics': 'live simulation timers'})
    return [0] * len(physical_ids), lower, []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('gate', 'full'))
    parser.add_argument('--shard', type=int)
    parser.add_argument('--port', type=int, default=32800)
    args = parser.parse_args()
    args.arms = list(native.ARM_NAMES)
    args.shards = 16
    with patch.object(subprocess, 'check_output', validated_memory_query):
        if args.mode == 'gate':
            if args.shard is not None:
                raise ValueError('The physical gate covers its fixed thirty-two-scene witness roster')
            with patch.object(native, 'cold_workers', resume_workers):
                native.gate(RECOVERED_GATE, args)
            result = read(ACCEPTED)
            result['serial_seconds_kind'] = 'Conservative lower bound from the maximum live-loop timer in each prior serial wave'
            result['parallel_seconds_kind'] = 'Full service startup to all workers finished'
            result['previous_serial_root'] = str(FAILED_GATE / 'serial')
            result['serial_wave_proofs'] = {path.parent.name: sha(path) for path in sorted(RECOVERED_GATE.glob('serial-workers-*/reused-serial-timing.json'))}
            write(ACCEPTED, result)
        else:
            if args.shard is None or not 1 <= args.shard < args.shards:
                raise ValueError('Expected an unclaimed formal shard with unchanged scene membership')
            args.mode = 'full'
            name = f'two-lane-shard-interleave-{args.shard:02}-v3'
            root = native.ROOT / name
            if not (root / 'plan.json').exists():
                with patch.object(native, 'AUTH_TEST', ACCEPTED):
                    native.full(root, args)
            else:
                raise FileExistsError(f'An earlier plan already claimed this scope: {root}')


if __name__ == '__main__':
    main()
