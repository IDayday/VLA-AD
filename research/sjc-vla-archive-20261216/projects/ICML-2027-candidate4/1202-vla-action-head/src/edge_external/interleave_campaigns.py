"""Reissue the unclaimed production shards across the two authorized PPU nodes."""

from datetime import datetime, timezone
from pathlib import Path
import os

from alpa_runner import population
from navsafe_balanced import FORECAST
from navsafe_runner import ROOT as NAV, read, sha, write
from policy import HERE, RUNTIME, TASK
from promote_navsafe_balanced import SPECS, copy_exact, task_file, unclaimed
from submit_campaign import BASELINE, DLC, SECOND_DLC, submit


ALPA = RUNTIME / 'alpasim'
ALPA_GATE = 'c4-e4-alpa-paired-gate-v1'
ALPA_RPC = ALPA_GATE + '-rpc'
NAV_GATE = 'c4-e4-navsafe-paired-gate-v1'
ALPA_AGG = 'c4-e4-alpa-paired-aggregate-v1'
NAV_AGG = 'c4-e4-navsafe-paired-aggregate-v1'
DOUBLE = 'c4-e4-alpa-two-lane-gate-priority-v2'
ARCHIVE = TASK / 'records/edge-cluster/edge-external-interleave-v3-archive'
RELEASE = ARCHIVE / 'receipt.json'
ORIGINALS = ['c4-e4-alpa-two-lane-gate-v1', *(f'c4-e4-alpa-paired-shard-{i:02}-v1' for i in range(4)),
             *(f'c4-e4-navsafe-paired-balanced-{i:02}-v2' for i in range(4)), ALPA_AGG, NAV_AGG]
ALPA_SRC = ('interleave_alpa.sh', 'alpa.sh', 'alpa_runner.py', 'alpa_policy_server.py', 'policy.py',
            'alpa_16card_two_lane.sh', 'alpa_16card_two_lane.py', 'alpa_two_lane.py')
NAV_SRC = ('navsafe_balanced.py', 'navsafe_runner.py', 'navsafe_scene.py', 'navsafe.sh', 'navsafe_policy_python.sh',
           'navsafe_policy_server.py', 'policy.py')


def main():
    physical_rpc = ALPA / 'paired-gate-v1/native-rpc-proof.json'
    dsw_native = ALPA / 'two-lane-dsw-full-v1/official-evaluator-comparison.json'
    dsw_time = ALPA / 'two-lane-dsw-full-v1/comparison.json'
    dsw = read(dsw_native)
    if (read(physical_rpc)['status'] != 'NATIVE_RPC_PLANS_VERIFIED' or not dsw['full_steps'] or not dsw['mixed_scenes']
            or not dsw['same_native'] or not dsw['matches_all_native_score_fields']
            or read(dsw_time)['serial_over_parallel_end_to_end'] <= 1):
        raise ValueError('Existing engineering and physical protocol evidence is incomplete')
    frozen = read(NAV / 'freeze.json')
    schedule = read(FORECAST)
    nav_tokens = [token for batch in schedule['layouts']['4']['shards'] for token in batch]
    alpa_tokens = sorted(population())
    alpa_cases = [alpa_tokens[16:][i::16] for i in range(16)]
    if (len(alpa_tokens) != 875 or sum(map(len, alpa_cases)) != 859 or len(set(nav_tokens)) != 264
            or set(nav_tokens).intersection(frozen['gate_tokens']) or len(set(nav_tokens).union(frozen['gate_tokens'])) != 280
            or schedule['phase_freeze_sha256'] != sha(NAV / 'freeze.json')):
        raise ValueError('The reissued scopes must form the same two complete populations')
    bound = {ident: sha(task_file(ident)) for ident in ORIGINALS}
    if any(not unclaimed(ident) or read(task_file(ident))['group'] != 'c4-vla1202-edge'
           or sha(SPECS / f'{ident}.json') != digest for ident, digest in bound.items()):
        raise ValueError('Leave claimed and independently modified specifications untouched')
    ARCHIVE.mkdir(exist_ok=False)
    registered = []

    def register(ident, command, sources, *, gpus, priority, job, dependencies=(), required=()):
        if task_file(ident).exists():
            raise ValueError(f'Duplicate task id: {ident}')
        submit(ident, command, [HERE / name for name in sources], gpus=gpus, priority=priority, job=job,
               deps=dependencies, gates=[RELEASE, *required])
        registered.append(ident)

    alpa_roots, alpa_ids, nav_labels, nav_ids, device_layout = [], [], [], [], {}
    try:
        register(DOUBLE, ['bash', 'src/edge_external/alpa_16card_two_lane.sh', 'gate', 'two-lane-gate-v1'],
                 ALPA_SRC, gpus=16, priority=-14, job=DLC, dependencies=[ALPA_RPC], required=[physical_rpc, dsw_native, dsw_time])

        def alpa(index, priority):
            ident = f'c4-e4-alpa-paired-interleave-{index:02}-v3'
            job = SECOND_DLC if index % 2 == 0 else DLC
            register(ident, ['bash', 'src/edge_external/interleave_alpa.sh', index], ALPA_SRC, gpus=16, priority=priority,
                     job=job, dependencies=[ALPA_RPC], required=[physical_rpc])
            alpa_roots.append(ALPA / f'two-lane-shard-interleave-{index:02}-v3')
            alpa_ids.append(ident)
            device_layout[ident] = {'job': job, 'priority': priority, 'count': len(alpa_cases[index])}

        def nav(index, priority):
            ident = f'c4-e4-navsafe-paired-interleave-{index:02}-v3'
            label = f'paired-interleave-{index:02}-v3'
            job = DLC if index < 2 else SECOND_DLC
            register(ident, ['{python}', '-B', 'src/edge_external/navsafe_balanced.py', 'launch', label,
                             '--shard', index, '--shards', 4, '--arms', *BASELINE], NAV_SRC, gpus=16, priority=priority,
                     job=job, dependencies=[NAV_GATE], required=[NAV / 'paired-gate-v1/accepted.json', FORECAST])
            nav_ids.append(ident)
            nav_labels.append(label)
            device_layout[ident] = {'job': job, 'priority': priority, 'count': len(schedule['layouts']['4']['shards'][index])}

        # Both nodes start useful AlpaSim work. The next NavSafe pair of shards
        # competes at the same priority as the later, smaller AlpaSim waves.
        alpa(0, -14)
        alpa(1, -14)
        nav(0, -13)
        nav(2, -13)
        for index in range(2, 8):
            alpa(index, -13)
        nav(1, -13)
        nav(3, -13)
        for index in range(8, 16):
            alpa(index, -13)

        for ident in ORIGINALS:
            if not unclaimed(ident) or sha(task_file(ident)) != bound[ident]:
                raise ValueError(f'Scheduling state changed before the archive of {ident}')
            os.rename(task_file(ident), ARCHIVE / f'{ident}.json')
        register(ALPA_AGG, ['bash', 'src/edge_external/alpa.sh', 'aggregate', ALPA / 'paired-aggregate-v1',
                            '--arms', *BASELINE, '--batches', ALPA / 'paired-gate-v1', *alpa_roots], ALPA_SRC,
                 gpus=0, priority=-13, job=DLC, dependencies=[ALPA_GATE, *alpa_ids])
        register(NAV_AGG, ['{python}', '-B', 'src/edge_external/navsafe_runner.py', 'aggregate', 'paired-aggregate-v1',
                           '--arms', *BASELINE, '--batches', 'paired-gate-v1', *nav_labels], NAV_SRC,
                 gpus=0, priority=-13, job=DLC, dependencies=[NAV_GATE, *nav_ids])
        if any(sha(ARCHIVE / f'{ident}.json') != digest for ident, digest in bound.items()):
            raise ValueError('Archived task signatures did not verify')
        write(RELEASE, {'time_utc': datetime.now(timezone.utc).isoformat(), 'unmodified_completed_gates': [ALPA_GATE, ALPA_RPC],
                        'unmodified_navsafe_gate': NAV_GATE, 'old_specs_sha256': bound, 'production': device_layout,
                        'new_specs_sha256': {ident: sha(task_file(ident)) for ident in registered},
                        'alpa_gate_id': DOUBLE, 'aggregate_ids': [ALPA_AGG, NAV_AGG], 'alpa_full_cases': alpa_cases,
                        'navsafe_schedule_sha256': sha(FORECAST), 'eval875': 875, 'navsafe_s0': 280})
    except BaseException:
        for ident in reversed(registered):
            if not unclaimed(ident):
                raise RuntimeError(f'The staged task unexpectedly became runnable: {ident}')
            os.rename(task_file(ident), ARCHIVE / f'{ident}.cancelled.json')
        for ident, digest in bound.items():
            backup = ARCHIVE / f'{ident}.json'
            if backup.is_file() and sha(backup) == digest and not task_file(ident).exists() and unclaimed(ident):
                copy_exact(backup, task_file(ident))
                copy_exact(backup, SPECS / f'{ident}.json')
        raise
    print(RELEASE)


if __name__ == '__main__':
    main()
