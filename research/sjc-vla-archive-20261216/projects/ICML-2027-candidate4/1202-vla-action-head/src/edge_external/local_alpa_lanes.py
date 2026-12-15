"""Use the matched physical AlpaSim lane check for the source-local pair."""

import argparse
import asyncio
from contextlib import ExitStack
from pathlib import Path
import signal
import socket
import subprocess
import sys
from unittest.mock import patch

import alpa_16card_two_lane as physical
import alpa_runner as benchmark
from alpa_two_lane import native_metrics, policy_trace, receipt, streams
from alpa_two_lane_port_retry import PROOF as OLD_GATE, PORT
from alpa_two_lane_recovery import validated_memory_query
from alpasim_parallel_trace import requested_length
from local_c4_entry import ARMS, HERE, RUNTIME, alpasim, identities, read, sha


ROOT = RUNTIME / 'alpasim/local-consensus'
SERIAL_GATE = ROOT / 'paired-gate-v1'
GATE = ROOT / 'two-lane-physical-local-v1'
ACCEPTED = GATE / 'accepted.json'
SPAWN = subprocess.Popen
METRICS = ('Scene Score (0-1)', 'At-fault Incident Distance (km)', 'rollouts_with_at_fault_incident',
           'observed_distance_km_all_repetitions')


def spawn_local(command, **options):
    original = str(HERE / 'alpa_runner.py')
    if isinstance(command, list) and original in command:
        command = [str(HERE / 'local_c4_entry.py') if item == original else item for item in command]
        options['env'] = {**options['env'], 'C4_EXTERNAL_LOCAL_DOMAIN': 'alpasim'}
    return SPAWN(command, **options)


def ports_available():
    lo, hi = map(int, Path('/proc/sys/net/ipv4/ip_local_port_range').read_text().split())
    planned = range(PORT, PORT + 32 * 16)
    if max(PORT, lo) <= min(planned[-1], hi):
        return False
    try:
        with ExitStack() as handles:
            for port in planned:
                connection = handles.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
                connection.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                connection.bind(('127.0.0.1', port))
    except OSError:
        return False
    return True


def workers(root, devices, placement, coordinates):
    with patch.object(subprocess, 'Popen', spawn_local), patch.object(subprocess, 'check_output', validated_memory_query):
        return physical.cold_workers(root, devices, placement, coordinates, PORT, memcheck=True)


def gate():
    source = read(SERIAL_GATE / 'native-rpc-proof.json')
    source_plan = SERIAL_GATE / 'plan.json'
    plan = read(source_plan)
    if (source['status'] != 'NATIVE_RPC_PLANS_VERIFIED' or source['plan_sha256'] != sha(source_plan)
            or plan['ranks'] != 16 or tuple(plan['arms']) != ARMS or len(plan['cases']) != 16
            or len(source['records']) != 32 or read(OLD_GATE)['status'] != 'EQUIVALENT_TWO_LANE_FASTER'):
        raise ValueError('Need the local pair native physical solo gate and validated renderer concurrency')
    if not ports_available():
        raise ValueError('No safe native service allocation for the local-consensus benchmark')
    GATE.mkdir()
    for index, case in enumerate(plan['cases']):
        for ai, arm in enumerate(ARMS):
            root = GATE / f'lane-{16*ai+index:02}'
            benchmark.write(root / 'plan.json', {**plan, 'cases': [case], 'ranks': 1, 'arms': [arm]})
    device = benchmark.selected_devices('gate')
    placement = [*range(16), *((i+8) % 16 for i in range(16))]
    codes, wall, peak = workers(GATE/'parallel-workers', device, placement, lambda i: (GATE/f'lane-{i:02}', 0))
    if any(codes):
        raise RuntimeError(f'One or more native local-consensus lane runs failed: {codes}')
    values = {arm: {key: [] for key in ('serial', 'concurrent')} for arm in ARMS}
    cfg = {}
    cases, serial_seconds = {}, []
    for index, case in enumerate(plan['cases']):
        wave = []
        for ai, arm in enumerate(ARMS):
            run = SERIAL_GATE / f'rank-{index:02}' / arm
            lane = GATE / f'lane-{16*ai+index:02}' / 'rank-00' / arm
            first, second = receipt(run), receipt(lane)
            if (first['clip_id'], second['clip_id'], first['model'], second['model']) != (case['clip_id'], case['clip_id'], arm, arm):
                raise ValueError('Native local-consensus witness files do not belong to the frozen arm/case pair')
            native_windows = [requested_length(Path(x['rollout_directory']) / 'rollout.asl') for x in (first, second)]
            checks = {'same_window': native_windows[0] == native_windows[1], 'same_native_streams': streams(first) == streams(second),
                      'same_actual_actions': policy_trace(run, first) == policy_trace(lane, second),
                      'same_native_metrics': native_metrics(first).equals(native_metrics(second))}
            cases.setdefault(case['clip_id'], {})[arm] = checks
            values[arm]['serial'].append(first)
            values[arm]['concurrent'].append(second)
            cfg[arm, 'serial'], cfg[arm, 'concurrent'] = run / 'eval-config.yaml', lane / 'eval-config.yaml'
            wave.append(first['seconds'])
        serial_seconds.append(sum(wave))
    benchmark.prior_stack()
    from aggregate_campaign import aggregate

    metrics = {arm: {} for arm in ARMS}
    for arm, modes in values.items():
        for mode, entries in modes.items():
            official = aggregate(entries, GATE / 'official' / mode / arm, cfg[arm, mode])
            metrics[arm][mode] = {name: official[name] for name in METRICS}
    lower = max(serial_seconds)
    equivalent = (all(all(all(case.values()) for case in arms.values()) for arms in cases.values())
                  and all(arm['serial'] == arm['concurrent'] for arm in metrics.values()))
    report = {'status': 'EQUIVALENT_LOCAL_PAIR_TWO_LANES_FASTER' if equivalent and lower > wall else 'LOCAL_PAIR_TWO_LANES_NOT_PROMOTED',
              'physical_devices': device, 'verified_rollouts': 32, 'paired_scenes': 16, 'raw_checks': cases,
              'official_metrics': metrics, 'serial_end_to_end_lower_s': lower, 'parallel_end_to_end_s': wall,
              'minimum_speedup': lower/wall, 'peak_hbm_mib': peak, 'local_solo_rpc_sha256': sha(SERIAL_GATE / 'native-rpc-proof.json'),
              'shared_renderer_gate_sha256': sha(OLD_GATE)}
    benchmark.write(GATE / 'comparison.json', report)
    if report['status'] == 'EQUIVALENT_LOCAL_PAIR_TWO_LANES_FASTER':
        benchmark.write(ACCEPTED, report)


def full(root, args):
    if not ACCEPTED.is_file() or not ports_available():
        alpasim(['full', str(root), '--shard', str(args.shard), '--shards', str(args.shards), '--arms', *ARMS])
        return
    accepted = read(ACCEPTED)
    if (accepted['status'] != 'EQUIVALENT_LOCAL_PAIR_TWO_LANES_FASTER' or accepted['verified_rollouts'] != 32
            or accepted['paired_scenes'] != 16 or accepted['minimum_speedup'] <= 1):
        raise ValueError('An independent local-consensus physical throughput receipt is required for double lanes')
    benchmark.ARMS, benchmark.weights = ARMS, identities
    benchmark.__file__ = str(HERE / 'local_c4_entry.py')
    args.arms = list(ARMS)
    devices = benchmark.selected_devices(args.mode)
    placement = [*range(16), *range(16)]
    plan = benchmark.make_plan(root, args, [devices[i] for i in placement])
    codes, wall, peak = workers(root/'lane-workers', devices, placement, lambda i: (root, i))
    benchmark.write(root/'ranks.json', {'exit_codes': codes, 'devices': devices, 'paired_warm_lane_seconds': wall, 'peak_hbm_mib': peak})
    if any(codes):
        raise RuntimeError(f'Assigned local-consensus physical lane failed: {codes}')
    data, _ = asyncio.run(benchmark.gather([root], args.arms, full=False))
    benchmark.write(root/'accepted.json', {'status': 'VERIFIED_REAL_ALPASIM_ROLLOUTS', 'mode': 'full', 'scenes': len(data),
                    'arms': args.arms, 'devices': devices, 'plan_sha256': sha(root/'plan.json'), 'local_gate_sha256': sha(ACCEPTED)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('gate', 'full'))
    parser.add_argument('--shard', type=int, choices=range(8))
    args = parser.parse_args()
    args.shards = 8
    if args.mode == 'gate':
        gate()
    elif args.shard is not None:
        full(ROOT/f'shard-{args.shard:02}-v1', args)
    else:
        parser.error('--shard is required for a production task')


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    main()
