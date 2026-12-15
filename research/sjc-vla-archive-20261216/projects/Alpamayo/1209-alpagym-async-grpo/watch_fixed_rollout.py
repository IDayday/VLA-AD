"""Wait for fixed-work DLC trials and publish their verified hot results."""

import argparse
from collections import defaultdict
import errno
import json
from pathlib import Path
import subprocess
from statistics import median
import time


PACKAGE = Path(__file__).resolve().parent
EVIDENCE = PACKAGE / 'evidence'
RESULTS = PACKAGE.parents[1] / 'compute-pool/pools/main/results'


def load(path):
    for attempt in range(5):
        try:
            return json.loads(path.read_text())
        except OSError as exc:
            if exc.errno != errno.ESTALE or attempt == 4:
                raise
            time.sleep(.2)


def hot_inputs(rows, warmup):
    if 'rounds' in rows[0]:
        entries = [e for step in rows[0]['rounds'] if step['case_offset'] >= warmup for e in step['episodes']]
        retries = 0
    else:
        groups = [g for row in rows for g in row['groups'] if g['group'] >= warmup]
        retries = sum(g['attempt'] - 1 for g in groups)
        entries = [e for group in groups for e in group['pair']]
    return {(e['clip'], e['policy_start_us'], e['seed']) for e in entries}, retries


def manifest_inputs(path, warmup, seed, passes):
    rows = [dict(clip=item) if isinstance(item, str) else item for item in load(path)]
    cases = list(dict.fromkeys((row['clip'], row.get('policy_start_us')) for row in rows))
    if not cases or passes < 1 or warmup % len(cases):
        raise ValueError('Supply whole repeated passes of a nonempty scene manifest')
    return {(clip, start, seed + group * 2 + member)
            for group in range(warmup, warmup + len(cases) * passes)
            for clip, start in (cases[group % len(cases)],) for member in range(2)}


def scene_switches(rows, warmup):
    streams = defaultdict(list)
    for rank, row in enumerate(rows):
        for group in row['groups']:
            pair = group['pair']
            streams[rank, pair[0]['lane'] // 2].append((min(e['simulation_start_epoch_s'] for e in pair),
                (pair[0]['clip'], pair[0]['policy_start_us']), group['group'] >= warmup))
    changes = clip_changes = 0
    for stream in streams.values():
        prior = None
        for _, case, hot in sorted(stream, key=lambda item: item[0]):
            if hot and prior is not None and prior != case:
                changes += 1
                clip_changes += prior[0] != case[0]
            prior = case
    return dict(hot_clip_switches=clip_changes, hot_start_switches=changes)


def parse_run(name, baseline, warmup, nodes):
    rows = [load(EVIDENCE / f'{name}-r{i}' / 'result.json') for i in range(nodes)]
    measured, retries = hot_inputs(rows, warmup)
    if measured != baseline:
        raise ValueError(f'{name} changed the measured scene, starting pose or seed schedule')
    result = json.loads(subprocess.check_output(['python3', '-B', PACKAGE / 'verify_run.py', name, '--nodes', str(nodes)]))
    cases = len({(clip, start) for clip, start, _ in baseline})
    if (result['scene_start_combinations'], result.get('measured_groups'), result.get('warmup_groups')) != (cases, len(baseline) // 2, warmup):
        raise ValueError(f'{name} did not complete the full warmed workload')
    result['hot_retry_groups'] = retries
    if 'rounds' not in rows[0]:
        result.update(scene_switches(rows, warmup))
    native = []
    for i, row in enumerate(rows):
        trace = EVIDENCE / f'{name}-r{i}' / 'native-inference.jsonl'
        if not trace.is_file():
            continue
        if 'rounds' in row:
            begin = next(step['round_started_epoch'] for step in row['rounds'] if step['case_offset'] >= warmup)
            native.extend(t for line in trace.read_text().splitlines() if (t := json.loads(line))['started_at'] >= begin)
        else:
            sessions = {e['session'] for group in row['groups'] if group['group'] >= warmup for e in group['pair']}
            native.extend(t for line in trace.read_text().splitlines() if (t := json.loads(line))['session'] in sessions)
    if native:
        result.update(native_prefix_hits=sum(t.get('prefix_hits', 0) for t in native),
                      native_prefix_requests=sum(t.get('prefix_requests', 0) for t in native),
                      native_replay_median_seconds=median(t['replay_s'] for t in native),
                      native_write_queue_median_seconds=median(t['write_queue_wait_s'] for t in native))
    (EVIDENCE / f'{name}.json').write_text(json.dumps(result, indent=2) + '\n')
    if all((EVIDENCE / f'{name}-r{i}' / 'accelerators.jsonl').is_file() for i in range(nodes)):
        usage = subprocess.check_output(['python3', '-B', PACKAGE / 'analyze_accelerators.py', name, '--nodes', str(nodes)])
        (EVIDENCE / f'{name}-cards.json').write_bytes(usage)
    subprocess.run(['python3', '-B', PACKAGE / 'build_report.py'], check=True, stdout=subprocess.DEVNULL)
    print(json.dumps({key: result[key] for key in ('run', 'fully_warmed_performance', 'hot_peak_groups_per_driver',
                     'rollout_mean_batch', 'prefetch_hits', 'hot_retry_groups', 'native_prefix_hits',
                     'native_replay_median_seconds', 'hot_clip_switches') if key in result}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+')
    parser.add_argument('--warmup', type=int, default=192)
    parser.add_argument('--nodes', type=int, choices=(1, 3), default=3)
    parser.add_argument('--manifest', type=Path, help='Verify an alternate fixed cohort')
    parser.add_argument('--seed', type=int, default=20261208)
    parser.add_argument('--measured-passes', type=int, default=2)
    parser.add_argument('--timeout-seconds', type=int, default=5400)
    args = parser.parse_args()
    if args.manifest:
        baseline = manifest_inputs(args.manifest, args.warmup, args.seed, args.measured_passes)
    else:
        if args.nodes != 3:
            parser.error('A one-node diagnosis needs its own fixed manifest')
        baseline, _ = hot_inputs([load(EVIDENCE / 'batch96-sync-reference-r0' / 'result.json')], 96)
        if len(baseline) != 384:
            raise ValueError('Incomplete fixed workload reference')
    deadline = time.monotonic() + args.timeout_seconds
    for run in args.runs:
        paths = [RESULTS / f'{run}-r{i}.json' for i in range(args.nodes)]
        while time.monotonic() < deadline:
            statuses = [load(path)['status'] for path in paths if path.is_file()]
            if any(status != 'COMPLETE' for status in statuses):
                raise RuntimeError(f'{run} ended with public pool statuses {statuses}')
            if len(statuses) == args.nodes:
                parse_run(run, baseline, args.warmup, args.nodes)
                break
            time.sleep(12)
        else:
            raise TimeoutError(f'{run} awaiting DLC receipts')


if __name__ == '__main__':
    main()
