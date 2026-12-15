"""Keep the existing local AlpaSim science queue while enabling verified two-lane work."""

from datetime import datetime, timezone
import os
from pathlib import Path

from interleave_campaigns import RUNTIME, TASK, read, sha, write
from local_consensus_queue import ADAPTER, ALPA, ALPA_FILES
from promote_navsafe_balanced import SPECS, copy_exact, task_file, unclaimed
from reprioritize_local_consensus import PRIORITY
from submit_campaign import DLC, HERE, submit


STAGED = RUNTIME / 'local-alpasim-lanes.json'
ARCHIVE = TASK / 'records/edge-cluster/edge-external-local-alpa-lanes-archive'
NATIVE_GATE = 'c4-e4-lc-alpa-gate-rpc-v1-p12'
CHECK = 'c4-e4-lc-alpa-two-lane-check-v1'
TOOLS = ('local_alpa_lanes.sh', 'local_alpa_lanes.py', 'alpa_16card_two_lane.py', 'alpa_two_lane.py',
         'alpa_two_lane_recovery.py', 'alpa_two_lane_port_retry.py', *ADAPTER, *ALPA_FILES)


def main():
    source = read(PRIORITY)
    files = {ident: row for ident,row in source['tasks'].items() if '-lc-alpa-' in ident and '-gate-' not in ident}
    original = {ident: read(task_file(ident)) for ident in files}
    signatures = {ident: record['sha256'] for ident, record in files.items()}
    if (len(files) != 17 or STAGED.exists() or any(not unclaimed(ident) or sha(task_file(ident)) != sig
              or sha(SPECS / f'{ident}.json') != sig for ident, sig in signatures.items())):
        raise ValueError('Only unclaimed source-local AlpaSim shards with signed unchanged rosters may be reissued')
    changed = {ident: ident + '-lanes' if '-shard-' in ident and '-rpc-' not in ident else ident for ident in files}
    technical = ['bash', 'src/edge_external/local_alpa_lanes.sh']
    ARCHIVE.mkdir(exist_ok=False)
    staged = []
    records = {}
    workspace = str(TASK.parents[1])

    def put(ident, command, sources, *, gpus, job, priority, dependencies, inputs=()):
        submit(ident, command, list(dict.fromkeys(sources)), gpus=gpus, priority=priority, job=job, deps=dependencies, gates=[STAGED, *inputs])
        staged.append(ident)
        records[ident] = {'priority': priority, 'job': job, 'after': dependencies, 'sha256': sha(task_file(ident))}

    try:
        put(CHECK, [*technical, 'gate'], [HERE / name for name in TOOLS], gpus=16, job=DLC, priority=-13, dependencies=[NATIVE_GATE],
            inputs=[ALPA / 'paired-gate-v1/native-rpc-proof.json', ALPA.parent / 'two-lane-gate-port-retry-v3/accepted.json'])
        for ident, target in changed.items():
            if ident == target:
                continue
            index = int(ident.split('-shard-', 1)[1].split('-', 1)[0])
            row = original[ident]
            inputs = [Path(path) for path in row['required_paths'] if Path(path).is_relative_to(TASK)]
            put(target, [*technical, 'full', '--shard', index], [HERE / name for name in TOOLS], gpus=16, job=files[ident]['job'],
                priority=row['priority'], dependencies=row['after'], inputs=inputs)
        for ident in original:
            if not unclaimed(ident) or sha(task_file(ident)) != signatures[ident]:
                raise ValueError(f'Do not touch a newly assigned local-consensus task {ident}')
            os.rename(task_file(ident), ARCHIVE / f'{ident}.json')
        for ident, target in changed.items():
            if ident != target:
                continue
            row = original[ident]
            command = [arg.replace('{workspace}', workspace) for arg in row['argv'][row['argv'].index('--') + 1:]]
            paths = [Path(path.replace('{workspace}', workspace)) for path in row['code_files'] if '/src/edge_external/' in path]
            inputs = [Path(path) for path in row['required_paths'] if Path(path).is_relative_to(TASK)]
            put(target, command, paths, gpus=row['resources']['gpus'], job=files[ident]['job'], priority=row['priority'],
                dependencies=[changed.get(need, need) for need in row['after']], inputs=inputs)
        if any(sha(ARCHIVE/f'{ident}.json') != sig for ident,sig in signatures.items()):
            raise ValueError('The prior local-consensus queue bytes must be retained')
        data = {'tasks': records, 'previous': changed, 'original_specs_sha256': signatures,
                'prior_science_campaign_sha256': sha(PRIORITY), 'registered_utc': datetime.now(timezone.utc).isoformat(),
                'science_scope': 'Same frozen 875-scene pair with single-lane fallback until its own physical equivalence and throughput receipts'}
        write(ARCHIVE/'receipt.json', data)
        write(STAGED, data)
    except BaseException:
        for ident in reversed(staged):
            if not unclaimed(ident):
                raise RuntimeError(f'Leave any already assigned local-consensus specification in the queue: {ident}')
            os.rename(task_file(ident), ARCHIVE/f'{ident}.cancelled.json')
        for ident, sig in signatures.items():
            old = ARCHIVE/f'{ident}.json'
            if old.is_file() and not task_file(ident).exists() and sha(old) == sig:
                copy_exact(old, task_file(ident))
                copy_exact(old, SPECS / f'{ident}.json')
        raise
    print(STAGED)


if __name__ == '__main__':
    main()
