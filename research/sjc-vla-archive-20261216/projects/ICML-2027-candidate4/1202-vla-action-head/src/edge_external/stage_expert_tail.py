"""Share the next unclaimed original AlpaSim allocation with one native G2 retry."""

from datetime import datetime, timezone
import os
from pathlib import Path
from time import sleep

from expert_tail_with_alpa import TOKEN
from interleave_campaigns import ALPA, ALPA_SRC, NAV_SRC, RUNTIME, TASK
from navsafe_expert_comparison import EXPERT_NAMES, ROOT
from navsafe_live_comparisons import ready_episodes
from navsafe_runner import read, sha, write
from promote_navsafe_balanced import POOL, SPECS, copy_exact, task_file, unclaimed
from promote_navsafe_lanes import EXPERT_AGG
from submit_campaign import HERE, SECOND_DLC, submit


FAILED = 'c4-e4-navsafe-' + EXPERT_NAMES[2]
ARCHIVE = SPECS.parent / 'edge-external-navsafe-expert-tail-v1'
RECEIPT = RUNTIME / 'navsafe-expert-tail-recovery-v1.json'
ALPA_RECOVERY = SPECS.parent / 'edge-external-alpa-recovery-promotion-v4/receipt.json'
ALPA_LANES = ('alpa_two_lane_port_retry.py', 'alpa_two_lane_recovery.py', *ALPA_SRC)


def stage():
    old_result = POOL / 'results' / f'{FAILED}.json'
    log = POOL / 'claims' / FAILED / 'output.log'
    logs = log.read_text()
    if read(old_result)['status'] != 'FAILED' or TOKEN not in logs or 'timed out after 3599' not in logs:
        raise ValueError('Expected the single failed assigned NavSafe expert episode')
    roster = read(ROOT/'balanced-schedule.json')['layouts']['4']['shards'][1]
    accepted = ready_episodes(ROOT, EXPERT_NAMES[2], 'expert', roster, sha(ROOT/'freeze.json'))
    if set(roster).difference(accepted) != {TOKEN} or len(accepted) != 65:
        raise ValueError('Preserve the existing 65 expert outcomes and restore the one frozen gap')
    alpa_specs = read(ALPA_RECOVERY)
    for index in range(4, 16, 2):
        alpa = alpa_specs['active_gpu_tasks'][str(index)]
        batch = ALPA / f'two-lane-shard-interleave-{index:02}-v3'
        if unclaimed(alpa) and not batch.exists():
            break
    else:
        raise ValueError('No unclaimed blocked-free original AlpaSim slot on the NavSafe node')
    originals = (alpa, EXPERT_AGG)
    signatures = {ident: sha(task_file(ident)) for ident in originals}
    specs = {ident: read(task_file(ident)) for ident in originals}
    if (RECEIPT.exists() or signatures[alpa] != alpa_specs['new_specs_sha256'][alpa]
            or any(not unclaimed(ident) or sha(SPECS/f'{ident}.json') != signatures[ident] for ident in originals)
            or any(spec['group'] != 'c4-vla1202-edge' or spec['argv'][spec['argv'].index('--job')+1] != SECOND_DLC for spec in specs.values())):
        raise ValueError('Do not replace an already claimed task or change a node bound to another schedule')
    ARCHIVE.mkdir(exist_ok=False)
    installed, moved = [], []

    def register(ident, argv, paths, deps, extra=(), priority=None):
        source = specs[ident]
        gates = [Path(path) for path in source['required_paths'] if Path(path).is_relative_to(TASK)]
        submit(ident, argv, paths, gpus=source['resources']['gpus'], priority=priority if priority is not None else source['priority'],
               job=SECOND_DLC, deps=deps, gates=[RECEIPT, *gates, *extra])
        installed.append(ident)

    try:
        for ident in originals:
            path = task_file(ident)
            if not unclaimed(ident) or sha(path) != signatures[ident]:
                raise ValueError(f'Expected only unclaimed project queue entries: {ident}')
            path.rename(ARCHIVE/path.name)
            moved.append(ident)
        sleep(8)
        if any(not unclaimed(ident) for ident in originals) or batch.exists():
            raise ValueError('The prior queue assignment must be preserved')
        code = tuple(dict.fromkeys((*NAV_SRC, *ALPA_LANES, 'expert_tail_with_alpa.py', 'navsafe_shard_resume.py',
                                    'navsafe_live_comparisons.py', 'navsafe_expert_comparison.py', 'local_c4_entry.py')))
        register(alpa, ['{python}', '-B', 'src/edge_external/expert_tail_with_alpa.py', 'joint', str(index)],
                 [HERE/name for name in code], specs[alpa]['after'], extra=[ROOT/'freeze.json', ROOT/'balanced-schedule.json'], priority=-17)
        aggregate = specs[EXPERT_AGG]
        workspace = str(TASK.parents[1])
        argv = [text.replace('{workspace}', workspace) for text in aggregate['argv'][aggregate['argv'].index('--')+1:]]
        sources = [Path(path.replace('{workspace}', workspace)) for path in aggregate['code_files'] if '/src/edge_external/' in path]
        register(EXPERT_AGG, argv, sources, [ident for ident in aggregate['after'] if ident != FAILED],
                 extra=[ROOT/EXPERT_NAMES[2]/'accepted.json'])
        if any(not unclaimed(ident) or sha(ARCHIVE/f'{ident}.json') != signatures[ident] for ident in originals):
            raise ValueError('Original assignment did not remain unclaimed through replacement')
        record = {'registered_utc': datetime.now(timezone.utc).isoformat(), 'failed': FAILED, 'joint_task': alpa, 'alpa_shard': index,
                  'replacements': {FAILED: alpa}, 'node': SECOND_DLC, 'old_task_sha256': signatures,
                  'new_task_sha256': {ident: sha(task_file(ident)) for ident in originals}, 'missing_expert_token': TOKEN,
                  'timeout_wallclock_seconds': 5400, 'kept_expert_native_outcomes': {case: sha(ROOT/EXPERT_NAMES[2]/'episodes'/case/'expert/accepted.json') for case in accepted},
                  'preserved_alpa_native_paths': str(batch), 'gpu_split': {'expert': 1, 'alpa': 15},
                  'failed_result_sha256': sha(old_result), 'failed_traceback_sha256': sha(log)}
        write(ARCHIVE/'receipt.json', record)
        write(RECEIPT, record)
        print(RECEIPT)
    except BaseException:
        for ident in reversed(installed):
            if not unclaimed(ident):
                raise RuntimeError(f'Preserve any admitted joint workload: {ident}')
            os.rename(task_file(ident), ARCHIVE/f'{ident}.cancelled.json')
        for ident in moved:
            path = ARCHIVE/f'{ident}.json'
            if sha(path) == signatures[ident] and not task_file(ident).exists():
                copy_exact(path, task_file(ident))
                copy_exact(path, SPECS/path.name)
        raise


if __name__ == '__main__':
    stage()
