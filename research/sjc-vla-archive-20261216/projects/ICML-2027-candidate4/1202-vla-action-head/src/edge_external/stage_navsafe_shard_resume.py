"""Bind the sole unfinished local outcome and the first expert group to the same reserved node."""

from datetime import datetime, timezone
import os
from pathlib import Path

from interleave_campaigns import NAV_SRC, RUNTIME, TASK
from local_c4_entry import ADAPTER, ARMS
from navsafe_expert_comparison import EXPERT_NAMES, LOCAL, LOCAL_NAMES, ROOT
from navsafe_lanes_recovery import RECOVERY, PROMOTION, NEXT_NEW, WITNESS
from navsafe_live_comparisons import ready_episodes
from navsafe_runner import read, sha, write
from navsafe_shard_resume import HARD_TOKEN, PAIR_TIMEOUT_SECONDS
from promote_navsafe_balanced import POOL, SPECS, copy_exact, task_file, unclaimed
from promote_navsafe_lanes import LOCAL_AGG, EXPERT_AGG
from submit_campaign import HERE, SECOND_DLC, submit


JOINT = 'c4-e4-navsafe-local00-resume-and-native-expert00-v1'
EXPERT_ZERO = 'c4-e4-navsafe-' + EXPERT_NAMES[1]
ARCHIVE = TASK / 'records/edge-cluster/edge-external-navsafe-shard-resume-v1'
RECEIPT = RUNTIME / 'navsafe-shard-resume-v1.json'


def stage():
    result = POOL / 'results' / f'{NEXT_NEW}.json'
    log = POOL / 'claims' / NEXT_NEW / 'output.log'
    if (read(result)['status'] != 'FAILED' or HARD_TOKEN not in log.read_text() or 'timed out after 3599' not in log.read_text()):
        raise ValueError('Expected the physically executed local shard with the single observed one-hour timeout')
    freeze = sha(LOCAL/'freeze.json')
    roster = read(LOCAL/'schedule.json')['layouts']['4']['shards'][0]
    inputs = {arm: ready_episodes(LOCAL, LOCAL_NAMES[1], arm, roster, freeze) for arm in ARMS}
    missing = {(t, a) for a in ARMS for t in roster if t not in inputs[a]}
    if missing != {(HARD_TOKEN, ARMS[1])}:
        raise ValueError(f'Expected just the single stopped matched arm: {missing}')
    scene_acceptances = {arm: {case: sha(LOCAL/LOCAL_NAMES[1]/'episodes'/case/arm/'accepted.json') for case in rows}
                         for arm, rows in inputs.items()}
    originals = (EXPERT_ZERO, LOCAL_AGG, EXPERT_AGG, RECOVERY, PROMOTION)
    signatures = {ident: sha(task_file(ident)) for ident in originals}
    previous = {ident: read(task_file(ident)) for ident in originals}
    if (RECEIPT.exists() or any(not unclaimed(ident) or sha(SPECS/f'{ident}.json') != digest for ident, digest in signatures.items())
            or any(row['group'] != 'c4-vla1202-edge' for row in previous.values())):
        raise ValueError('Leave already assigned or modified science in the live queue')
    ARCHIVE.mkdir(exist_ok=False)
    registered = []
    retired = []

    def install(ident, command, code, *, gpus, priority, deps, gates):
        submit(ident, command, code, gpus=gpus, priority=priority, job=SECOND_DLC, deps=deps, gates=[RECEIPT, *gates])
        registered.append(ident)

    def replace(ident, old_dep=None):
        spec = previous[ident]
        prefix = str(TASK.parents[1])
        paths = [Path(p.replace('{workspace}', prefix)) for p in spec['code_files'] if '/src/edge_external/' in p]
        gates = [Path(p) for p in spec['required_paths'] if Path(p).is_relative_to(TASK)]
        argv = spec['argv'][spec['argv'].index('--')+1:]
        install(ident, [arg.replace('{workspace}', prefix) for arg in argv], paths, gpus=spec['resources']['gpus'],
                priority=spec['priority'], deps=[JOINT if dep == old_dep else dep for dep in spec['after']], gates=gates)

    try:
        codes = list(dict.fromkeys((*NAV_SRC, *ADAPTER, 'navsafe_shard_resume.py', 'navsafe_live_comparisons.py', 'navsafe_expert_comparison.py')))
        install(JOINT, ['{python}', '-B', 'src/edge_external/navsafe_shard_resume.py', 'joint'], [HERE / name for name in codes],
                gpus=16, priority=-17, deps=previous[EXPERT_ZERO]['after'], gates=[ROOT/'freeze.json', LOCAL/'freeze.json',
                    ROOT/'balanced-schedule.json', LOCAL/'schedule.json', ROOT/'expert-matched-gate-v1/accepted.json'])
        for ident in originals:
            path = task_file(ident)
            if not unclaimed(ident) or sha(path) != signatures[ident]:
                raise ValueError(f'Assignment happened before the queue could be safely replaced: {ident}')
            path.rename(ARCHIVE/path.name)
            retired.append(ident)
        replace(LOCAL_AGG, NEXT_NEW)
        replace(EXPERT_AGG, EXPERT_ZERO)
        replace(RECOVERY, NEXT_NEW)
        replace(PROMOTION)
        if any(sha(ARCHIVE/f'{ident}.json') != digest or not unclaimed(ident) for ident, digest in signatures.items()):
            raise ValueError('In-flight scope changed during signed NavSafe recovery registration')
        new = {ident: sha(task_file(ident)) for ident in registered}
        manifest = {'registered_utc': datetime.now(timezone.utc).isoformat(), 'joint_task': JOINT, 'node': SECOND_DLC,
                    'replacements': {NEXT_NEW: JOINT, EXPERT_ZERO: JOINT}, 'old_task_sha256': signatures, 'new_task_sha256': new,
                    'reused_native_episodes': scene_acceptances, 'remaining_local_episode': [HARD_TOKEN, ARMS[1]],
                    'failed_result_sha256': sha(result), 'failed_stdout_sha256': sha(log), 'policy_wall_timeout_s': PAIR_TIMEOUT_SECONDS,
                    'expert_shard': EXPERT_NAMES[1], 'gpu_allocation': {'resumed_arm': 1, 'expert': 15}}
        write(ARCHIVE/'receipt.json', manifest)
        write(RECEIPT, manifest)
        print(RECEIPT)
    except BaseException:
        for ident in reversed(registered):
            if not unclaimed(ident):
                raise RuntimeError(f'Already running resumed science, leave unchanged: {ident}')
            path = task_file(ident)
            os.rename(path, ARCHIVE/f'{ident}.cancelled.json')
        for ident in retired:
            old = ARCHIVE/f'{ident}.json'
            if sha(old) == signatures[ident] and not task_file(ident).exists():
                copy_exact(old, task_file(ident))
                copy_exact(old, SPECS/old.name)
        raise


if __name__ == '__main__':
    stage()
