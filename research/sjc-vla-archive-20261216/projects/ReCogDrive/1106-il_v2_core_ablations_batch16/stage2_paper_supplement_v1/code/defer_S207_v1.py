"""Apply the user's explicit scheduling-only override to nine unclaimed roots.

No public scheduler code, running task, scientific argv, code hash or resource
request is changed. Original task definitions are retained in the research audit.
The scheduler's atomic claim-directory lock prevents a concurrent new claim.
"""
from pathlib import Path
import copy
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, '/mnt/workspace/compute-pool')
from poollib.common import Pool, atomic, digest, read, stamp


def main():
    pool = Pool('/mnt/workspace/compute-pool/pools/main')
    audit = ROOT / 'resources/S207_DEFERRED_SCHEDULING_V1'
    audit.mkdir(parents=True, exist_ok=True)
    release = ROOT / 'resources/S207_RELEASE_AFTER_OTHER_EXPERIMENTS_V1.json'
    condition = dict(path=pool.portable(release), status='PASS_ALL_OTHER_B16_REMAINING_EXPERIMENTS')
    changed = []
    for index in range(3, 12):
        ident = f'b16_s2_static{index:02d}_real16_v1'
        path = pool.path / 'tasks' / (ident + '.json')
        lock = pool.path / 'claims' / ident
        if (audit / (ident + '.json')).exists():
            assert condition in read(path)['requires_status']
            changed.append(read(audit / (ident + '.json')))
            continue
        # Explicit user authorization applies only before execution. A real
        # worker that already owns the claim retains the task without changes.
        try:
            lock.mkdir(exist_ok=False)
        except FileExistsError:
            raise RuntimeError('Already claimed; preserve running task: ' + ident)
        try:
            assert not (pool.path / 'results' / (ident + '.json')).exists()
            assert not (pool.path / 'invalid' / (ident + '.json')).exists()
            old = read(path)
            assert old['group'] == 'b16_s2_static_libraries_v1'
            assert old['argv'][-1] == 'real16'
            assert old['priority'] == 160
            assert old['after'] == []
            new = copy.deepcopy(old)
            new['priority'] = 6160
            new['requires_status'].append(condition)
            record = dict(status='USER_AUTHORIZED_UNCLAIMED_SCHEDULING_OVERRIDE',
                          time=stamp(), id=ident, original_task=old, revised_task=new,
                          original_digest=digest(old), revised_digest=digest(new),
                          changed_fields=['priority', 'requires_status'],
                          unchanged_scientific_argv_and_code=True,
                          authorization='S2-07九格排到现有剩余实验之后；在途不抢占')
            atomic(audit / (ident + '.json'), record, exclusive=True)
            atomic(path, new)
            pool.event('USER_SCHEDULING_OVERRIDE', ident,
                       'Defer S2-07 until every other remaining experiment is scientifically accepted',
                       audit=pool.portable(audit / (ident + '.json')))
            changed.append(record)
        finally:
            # Only our empty exclusion lock; never remove a worker claim.
            lock.rmdir()
    atomic(ROOT / 'resources/S207_DEFERRED_SCHEDULING_V1.json', dict(
        status='S207_NINE_ROOTS_DEFERRED_BEHIND_ALL_OTHER_REMAINING_EXPERIMENTS',
        time=stamp(), root_tasks=[r['id'] for r in changed],
        release_condition=condition, no_running_tasks_interrupted=True,
        no_public_scheduler_or_global_control_changed=True,
        original_definitions_retained=str(audit),
        release_rule='All other planned remaining scientific evaluations, deployment checks and S2-09 repeats accepted; final integrated report is not a prerequisite.',
        downstream_tasks_unchanged=True))
    print('S207_NINE_ROOTS_DEFERRED', len(changed), flush=True)


if __name__ == '__main__':
    main()
