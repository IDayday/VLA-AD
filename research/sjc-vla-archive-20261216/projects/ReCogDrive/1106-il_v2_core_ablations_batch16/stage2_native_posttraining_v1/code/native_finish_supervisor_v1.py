"""Finite scientific follow-through, driven only by local accepted milestones.

No public/cloud status scan, no node control, no reading TEST to choose models.
The existing observer remains the sole public snapshot source.
"""
from native_common_v1 import *
import subprocess
from native_tail_dispatch_v1 import submit

EXPERIMENTS = ['S219', 'S220', 'S221', 'S222', 'S223', 'S224', 'S221_S10', 'S222_H25']


def call(script, args):
    result = subprocess.run([sys.executable, '-u', '-B', str(ROOT / 'code' / script)]
                            + list(map(str, args)), capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(dict(script=script, args=args, returncode=result.returncode,
                                output=result.stdout[-3000:], error=result.stderr[-3000:]))
    if result.stdout:
        print(result.stdout.strip(), flush=True)


def one_pass():
    all_frozen = True
    states = {}
    for exp in EXPERIMENTS:
        pointer = ROOT / f'selection/{exp}/CURRENT_REVIEW.json'
        path = Path(read(pointer)['path']) if pointer.exists() else ROOT / f'selection/{exp}/CURVE_REVIEW_V1.json'
        if not path.exists():
            states[exp] = 'INITIAL_FULL_TUNE_COURSE_PENDING'
            all_frozen = False
            continue
        review = read(path)
        states[exp] = review['status']
        if review['status'] == 'NATIVE_CURVE_EXTENSION_REQUIRED':
            all_frozen = False
            version = int(path.stem.split('_V')[-1])
            # Initial V1 extension already has its own queued conditional dispatcher.
            if version >= 2:
                graph = ROOT / f'resources/{exp}_TAIL_V{version+1}_TASK_GRAPH.json'
                if not graph.exists():
                    count = len(review['curves'])
                    if count >= 24:
                        raise RuntimeError(f'{exp} still rises at {count} checkpoints; review before further extension.')
                    call('native_tail_dispatch_v1.py', [exp, '--start', count,
                         '--extra', 3, '--previous-version', version])
            continue
        assert review['status'] == 'FROZEN_NATIVE_UPDATED_CHECKPOINT_BY_FULL_TUNE'
        assert not review['decision_uses_TEST']
        if not (ROOT / f'selection/{exp}/FINAL_ACCEPTANCE_TASK_V1.json').exists():
            call('native_final_accept_dispatch_v1.py', [exp])
    roles = ROOT / 'resources/NATIVE_FAMILY_ROLES_V1.json'
    if all_frozen and not roles.exists():
        call('native_family_roles_v1.py', [])
    diagnostic_task = ROOT / 'resources/ALL_CURVE_DIAGNOSTIC_TASK_V1.json'
    if roles.exists() and not diagnostic_task.exists():
        ident = submit('b16_native_all_TUNE_curve_diagnostics_v1',
            'native_curve_diagnostics_v1.py', [], priority=95, cpus=4, mem=16)
        save(diagnostic_task, dict(status='NATIVE_ALL_CURVE_DIAGNOSTIC_QUEUED', task=ident))
    all_accepted = all((ROOT / f'acceptance/{exp}_FULL_ACCEPTANCE_V1.json').exists()
                       for exp in EXPERIMENTS)
    cost_task = ROOT / 'resources/NATIVE_COST_LEDGER_TASK_V1.json'
    if all_accepted and not cost_task.exists():
        ident = submit('b16_native_full_resource_cost_ledger_v1',
            'native_cost_ledger_v1.py', [], priority=95, cpus=4, mem=16)
        save(cost_task, dict(status='NATIVE_RESOURCE_COST_LEDGER_QUEUED', task=ident))
    report_task = ROOT / 'resources/NATIVE_REPORT_TASK_V1.json'
    if all_accepted and roles.exists() and not report_task.exists():
        ident = submit('b16_native_combined_report_stage_v1',
            'native_report_v1.py', [], priority=95, cpus=8, mem=32,
            requirements=[(ROOT / 'analysis/NATIVE_PUBLIC_RESOURCE_COST_V1.json',
                           'PASS_NATIVE_PUBLIC_TASK_RESOURCE_TIME_LEDGER'),
                          (ROOT / 'analysis/ALL_NATIVE_TUNE_CURVE_DIAGNOSTICS_V1.json',
                           'PASS_ALL_NATIVE_FULL_TUNE_CHECKPOINT_QUALITY_DECOMPOSITIONS')])
        save(report_task, dict(status='NATIVE_COMBINED_REPORT_QUEUED_FOR_STAGING', task=ident))
    save(ROOT / 'resources/FINISH_SUPERVISOR_LIVE_V1.json', dict(
        status='ACTIVE_NATIVE_SCIENTIFIC_FOLLOW_THROUGH', pid=os.getpid(),
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        states=states, roles_frozen=roles.exists(), all_eight_accepted=all_accepted,
        one_public_observer_unchanged=True), replace=True)


if __name__ == '__main__':
    print('NATIVE_FINISH_SUPERVISOR_ACTIVE', os.getpid(), flush=True)
    while not (ROOT / 'acceptance/SIX_GROUPS_FINAL_ACCEPTANCE_V1.json').exists():
        one_pass()
        if (ROOT / 'acceptance/NATIVE_REPORT_STAGED_V1.json').exists():
            print('NATIVE_REPORT_READY_FOR_ACTUAL_VISUAL_REVIEW_AND_FINAL_QA', flush=True)
            break
        time.sleep(60)
