"""Preserve failed v1 and replace only the unclaimed downstream definitions."""
from vis_common_v1 import *
import time


def main():
    pool = Path('/mnt/workspace/compute-pool/pools/main')
    folder = ROOT / 'resources/evaluation_progress_recovery_v2'
    original = read(ROOT / 'resources/FULL_EVALUATION_DAG_V1.json')
    science = read(ROOT / 'resources/INDEPENDENT_SCIENCE_ACCEPTANCE_DAG_V1.json')
    ids = []
    for m in original['models']:
        ids += [m['full_TUNE'], m['full_TUNE_metrics'], m['frozen']] + m['final_population_metrics']
        # Only the two final prediction nodes are not explicitly named by the
        # older manifest. Discover their exact direct dependencies by identity.
    wanted = set(ids)
    for m in original['models']:
        for ident in m['final_population_metrics']:
            wanted.update(read(pool / 'tasks' / (ident + '.json'))['after'])
    wanted.update(m['task'] for m in science['models'])
    failed = 'b16_vis_k32_no_dino_full_TUNE_all_five_F_v1'
    assert read(pool / 'results' / (failed + '.json'))['status'] == 'FAILED'
    wanted.remove(failed)
    assert len(wanted) == 15, sorted(wanted)
    for ident in wanted:
        assert read(pool / 'tasks' / (ident + '.json'))['group'] == GROUP
        assert not (pool / 'claims' / ident).exists() and not (pool / 'results' / (ident + '.json')).exists(), ident
    archive = folder / 'withdrawn_unclaimed_task_definitions'; archive.mkdir(exist_ok=False)
    for ident in sorted(wanted):
        os.rename(pool / 'tasks' / (ident + '.json'), archive / (ident + '.json'))
    for _ in range(45):
        raced = [i for i in wanted if (pool / 'claims' / i).exists() or (pool / 'results' / (i + '.json')).exists()]
        if raced:
            for ident in wanted:
                os.rename(archive / (ident + '.json'), pool / 'tasks' / (ident + '.json'))
            save(folder / 'RACE_RESTORED_ALL.json', dict(time=stamp(), raced=raced))
            raise AssertionError('Restored all definitions after a claim race; no duplicate submitted')
        time.sleep(1)
    save(folder / 'UNCLAIMED_ARCHIVE_COMPLETE.json', dict(status='PASS_15_UNCLAIMED_EVALUATIONS_ARCHIVED_FOR_NEW_PROGRESS_VERSION',
        time=stamp(), ids=sorted(wanted), definitions=[ref(archive / (i + '.json')) for i in sorted(wanted)],
        failed_task_definition_and_result_retained_in_pool=failed,
        trained_F_weights_and_training_tasks_untouched=True, no_inflight_compute_stopped=True,
        public_worker_and_global_controls_unchanged=True, claim_race_grace_seconds=45))
    print('VISUAL_15_UNCLAIMED_DOWNSTREAM_TASKS_PRESERVED', flush=True)


if __name__ == '__main__':
    main()
