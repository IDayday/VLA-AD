"""Withdraw only unclaimed own evaluation triples; preserve originals verbatim.

No fake COMPLETE/LOST claims, task mutation, global controls, or worker changes.
Training jobs and any claimed/completed evaluation triple stay untouched.
"""
from cpt_common_v1 import *
import fcntl

POOL=Path('/mnt/workspace/compute-pool/pools/main')
FOLDER=ROOT/'resources/train_first_schedule_v3'

def main():
    gate=read(ROOT/'engineering/evaluation_parallel_true16_v1/COMPLETE.json')
    assert gate['status']=='PASS_CPT_TRUE16_EVALUATION_CONCURRENCY_AND_STRICT_PARITY'
    FOLDER.mkdir(exist_ok=False)
    lock=(FOLDER/'migration.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (FOLDER/'EVALUATION_TASK_ALIASES_V1.json').exists()
    candidates=[];preserved=[]
    for path in sorted((POOL/'tasks').glob('b16_cpt_*_plans_v1_sched2.json')):
        d=read(path)
        if d['group']!=GROUP or not any(x.endswith('/cpt_evaluate_v1.py') for x in d['argv']):continue
        ids=[path.stem,path.stem.replace('_plans_v1','_score_v1'),path.stem.replace('_plans_v1','_merge_v1')]
        assert all((POOL/'tasks'/(ident+'.json')).exists() for ident in ids)
        if any((POOL/'claims'/ident).exists() or (POOL/'results'/(ident+'.json')).exists() for ident in ids):
            preserved.extend(ids);continue
        candidates.append(ids)
    save(FOLDER/'BEFORE_WITHDRAWAL_V1.json',dict(time=stamp(),triples=candidates,
         preserved_claimed_or_completed_triples=preserved,
         training_definitions_unchanged=True,only_group=GROUP))
    moved=[]
    archive=FOLDER/'withdrawn_unclaimed_task_definitions';archive.mkdir(exist_ok=False)
    for ids in candidates:
        if any((POOL/'claims'/ident).exists() or (POOL/'results'/(ident+'.json')).exists() for ident in ids):
            preserved.extend(ids);continue
        one=[]
        for ident in ids:
            source=POOL/'tasks'/(ident+'.json');target=archive/source.name
            assert read(source)['group']==GROUP and not target.exists()
            os.rename(source,target)
            one.append(ident)
        moved.append(one)
    # A worker may have loaded an old task immediately before its atomic removal.
    # Let two normal worker polling rounds elapse and restore any raced triple.
    # No replacement is submitted until this grace interval completes.
    for _ in range(45):
        for ids in list(moved):
            if any((POOL/'claims'/ident).exists() or (POOL/'results'/(ident+'.json')).exists() for ident in ids):
                for ident in ids:
                    source=archive/(ident+'.json');target=POOL/'tasks'/source.name
                    assert not target.exists();os.rename(source,target)
                moved.remove(ids);preserved.extend(ids)
        time.sleep(1)
    aliases={ident:ident+'_par3' for ids in moved for ident in ids}
    assert not any((POOL/'claims'/ident).exists() or (POOL/'results'/(ident+'.json')).exists() for ident in aliases)
    snapshots={ident:ref(archive/(ident+'.json')) for ident in aliases}
    prior=read(ROOT/'resources/train_first_schedule_v2/EVALUATION_TASK_ALIASES_V1.json')['aliases']
    aliases.update({original:aliases.get(current,current) for original,current in prior.items()})
    save(FOLDER/'EVALUATION_TASK_ALIASES_V1.json',dict(status='WITHDREW_ONLY_UNCLAIMED_OWN_ROUTINE_EVALUATIONS_FOR_NEW_IDS',
         time=stamp(),aliases=aliases,archived_originals=snapshots,
         preserved_claimed_or_completed_triples=preserved,old_scripts_and_task_bytes_unchanged=True,
         new_GPU_priority=150,CPU_score_priority=20,CPU_merge_priority=21,
         experiment_priority_offsets_preserved=True,no_fake_queue_completion_or_failure=True,
         training_or_foreign_tasks_not_withdrawn=True,no_inflight_process_signalled=True,
         stale_candidate_grace_seconds=45,new_controller='cpt_controller_v3.py'))
    print('CPT_ROUTINE_EVALUATIONS_ARCHIVED_FOR_NEW_PRIORITY_IDS',len(aliases),flush=True)

if __name__=='__main__':main()
