"""Same official per-scene scorer; bounded futures, immutable prior-cache reuse."""
from b21_common_v1 import *
import argparse,concurrent.futures,multiprocessing,resource,shutil


def initialize(scope):
    import b21_base_score_worker_v3 as worker
    worker.initialize(scope)


def one(index):
    from b21_base_score_worker_v3 import one as accepted_one
    return accepted_one(index)


def main(a):
    meta=read(NV/'resources/DATA.json');ids=meta['indices']['TRAIN'][:a.limit] if a.limit else meta['indices']['TRAIN']
    assert a.scope=='DSW' or not a.limit
    out=ROOT/'shared_prefix'/('Base_scoring_v3' if a.scope=='formal' else 'Base_scoring_bounded_DSW_v3')
    assert not (out/'COMPLETE.json').exists();out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter();rows=[];reused=[];todo=[]
    snapshot=read(ROOT/'resources/Base_CPU_recovery_v1/VALID_INITIAL_CACHE.json') if a.scope=='formal' else dict(rows=[])
    available={row['index']:row for row in snapshot['rows']}
    for index in ids:
        target=out/'TRAIN'/meta['rows'][index]['token']/'COMPLETE.json'
        if target.exists():proof=read(target);reused.append(dict(index=index,CPU_seconds=proof['CPU_seconds'],source=ref(target)))
        elif index in available:
            source=available[index]['proof'];assert sha(source['path'])==source['sha256'];proof=read(source['path'])
            assert proof['index']==index and proof['maximum_reference_error']<1e-10
            assert sha(proof['raw']['path'])==proof['raw']['sha256']
            # This new cache manifest references the immutable old RAW.pkl; it
            # does not touch that attempt or manufacture its queue completion.
            proxy=dict(proof,valid_previous_attempt_source=source,reused_from_verified_partial_cache=True)
            save(target,proxy);reused.append(dict(index=index,CPU_seconds=proof['CPU_seconds'],source=source))
        else:todo.append(index)
    count=len(reused);progress(count,len(ids),'B21_bounded_official_Base_scoring')
    iterator=iter(todo);pool=concurrent.futures.ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context('spawn'),initializer=initialize,initargs=(a.scope,))
    pending={pool.submit(one,index):index for index in [next(iterator,None) for _ in range(min(2*a.workers,len(todo)))] if index is not None}
    try:
        while pending:
            done,_=concurrent.futures.wait(pending,timeout=30,return_when=concurrent.futures.FIRST_COMPLETED)
            if not done:
                save(out/'LIVE.json',dict(time=stamp(),done=count,total=len(ids),pending=len(pending),last_completed_waiting=True),replace=True)
                continue
            for future in done:
                index=pending.pop(future)
                try:row=future.result()
                except Exception as error:
                    save(out/'ERROR.json',dict(time=stamp(),index=index,error_type=type(error).__name__,error=str(error)[:600]));raise
                assert row['index']==index;rows.append(row);count+=1
                next_index=next(iterator,None)
                if next_index is not None:pending[pool.submit(one,next_index)]=next_index
            save(out/'LIVE.json',dict(time=stamp(),done=count,total=len(ids),pending=len(pending),bounded_future_limit=2*a.workers),replace=True)
            progress(count,len(ids),'B21_bounded_official_Base_scoring')
    except BaseException:
        pool.shutdown(wait=False,cancel_futures=True);raise
    else:pool.shutdown(wait=True)
    assert sorted(row['index'] for row in rows+reused)==sorted(ids)
    cost=dict(wall_seconds=time.perf_counter()-start,new_scoring_scenes=len(rows),reused_valid_scenes=len(reused),
        new_valid_scene_CPU_seconds=sum(row['CPU_seconds'] for row in rows),
        reused_valid_scene_CPU_seconds=sum(row['CPU_seconds'] for row in reused),
        this_attempt_parent_and_children_CPU_seconds=resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime+
            resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime+resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime,
        GPU_count=0,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    save(out/'COMPLETE.json',dict(status='PASS_B21_INDEPENDENT_BASE_CPU_SCORING_COST_AND_PARITY',time=stamp(),
        scope=a.scope,scenes=len(ids),noises=5,workers=a.workers,bounded_future_limit=2*a.workers,cost=cost,
        maximum_reference_error=max([0.]+[row['maximum_reference_error'] for row in rows]),
        all_records_recomputed_across_explicit_attempts=True,old_failure_or_stall_not_relabelled_complete=True,
        logical_cold_start_DAG_requires_Base_before_GT=True,actual_replay_may_overlap_GT=True,
        original_output_directory_not_modified=True,engineering_only=a.scope!='formal'))
    print('B21_BOUNDED_BASE_SCORING_READY',a.scope,len(ids),cost,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scope',choices=['formal','DSW'],default='DSW');p.add_argument('--workers',type=int,default=8);p.add_argument('--limit',type=int,default=0);main(p.parse_args())
