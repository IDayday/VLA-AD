"""Bounded-concurrency cache recovery using the unchanged official builder.

Successful parts and cases remain immutable. Uncommitted folders of a proved
terminated failed shard are retained before retry. No samples are removed.
"""
import synthetic_cache_v1 as legacy
from s215_common_v1 import *
import argparse,concurrent.futures,multiprocessing,resource,traceback

RECOVERY=ROOT/'resources/cache_worker_recovery_v4'

def live_write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,allow_nan=False)+'\n');os.replace(temporary,path)

def one(job):
    os.environ['OGR_SQLITE_PRAGMA']='mmap_size=0'
    os.environ['SQLITE_USE_OGR_VFS']='YES'
    domain,row,scope=job
    log=Path(os.environ['B16_CACHE_RECOVERY_LOG'])/f'worker_{os.getpid()}.json'
    info=dict(pid=os.getpid(),token=row['token'],state='BUILDING',raw=row['raw'],
        time=datetime.datetime.now(datetime.timezone.utc).isoformat())
    live_write(log,info)
    result=legacy.build_one(job)
    info.update(state='COMMITTED',result=result,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        time=datetime.datetime.now(datetime.timezone.utc).isoformat())
    live_write(log,info)
    return result

def worker(a):
    setup('synthetic_cache_recovery_parent/'+a.domain,'metric')
    os.environ['PYTHONFAULTHANDLER']='1'
    if a.scope=='formal':
        assert a.failed_task and a.case_file is None
        result=Path('/mnt/workspace/compute-pool/pools/main/results')/(a.failed_task+'.json')
        assert read(result)['status']=='FAILED'
        rows,source=legacy.source_rows(a)
    else:
        assert a.case_file
        source=Path(a.case_file);rows=read(source)
    selected=rows[a.shard::a.shards]
    launch=RECOVERY/'runs'/a.scope/a.domain/f'part{a.shard:02d}_v4'
    launch.mkdir(parents=True,exist_ok=True)
    os.environ['B16_CACHE_RECOVERY_LOG']=str(launch)
    moved=[]
    for row in selected:
        folder=ROOT/'synthetic_cache_v1'/a.scope/a.domain/row['token']
        if folder.exists() and not (folder/'COMPLETE.json').exists():
            assert not folder.is_symlink() and folder.resolve().is_relative_to(ROOT)
            target=launch/'preserved_uncommitted'/folder.name
            target.parent.mkdir(parents=True,exist_ok=True);assert not target.exists()
            folder.rename(target);moved.append(str(target))
    save(launch/'STARTED.json',dict(status='STARTED_CACHE_RECOVERY',domain=a.domain,shard=a.shard,
        scenes=len(selected),workers=a.workers,failed_original_task=a.failed_task,
        preserved_uncommitted=moved,original_build_one=ref(ROOT/'code/synthetic_cache_v1.py'),
        time=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    outputs=[]
    pool=concurrent.futures.ProcessPoolExecutor(a.workers,mp_context=multiprocessing.get_context('spawn'))
    try:
        with pool:
            for item in pool.map(one,[(a.domain,r,a.scope) for r in selected]):
                outputs.append(item);progress(len(outputs),len(selected),'synthetic_official_v2_cache_recovery_'+a.domain)
    except BaseException as error:
        processes=getattr(pool,'_processes',None) or {}
        save(launch/'FAILED.json',dict(status='CACHE_RECOVERY_CHILD_FAILURE',error_type=type(error).__name__,
            traceback=traceback.format_exc(),processes={str(pid):p.exitcode for pid,p in processes.items()},
            committed_results_returned=len(outputs),no_samples_filtered=True))
        raise
    result=dict(status='COMPLETE_SYNTHETIC_OFFICIAL_CACHE_SHARD',domain=a.domain,shard=a.shard,
        shards=a.shards,eligible_pool=len(rows),scenes=len(selected),records=outputs,eligibility=ref(source))
    target=(ROOT/'synthetic_cache_v1'/a.scope/a.domain/f'part{a.shard:02d}.json'
            if a.scope=='formal' else launch/'DSW_SHARD.json')
    assert not target.exists();save(target,result)
    save(launch/'ACCEPTANCE.json',dict(status='PASS_UNCHANGED_OFFICIAL_CACHE_BUILDER_RECOVERY',
        summary=ref(target),workers=a.workers,population_unchanged=True,
        original_build_one_unmodified=True,no_samples_filtered=True,
        complete_existing_cases_reused=True,partial_folders_preserved=moved))
    print('SYNTHETIC_CACHE_RECOVERY_SHARD_READY',a.domain,a.shard,len(outputs),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['worker','merge'])
    p.add_argument('--domain',choices=['enterprise','SimScale'],required=True)
    p.add_argument('--scope',choices=['DSW','formal'],default='formal')
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=4)
    p.add_argument('--workers',type=int,default=2);p.add_argument('--failed-task');p.add_argument('--case-file')
    a=p.parse_args()
    if a.action=='merge':legacy.merge(a)
    else:worker(a)
