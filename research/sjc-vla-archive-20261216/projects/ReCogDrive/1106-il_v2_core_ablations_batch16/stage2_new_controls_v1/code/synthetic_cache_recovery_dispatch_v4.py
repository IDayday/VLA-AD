"""Queue only failed own CPU cache shards; retain all successful source results."""
from s215_common_v1 import *
import subprocess
POOL=Path('/mnt/workspace/compute-pool/pools/main')
GROUP='b16_synthetic_progress_recovery_v2'
OUT=ROOT/'resources/cache_worker_recovery_v3'

def submit(ident,args,deps):
    dest=ROOT/'resources/tasks'/(ident+'.json')
    actual=POOL/'tasks'/(ident+'.json')
    if actual.exists():
        task=read(actual)
        assert task['group']==GROUP and [v.replace('{workspace}','/mnt/workspace') for v in task['argv']]==['{python}','-u','-B']+[str(v).replace('{workspace}','/mnt/workspace') for v in args]
        assert set(task['after'])==set(deps) and task['resources']==dict(gpus=0,cpus=12,memory_gb=64.)
        if not dest.exists():save(dest,task)
        return ident
    cmd=['/mnt/workspace/compute-pool/bin/pool','submit','--id',ident,'--group',GROUP,
        '--gpus','0','--cpus','12','--mem-gb','64','--priority','5164','--stall-seconds','2400']
    for dep in deps:cmd+=['--after',dep]
    for name in ['synthetic_cache_v3.py','synthetic_cache_v1.py','synthetic_pickle_compat_v1.py','s215_common_v1.py']:
        cmd+=['--code',str(ROOT/'code'/name)]
    task=json.loads(subprocess.check_output(cmd+['--','{python}','-u','-B']+list(map(str,args)),text=True))
    save(dest,task);return ident

def main():
    assert read(OUT/'runs/DSW/enterprise/part00_v3/ACCEPTANCE.json')['status'].startswith('PASS')
    domains={};queued={}
    while len(domains)<2:
        for short,domain in [('s216','enterprise'),('s217','SimScale')]:
            if short in domains:continue
            old=[f'b16_{short}_metric_cache_p{i:02d}_v1' for i in range(4)]
            states=[read(POOL/'results'/(v+'.json')) if (POOL/'results'/(v+'.json')).exists() else None for v in old]
            for index,state in enumerate(states):
                if state is None or state['status']=='COMPLETE':continue
                assert state['status']=='FAILED'
                log=(POOL/'claims'/old[index]/'output.log').read_text()
                assert 'BrokenProcessPool' in log,(old[index],'Inspect a different failure before resuming')
                key=short+str(index)
                if key not in queued:
                    ident=f'b16_{short}_metric_cache_p{index:02d}_v3'
                    queued[key]=submit(ident,[ROOT/'code/synthetic_cache_v3.py','worker','--domain',domain,
                        '--shard',index,'--shards','4','--workers','2','--failed-task',old[index]],
                        [f'b16_{short}_authoritative_source_eligibility_v2'])
                    print('FAILED_CACHE_SHARD_RECOVERY_SUBMITTED',old[index],ident,flush=True)
            if not all(states):continue
            dependencies=[old[i] if state['status']=='COMPLETE' else queued[short+str(i)] for i,state in enumerate(states)]
            merged=submit(f'b16_{short}_metric_cache_merge_v3',
                [ROOT/'code/synthetic_cache_v3.py','merge','--domain',domain,'--shards','4'],dependencies)
            domains[short]=dict(domain=domain,merge=merged,parts=dependencies,
                failed_old=[v for v,state in zip(old,states) if state['status']=='FAILED'],
                original_results=[ref(POOL/'results'/(v+'.json')) for v in old])
        for key,value in domains.items():
            path=ROOT/'resources'/f'SYNTHETIC_CACHE_DOMAIN_{key.upper()}_V3.json'
            if not path.exists():save(path,dict(status='DECLARED_ONE_DOMAIN_CACHE_RECOVERY',**value))
        if len(domains)<2:time.sleep(30)
    save(ROOT/'resources/SYNTHETIC_CACHE_TASKS_ACTIVE_V3.json',dict(
        status='DECLARED_CACHE_RECOVERY_ACTUAL_DEPENDENCIES',domains=domains,
        scientific_builder_unchanged=True,no_failed_task_forged_complete=True,
        no_samples_removed=True,priority=5164,original_other_experiments_keep_order=True))
    print('BOTH_CACHE_DOMAINS_ACTUAL_RECOVERY_DEPENDENCIES_READY',flush=True)

if __name__=='__main__':main()
