"""New task IDs add the user-required CPU no-fill fence; preserve all in-flight work."""
from b21_common_v1 import *
import subprocess

def main():
    assert read(ROOT/'engineering/no_fill_cpu_fence_DSW_v1/COMPLETE.json')['status']=='PASS_B21_DSW_CPU_COST_FENCE_DRAINS_FILL_BEFORE_CHILD'
    folder=ROOT/'resources/no_fill_dispatch_v4';folder.mkdir(exist_ok=False);archive=folder/'unclaimed_original_tasks';archive.mkdir()
    items={p.stem:read(p) for p in (POOL/'tasks').glob('b21_*.json') if not (POOL/'claims'/p.stem).exists() and not (POOL/'results'/(p.stem+'.json')).exists()}
    affected={i for i,t in items.items() if not t['resources']['gpus'] or any(x.endswith('/b21_prefix_pool_v3.py') for x in t['argv'])}
    while True:
        nxt=affected|{i for i,t in items.items() if any(a in affected for a in t['after'])}
        if nxt==affected:break
        affected=nxt
    for ident in sorted(affected):
        assert not (POOL/'claims'/ident).exists();os.rename(POOL/'tasks'/(ident+'.json'),archive/(ident+'.json'))
    for _ in range(45):
        if any((POOL/'claims'/ident).exists() for ident in affected):
            for ident in affected:os.rename(archive/(ident+'.json'),POOL/'tasks'/(ident+'.json'))
            raise RuntimeError('Worker claim race restored all old definitions')
        time.sleep(1)
    aliases={i:i+'_fence4' for i in affected};submitted=[]
    for ident in sorted(affected):
        d=items[ident];prefix=any(x.endswith('/b21_prefix_pool_v3.py') for x in d['argv'])
        def fix(value):
            value=value.replace('{workspace}','/mnt/workspace')
            if prefix:value=value.replace('/b21_prefix_pool_v3.py','/b21_prefix_pool_v4.py').replace('/b21_parent_progress_v1.py','/b21_parent_progress_v2.py')
            return value
        cmd=['/mnt/workspace/compute-pool/bin/pool','submit','--id',aliases[ident],'--group',GROUP,'--gpus',str(d['resources']['gpus']),
             '--cpus',str(d['resources']['cpus']),'--mem-gb',str(d['resources']['memory_gb']),'--priority',str(d['priority']),'--cwd',fix(d['cwd'])]
        for item in d['after']:cmd+=['--after',aliases.get(item,item)]
        for need in d['requires_status']:cmd+=['--require-status',fix(need['path'])+'='+need['status']]
        for path in d['code_files']:cmd+=['--code',fix(path)]
        argv=[fix(x) for x in d['argv']]
        if not d['resources']['gpus']:
            cmd+=['--code',str(ROOT/'code/b21_no_fill_cpu_job_v1.py')]
            argv=['{python}','-u','-B',str(ROOT/'code/b21_no_fill_cpu_job_v1.py'),'--']+argv
        cmd+=['--']+argv
        result=subprocess.run(cmd,check=True,capture_output=True,text=True);submitted.append(read(POOL/'tasks'/(aliases[ident]+'.json')))
    old=read(ROOT/'resources/parent_progress_dispatch_v3/COMPLETE.json')['aliases'];combined={**aliases,**{i:aliases.get(j,j) for i,j in old.items()}}
    save(folder/'COMPLETE.json',dict(status='PASS_B21_PENDING_CPU_MEASUREMENTS_NO_FILL_FENCE_AND_PROGRESS_LAYOUT',time=stamp(),aliases=combined,submitted=submitted,
        all_pending_CPU_cost_tasks_wait_for_fill_quiescence=True,GPU16_tasks_exclude_fill_by_allocation=True,
        scientific_code_and_budgets_unchanged=True,claimed_and_completed_tasks_untouched=True,grace_seconds=45,original_bytes_preserved=True))
    print('B21_PENDING_CPU_NO_FILL_FENCES_APPLIED',len(submitted),flush=True)

if __name__=='__main__':main()
