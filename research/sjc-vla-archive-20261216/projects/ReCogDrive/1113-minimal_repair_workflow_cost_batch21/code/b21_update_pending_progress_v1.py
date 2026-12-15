"""New IDs for pending pooled tasks with parent-only progress; in-flight code unchanged."""
from b21_common_v1 import *
import subprocess

def main():
    folder=ROOT/'resources/parent_progress_dispatch_v3';folder.mkdir(exist_ok=False);archive=folder/'unclaimed_original_tasks';archive.mkdir()
    items={p.stem:read(p) for p in (POOL/'tasks').glob('b21_*.json') if not (POOL/'claims'/p.stem).exists() and not (POOL/'results'/(p.stem+'.json')).exists()}
    affected={i for i,t in items.items() if any(x.endswith(('/b21_prefix_pool_v2.py','/b21_pair_pool_v2.py')) for x in t['argv'])}
    while True:
        expanded=affected|{i for i,t in items.items() if any(v in affected for v in t['after'])}
        if expanded==affected:break
        affected=expanded
    for ident in sorted(affected):
        assert not (POOL/'claims'/ident).exists();os.rename(POOL/'tasks'/(ident+'.json'),archive/(ident+'.json'))
    for _ in range(45):
        raced=[i for i in affected if (POOL/'claims'/i).exists()]
        if raced:
            for ident in affected:os.rename(archive/(ident+'.json'),POOL/'tasks'/(ident+'.json'))
            raise RuntimeError('Worker race restored all original pending definitions: '+repr(raced))
        time.sleep(1)
    aliases={i:i+'_progress3' for i in affected};submitted=[]
    for ident in sorted(affected):
        d=items[ident];maps={'b21_prefix_pool_v2.py':'b21_prefix_pool_v3.py','b21_pair_pool_v2.py':'b21_pair_pool_v3.py'}
        pair=any(x.endswith('/b21_pair_pool_v2.py') for x in d['argv'])
        if pair:maps['b21_pair_worker_v1.py']='b21_pair_worker_v2.py'
        changed=any(Path(x).name in maps for x in d['argv'])
        def fix(value):
            value=value.replace('{workspace}','/mnt/workspace')
            for old,new in maps.items():
                if value.endswith('/'+old):return value[:-len(old)]+new
            return value
        cmd=['/mnt/workspace/compute-pool/bin/pool','submit','--id',aliases[ident],'--group',GROUP,'--gpus',str(d['resources']['gpus']),
             '--cpus',str(d['resources']['cpus']),'--mem-gb',str(d['resources']['memory_gb']),'--priority',str(d['priority']),'--cwd',fix(d['cwd'])]
        for item in d['after']:cmd+=['--after',aliases.get(item,item)]
        for need in d['requires_status']:cmd+=['--require-status',fix(need['path'])+'='+need['status']]
        for path in d['code_files']:cmd+=['--code',fix(path)]
        if changed:cmd+=['--code',str(ROOT/'code/b21_parent_progress_v1.py')]
        for key,value in d['labels'].items():cmd+=['--label',key+'='+value]
        cmd+=['--']+[fix(x) for x in d['argv']]
        result=subprocess.run(cmd,check=True,capture_output=True,text=True);submitted.append(read(POOL/'tasks'/(aliases[ident]+'.json')))
    old=read(ROOT/'resources/dispatch_label_correction_v1/COMPLETE.json')['aliases'];all_aliases={**aliases,**{i:aliases.get(j,j) for i,j in old.items()}}
    save(folder/'COMPLETE.json',dict(status='PASS_B21_ONLY_PENDING_PROGRESS_VERSIONS_UPDATED',time=stamp(),aliases=all_aliases,submitted=submitted,
        only_parent_emits_public_progress=True,scientific_algorithms_inputs_outputs_and_budgets_unchanged=True,stale_candidate_grace_seconds=45,
        claimed_and_completed_tasks_not_modified=True,original_bytes_preserved=True))
    print('B21_PENDING_PARENT_PROGRESS_READY',len(submitted),flush=True)

if __name__=='__main__':main()
