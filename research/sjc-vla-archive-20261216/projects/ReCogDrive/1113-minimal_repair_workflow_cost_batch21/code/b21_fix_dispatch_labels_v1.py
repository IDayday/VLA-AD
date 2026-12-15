"""Replace only unclaimed own B21 tasks: actual production HELLO has no accelerator label."""
from b21_common_v1 import *
import subprocess

def main():
    folder=ROOT/'resources/dispatch_label_correction_v1';folder.mkdir(exist_ok=False)
    hello=read(POOL/'nodes/dlc11xxbm3ynxl7w-master-0/HELLO.json')
    assert hello['labels']==dict(mode='production') and len(hello['devices'])==16
    archive=folder/'unclaimed_original_tasks';archive.mkdir();tasks={};preserved=[]
    for path in sorted((POOL/'tasks').glob('b21_*.json')):
        d=read(path);assert d['group']==GROUP
        if (POOL/'claims'/d['id']).exists() or (POOL/'results'/(d['id']+'.json')).exists():preserved.append(d['id']);continue
        os.rename(path,archive/path.name);tasks[d['id']]=d
    for _ in range(45):
        for ident in list(tasks):
            if (POOL/'claims'/ident).exists() or (POOL/'results'/(ident+'.json')).exists():
                os.rename(archive/(ident+'.json'),POOL/'tasks'/(ident+'.json'));preserved.append(ident);del tasks[ident]
        time.sleep(1)
    aliases={ident:ident+'_dispatch2' for ident in tasks};submitted=[]
    def expand(value):return value.replace('{workspace}','/mnt/workspace')
    for ident,d in tasks.items():
        cmd=['/mnt/workspace/compute-pool/bin/pool','submit','--id',aliases[ident],'--group',GROUP,
             '--gpus',str(d['resources']['gpus']),'--cpus',str(d['resources']['cpus']),'--mem-gb',str(d['resources']['memory_gb']),
             '--priority',str(d['priority']),'--cwd',expand(d['cwd'])]
        for after in d['after']:cmd+=['--after',aliases.get(after,after)]
        for need in d['requires_status']:cmd+=['--require-status',expand(need['path'])+'='+need['status']]
        for path in d['required_paths']:cmd+=['--require-path',expand(path)]
        for key,value in d['environment'].items():cmd+=['--env',key+'='+value]
        for path in d['code_files']:cmd+=['--code',expand(path)]
        if d.get('exclusive'):cmd+=['--exclusive']
        cmd+=['--']+[expand(v) for v in d['argv']]
        result=subprocess.run(cmd,check=True,capture_output=True,text=True);new=json.loads(result.stdout)
        assert new['labels']=={} and new['resources']==d['resources']
        submitted.append(new)
    save(folder/'COMPLETE.json',dict(status='PASS_B21_ONLY_OWN_UNCLAIMED_TASK_LABELS_CORRECTED',time=stamp(),aliases=aliases,submitted=submitted,
        original_HELLO_labels=hello['labels'],preserved_claimed_or_completed=preserved,
        stale_candidate_grace_seconds=45,scientific_code_argv_and_resources_unchanged=True,
        no_global_scheduler_binding_worker_or_environment_change=True,original_task_bytes_preserved=True))
    print('B21_DISPATCH_QUALIFICATION_CORRECTED',len(submitted),flush=True)

if __name__=='__main__':main()
