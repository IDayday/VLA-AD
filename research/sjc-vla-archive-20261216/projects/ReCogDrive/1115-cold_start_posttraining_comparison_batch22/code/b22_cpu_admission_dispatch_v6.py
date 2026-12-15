"""Requeue only dependency-blocked CPU validation tasks to use spare CPUs. No global controls."""
from b22_common_v1 import *
import subprocess
POOL=Path('/mnt/workspace/compute-pool/pools/main');CLI='/mnt/workspace/compute-pool/bin/pool'

def complete(ident):
    p=POOL/'results'/(ident+'.json');return p.exists() and read(p)['status']=='COMPLETE'

def main():
    previous=read(ROOT/'resources/SUPERSEDED_TASKS_V5.json');new={};records=list(previous['records']);tasks=[]
    untouched=[]
    for receipt in sorted((ROOT/'resources/submissions').glob('b22_*_formal_TUNE_U*_scores_v2.json')):
        old=receipt.stem
        if old in previous['mapping']:continue
        path=POOL/'tasks'/receipt.name
        if not path.exists():continue
        task=read(path);assert task['resources']['gpus']==0
        # Never retire READY, claimed, running or completed tasks. An unstarted
        # GPU dependency cannot finish while this small atomic archive executes.
        if (POOL/'claims'/old).exists() or all(complete(d) for d in task['after']):untouched.append(old);continue
        if any((POOL/'claims'/d).exists() for d in task['after']):untouched.append(old);continue
        ident=old[:-2]+'v3';assert not (POOL/'tasks'/(ident+'.json')).exists();new[old]=ident;tasks.append((old,ident,task))
    archive=POOL/'archive/b22_superseded_blocked_CPU_admission_v6';archive.mkdir(parents=True,exist_ok=True)
    for old,ident,task in tasks:
        assert not (POOL/'claims'/old).exists()
        assert all(not (POOL/'claims'/d).exists() for d in task['after'])
        source=POOL/'tasks'/(old+'.json');destination=archive/source.name;expected=sha(source)
        os.rename(source,destination);assert sha(destination)==expected
        records.append(dict(old=old,new=ident,archive=ref(destination),old_started=False,old_result=None))
    mapping={k:new.get(v,v) for k,v in previous['mapping'].items()};mapping.update(new)
    save(ROOT/'resources/SUPERSEDED_TASKS_V6.json',dict(status='OWN_BLOCKED_CPU_VALIDATION_ADMISSION_SCIENCE_UNCHANGED',time=stamp(),mapping=mapping,records=records,
        previous=ref(ROOT/'resources/SUPERSEDED_TASKS_V5.json'),untouched_ready_claimed_or_running=untouched,
        no_global_scheduler_changes=True,no_GPU_job_stopped=True,no_scientific_output_or_budget_change=True))
    for old,ident,task in tasks:
        cmd=[CLI,'submit','--id',ident,'--group','b22_v1','--gpus','0','--cpus','14','--mem-gb','96',
            '--priority','19','--cwd',str(ROOT),'--env','PYTHONDONTWRITEBYTECODE=1','--stall-seconds','1800']
        for dep in task['after']:cmd+=['--after',dep]
        for path in task['code_files']:cmd+=['--code',path.replace('{workspace}',str(W.parent))]
        receipt=json.loads(subprocess.check_output(cmd+['--']+task['argv'],text=True));save(ROOT/'resources/submissions'/(ident+'.json'),receipt)
    save(ROOT/'resources/CPU_VALIDATION_ADMISSION_V6.json',dict(status='SUBMITTED_BLOCKED_CPU_VALIDATION_TO_SPARE_CPU_CAPACITY',time=stamp(),tasks=[v[1] for v in tasks],untouched=untouched,
        CPU_priority=19,GPU_validation_priority=20,formal_training_priority=-70,
        no_inflight_or_ready_task_retired=True,dependency_nodes_unbound=True))
    print('B22_CPU_ADMISSION_UPDATED',len(tasks),'UNCHANGED_READY_OR_CLAIMED',len(untouched),flush=True)

if __name__=='__main__':main()
