"""Upgrade only own blocked unstarted CPU scoring; no GPU job or live scorer stopped."""
from b22_common_v1 import *
import subprocess
POOL=Path('/mnt/workspace/compute-pool/pools/main');CLI='/mnt/workspace/compute-pool/bin/pool'

def main():
    previous=read(ROOT/'resources/SUPERSEDED_TASKS_V4.json');new={};records=list(previous['records']);tasks=[]
    for p in (ROOT/'resources/submissions').glob('b22_*_formal_TUNE_U*_scores_v1.json'):
        if p.stem in previous['mapping']:continue
        task=read(POOL/'tasks'/p.name)
        if (POOL/'claims'/p.stem).exists():continue
        if any((POOL/'claims'/dep/'STARTED.json').exists() for dep in task['after']):continue
        if all((POOL/'results'/(d+'.json')).exists() and read(POOL/'results'/(d+'.json'))['status']=='COMPLETE' for d in task['after']):continue
        ident=p.stem[:-2]+'v2';new[p.stem]=ident;tasks.append((p.stem,ident,task))
    archive=POOL/'archive/b22_superseded_blocked_CPU_score13_v5';archive.mkdir(parents=True,exist_ok=True)
    for old,ident,task in tasks:
        source=POOL/'tasks'/(old+'.json');destination=archive/source.name;expected=sha(source)
        os.rename(source,destination);assert sha(destination)==expected
        records.append(dict(old=old,new=ident,archive=ref(destination),old_started=False,old_result=None))
    mapping={k:new.get(v,v) for k,v in previous['mapping'].items()};mapping.update(new)
    save(ROOT/'resources/SUPERSEDED_TASKS_V5.json',dict(status='OWN_BLOCKED_CPU_SCORES_UPGRADED_AFTER_EXACT_NODE_PARITY',time=stamp(),
        mapping=mapping,records=records,previous=ref(ROOT/'resources/SUPERSEDED_TASKS_V4.json'),
        no_inflight_or_GPU_task_stopped=True,source=ref(ROOT/'acceptance/CPU_SCORE_CONCURRENCY_NODE_V1.json')))
    for old,ident,task in tasks:
        args=[v.replace('b22_score_v2.py','b22_score_v3.py') for v in task['argv']]+['--workers','13']
        cmd=[CLI,'submit','--id',ident,'--group','b22_v1','--gpus','0','--cpus','14','--mem-gb','96',
            '--priority',str(task['priority']),'--cwd',str(ROOT),'--env','PYTHONDONTWRITEBYTECODE=1','--stall-seconds','1800']
        for dep in task['after']:cmd+=['--after',dep]
        for path in task['code_files']:cmd+=['--code',path.replace('{workspace}',str(W.parent))]
        cmd+=['--code',str(ROOT/'code/b22_score_v3.py'),'--code',str(ROOT/'acceptance/CPU_SCORE_CONCURRENCY_NODE_V1.json')]
        d=json.loads(subprocess.check_output(cmd+['--']+args,text=True));save(ROOT/'resources/submissions'/(ident+'.json'),d)
    save(ROOT/'resources/CPU_SCORE13_TASK_UPGRADE_V5.json',dict(status='SUBMITTED_NO_SCIENCE_CHANGE_CPU_SCORE_PARALLELISM',time=stamp(),tasks=[x[1] for x in tasks],
        existing_inflight_scorers_unchanged=True,formal_TUNE_labels_and_selection_rule_unchanged=True))
    print('BLOCKED_CPU_SCORE_TASKS_UPGRADED',len(tasks),flush=True)

if __name__=='__main__':main()
