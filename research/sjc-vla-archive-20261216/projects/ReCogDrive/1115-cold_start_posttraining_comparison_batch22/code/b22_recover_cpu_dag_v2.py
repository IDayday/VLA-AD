"""Archive only this batch's unstarted/failed definitions, keep bytes and receipts.

No worker, running job, global control, or scheduler implementation is changed.
Unstarted tasks are archived only while an upstream dependency is incomplete,
so no worker can already have selected them as a ready candidate.
"""
from b22_common_v1 import *
import subprocess
POOL=Path('/mnt/workspace/compute-pool/pools/main');CLI='/mnt/workspace/compute-pool/bin/pool'

def main():
    assert read(ROOT/'acceptance/CPU_RAW_RECORD_ROUNDTRIP_DSW_V1.json')['status']=='PASS_B22_CPU_V2_RECORD_MULTIPROCESS_ROUNDTRIP'
    mapping={};old_tasks={}
    for group in GROUPS:
        slug=group.lower().replace('-','_')
        tails=['six_LR_panel_scores_and_freeze_v1']
        if group.endswith('BAL'):
            tails+=['own_Base_hard_mining_v1','native_real16_v1','native_real16_accept_v1',
                    'LR1_pilot_train_v1','LR2_pilot_train_v1','LR3_pilot_train_v1','six_LR_panel_predictions_v1']
        for tail in tails:
            old=slug+'_'+tail;mapping[old]=old[:-2]+'v2'
            old_tasks[old]=read(POOL/'tasks'/(old+'.json'))
    archive=POOL/'archive/b22_superseded_cpu_parent_import_v2';archive.mkdir(parents=True,exist_ok=True)
    records=[]
    # All scientific GPU training being replaced is still blocked on mining.
    for old,new in mapping.items():
        task=old_tasks[old];assert task['group']=='b22_v1' and old.startswith('b22_')
        claim=POOL/'claims'/old/'STARTED.json';result=POOL/'results'/(old+'.json')
        if claim.exists():assert result.exists() and read(result)['status']=='FAILED' and task['resources']['gpus']==0
        else:assert any(not (POOL/'results'/(dep+'.json')).exists() or read(POOL/'results'/(dep+'.json'))['status']!='COMPLETE' for dep in task['after'])
        original=POOL/'tasks'/(old+'.json');saved=archive/original.name;assert not saved.exists()
        expected=sha(original);os.rename(original,saved);assert sha(saved)==expected
        records.append(dict(old=old,new=new,archive=ref(saved),old_started=claim.exists(),old_result=ref(result) if result.exists() else None))
    save(ROOT/'resources/SUPERSEDED_TASKS_V2.json',dict(status='OWN_BLOCKED_OR_FAILED_TASKS_ARCHIVED_BYTE_IDENTICAL',time=stamp(),
        mapping=mapping,records=records,no_running_GPU_or_CPU_task_stopped=True,no_global_control_or_facility_changes=True))
    replacements=[]
    for old,new in mapping.items():
        task=old_tasks[old];args=[s.replace('b22_mining_v1.py','b22_mining_v2.py').replace('b22_train_v3.py','b22_train_v5.py')
                .replace('b22_lr_select_v1.py','b22_lr_select_v2.py') for s in task['argv']]
        # The acceptance script's explicit source task argument also changes.
        args=[mapping.get(s,s) for s in args]
        cmd=[CLI,'submit','--id',new,'--group','b22_recovery_v2','--gpus',str(task['resources']['gpus']),
             '--cpus',str(task['resources']['cpus']),'--mem-gb',str(task['resources']['memory_gb']),
             '--priority',str(task['priority']),'--cwd',str(ROOT),'--stall-seconds','1800','--env','PYTHONDONTWRITEBYTECODE=1']
        for dep in task['after']:cmd+=['--after',mapping.get(dep,dep)]
        for condition in task['requires_status']:cmd+=['--require-status',condition['path']+'='+condition['status']]
        for path in task['code_files']:cmd+=['--code',path.replace('{workspace}',str(W.parent))]
        for name in ['b22_mining_v2.py','b22_train_v5.py','b22_lr_select_v2.py','b22_score_v2.py']:cmd+=['--code',str(ROOT/'code'/name)]
        if not task.get('allow_idle_fill',True):cmd+=['--no-fill']
        receipt=json.loads(subprocess.check_output(cmd+['--']+args,text=True))
        save(ROOT/'resources/submissions'/(new+'.json'),receipt);replacements.append(new)
    save(ROOT/'resources/CPU_RECOVERY_TASK_GRAPH_V2.json',dict(status='SUBMITTED_CPU_IMPORT_RECOVERY_WITH_UNCHANGED_SCIENCE',time=stamp(),
        mapping=mapping,replacements=replacements,source_gate=ref(ROOT/'acceptance/CPU_RAW_RECORD_ROUNDTRIP_DSW_V1.json'),
        cold_GPU_caches_not_recomputed=True,NAT_training_and_all_inflight_S255_not_changed=True))
    print('B22_CPU_RECOVERY_DAG_SUBMITTED',len(replacements),flush=True)

if __name__=='__main__':main()
