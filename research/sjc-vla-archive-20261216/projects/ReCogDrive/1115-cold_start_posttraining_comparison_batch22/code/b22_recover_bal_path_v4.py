"""Preserve failed pre-update BAL gates; replace only own failed/blocked descendants."""
from b22_common_v1 import *
import subprocess
POOL=Path('/mnt/workspace/compute-pool/pools/main');CLI='/mnt/workspace/compute-pool/bin/pool'

def main():
    previous=read(ROOT/'resources/SUPERSEDED_TASKS_V3.json');pending=[];newmap={}
    for group in ['B22-SFT-BAL','B22-GRPO-BAL']:
        slug=group.lower().replace('-','_')
        names=[slug+'_'+t for t in ['native_real16_v2','native_real16_accept_v2','LR1_pilot_train_v2','LR2_pilot_train_v2','LR3_pilot_train_v2','six_LR_panel_predictions_v2','six_LR_panel_scores_and_freeze_v3']]
        kind='SFT' if 'SFT' in group else 'GRPO';steps=[1341,2682] if kind=='SFT' else [336,672]
        names += [slug+f'_LR{k}_U{u:08d}_CPU_score_v3' for k in [1,2,3] for u in steps]
        for old in names:
            task=read(POOL/'tasks'/(old+'.json'));assert task['group'].startswith('b22_')
            result=POOL/'results'/(old+'.json');started=POOL/'claims'/old/'STARTED.json'
            if started.exists():assert result.exists() and read(result)['status']=='FAILED' and 'native_real16_v2' in old
            else:assert any(not (POOL/'results'/(d+'.json')).exists() or read(POOL/'results'/(d+'.json'))['status']!='COMPLETE' for d in task['after'])
            new=old[:-2]+'v4';newmap[old]=new;pending.append((old,new,task))
    records=list(previous['records']);archive=POOL/'archive/b22_superseded_BAL_label_path_v4';archive.mkdir(parents=True,exist_ok=True)
    for old,new,task in pending:
        original=POOL/'tasks'/(old+'.json');dest=archive/original.name;expected=sha(original)
        os.rename(original,dest);assert sha(dest)==expected
        result=POOL/'results'/(old+'.json')
        records.append(dict(old=old,new=new,archive=ref(dest),old_started=(POOL/'claims'/old/'STARTED.json').exists(),old_result=ref(result) if result.exists() else None))
    mapping={k:newmap.get(v,v) for k,v in previous['mapping'].items()};mapping.update(newmap)
    save(ROOT/'resources/SUPERSEDED_TASKS_V4.json',dict(status='BAL_WRONG_LABEL_PATH_RECOVERED_NO_SCIENTIFIC_UPDATE_IN_FAILED_GATES',time=stamp(),
        mapping=mapping,records=records,no_inflight_task_stopped=True,no_label_or_sampling_configuration_change=True,
        original_failure_retained=True,previous=ref(ROOT/'resources/SUPERSEDED_TASKS_V3.json')))
    ids=[]
    for old,new,task in pending:
        args=[mapping.get(v,v).replace('b22_train_v5.py','b22_train_v12.py') for v in task['argv']]
        cmd=[CLI,'submit','--id',new,'--group','b22_BAL_path_recovery_v4','--gpus',str(task['resources']['gpus']),
            '--cpus',str(task['resources']['cpus']),'--mem-gb',str(task['resources']['memory_gb']),
            '--priority',str(task['priority']),'--cwd',str(ROOT),'--stall-seconds','1800','--env','PYTHONDONTWRITEBYTECODE=1']
        for dep in task['after']:cmd+=['--after',mapping.get(dep,dep)]
        for c in task['requires_status']:cmd+=['--require-status',c['path']+'='+c['status']]
        cmd+=['--require-status',str(ROOT/'acceptance/BAL_PATH_ACTUAL_UPDATES_DSW_V5.json')+'=PASS_B22_BOTH_BAL_FRESH_LABELS_REAL_DSW_UPDATES']
        for path in task['code_files']:cmd+=['--code',path.replace('{workspace}',str(W.parent))]
        cmd+=['--code',str(ROOT/'code/b22_train_v12.py')]
        receipt=json.loads(subprocess.check_output(cmd+['--']+args,text=True));save(ROOT/'resources/submissions'/(new+'.json'),receipt);ids.append(new)
    save(ROOT/'resources/BAL_PATH_RECOVERY_TASK_GRAPH_V4.json',dict(status='SUBMITTED_BAL_PATH_RECOVERY_AFTER_ACTUAL_DSW_GATE',time=stamp(),tasks=ids,
        no_NAT_or_S255_task_changed=True,same_fresh_hard_sets_and_trajectory_GT=True))
    print('B22_BAL_PATH_RECOVERY_SUBMITTED',len(ids),flush=True)

if __name__=='__main__':main()
