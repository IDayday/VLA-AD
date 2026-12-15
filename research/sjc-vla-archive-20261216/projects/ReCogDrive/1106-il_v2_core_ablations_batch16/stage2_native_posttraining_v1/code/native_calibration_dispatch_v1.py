"""Only the two explicitly permitted data-ratio corrections, same seed/init."""
from native_common_v1 import *
import subprocess
def submit(name,script,args,gpus=0,cpus=8,mem=32,priority=120,requirements=(),needs=()):
    cmd=['/mnt/workspace/compute-pool/bin/pool','submit','--id',name,'--group','b16_native_posttraining_v1','--gpus',str(gpus),'--cpus',str(cpus),'--mem-gb',str(mem),'--priority',str(priority),'--cwd',str(W)]
    for source in [ROOT/'code/native_common_v1.py',ROOT/'code/native_model_v3.py',ROOT/'code/native_model_v1.py']:cmd+=['--code',str(source)]
    for path,status in requirements:cmd+=['--require-status',str(path)+'='+status]
    for ident in needs:cmd+=['--after',ident]
    cmd+=['--','python','-u','-B',str(ROOT/'code'/script)]+list(map(str,args))
    d=subprocess.run(cmd,capture_output=True,text=True,check=True);save(ROOT/'resources/submitted'/f'{name}.json',__import__('json').loads(d.stdout));return name
if __name__=='__main__':
    tasks=[]
    for alias in ['S221_S10','S222_H25']:
        for segment in range(6):
            prefix='b16_'+alias.lower()+f'_seg{segment:02d}';requirements=[(ROOT/'acceptance/BOUNDED_CALIBRATIONS_DSW_V1.json','PASS_TWO_CONSERVATIVE_NATIVE_DATA_RECIPES_DSW')]
            if segment:requirements.append((ROOT/f'runs/{alias}/formal/segment{segment-1:02d}/COMPLETE.json','COMPLETE_NATIVE_TRAINING_SEGMENT'))
            if segment>=2:requirements.append((ROOT/f'evaluation/{alias}/segment{segment-2:02d}/TUNE/COMPLETE.json','PASS_NATIVE_POLICY_FULL_OFFICIAL_V2_POPULATION'))
            tasks.append(submit(prefix+'_train_v5','native_train_v5.py',['pool','--experiment',alias,'--scope','formal','--segment',segment],16,96,384,125,requirements))
            for action,gpus,cpus,mem,needs in [('gpu_pool',16,96,384,[]),('metric',0,64,160,[prefix+'_TUNE_plans_v4']),('merge',0,8,96,[prefix+'_TUNE_metric_v4'])]:
                name='plans' if action=='gpu_pool' else action;args=[action,'--experiment',alias,'--population','TUNE','--segment',segment,'--training-scope','formal']
                if action=='metric':args+=['--workers',56]
                tasks.append(submit(prefix+'_TUNE_'+name+'_v4','native_evaluate_v4.py',args,gpus,cpus,mem,115 if gpus else 110,
                    [(ROOT/f'runs/{alias}/formal/segment{segment:02d}/COMPLETE.json','COMPLETE_NATIVE_TRAINING_SEGMENT'),(ROOT/'acceptance/REAL16_EVALUATION_V2.json','PASS_UPDATED_NATIVE_POLICY_FULL16_EVALUATION')],needs))
        tasks.append(submit('b16_'+alias.lower()+'_curve_review_v1','native_curve_review_alias_v1.py',[alias],priority=100,
            requirements=[(ROOT/f'evaluation/{alias}/segment{j:02d}/TUNE/COMPLETE.json','PASS_NATIVE_POLICY_FULL_OFFICIAL_V2_POPULATION') for j in range(6)]))
        tasks.append(submit('b16_'+alias.lower()+'_selected_eval_dispatch_v1','native_selected_alias_dispatch_v1.py',[alias],priority=100,
            requirements=[(ROOT/f'selection/{alias}/CURVE_REVIEW_V1.json','FROZEN_NATIVE_UPDATED_CHECKPOINT_BY_FULL_TUNE')]))
    save(ROOT/'resources/BOUNDED_CALIBRATION_TASK_GRAPH_V1.json',dict(status='TWO_PREDECLARED_CONSERVATIVE_CALIBRATIONS_SUBMITTED',tasks=tasks,
      same_training_seed=20261027,same_original_IL=True,no_TEST_used_for_calibration=True,no_additional_data_ratio_or_seed_grid=True,initial_six_continue_unchanged=True))
    print('TWO_BOUNDED_NATIVE_CALIBRATIONS_QUEUED',len(tasks),flush=True)
