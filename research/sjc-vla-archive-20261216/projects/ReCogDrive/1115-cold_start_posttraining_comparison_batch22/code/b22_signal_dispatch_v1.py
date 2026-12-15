"""Pure CPU summaries of already required pilot logs; no additional training."""
from b22_common_v1 import *
import subprocess
CLI='/mnt/workspace/compute-pool/bin/pool'

def main():
    mapping=read(ROOT/'resources/SUPERSEDED_TASKS_V4.json')['mapping'];ids=[]
    for group in ['B22-GRPO-NAT','B22-GRPO-BAL']:
        slug=group.lower().replace('-','_')
        for k in [1,2,3]:
            task=mapping.get(slug+f'_LR{k}_pilot_train_v1',slug+f'_LR{k}_pilot_train_v1')
            out=ROOT/'analysis/rl_signal'/group/(task+'.json')
            if out.exists():continue
            ident=slug+f'_LR{k}_pilot_signal_summary_v1'
            if (ROOT/'resources/submissions'/(ident+'.json')).exists():continue
            cmd=[CLI,'submit','--id',ident,'--group','b22_signal_analysis_v1','--gpus','0','--cpus','2','--mem-gb','8',
                '--priority','-10','--cwd',str(ROOT),'--env','PYTHONDONTWRITEBYTECODE=1','--after',task]
            for name in ['b22_common_v1.py','b22_signal_summary_v2.py']:cmd+=['--code',str(ROOT/'code'/name)]
            args=['{python}','-u','-B',str(ROOT/'code/b22_signal_summary_v2.py'),'--group',group,'--trial',f'LR{k}_R8','--scope','pilot','--task',task]
            receipt=json.loads(subprocess.check_output(cmd+['--']+args,text=True));save(ROOT/'resources/submissions'/(ident+'.json'),receipt);ids.append(ident)
    save(ROOT/'resources/REQUIRED_PILOT_RL_SIGNAL_SUMMARY_TASKS_V1.json',dict(status='SUBMITTED_LOG_ONLY_RL_SIGNAL_ANALYSIS',time=stamp(),tasks=ids,
        no_new_training_or_model_configuration=True,all_required_actual_production_groups_used=True))
    print('LOG_ONLY_RL_SIGNAL_ANALYSIS_QUEUED',len(ids),flush=True)

if __name__=='__main__':main()
