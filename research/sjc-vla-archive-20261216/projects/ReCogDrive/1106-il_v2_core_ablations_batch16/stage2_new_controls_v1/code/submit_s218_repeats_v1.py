"""Repeat only the two declared F configurations; main A3 remains fixed."""
from s215_common_v1 import *
import subprocess
EXTRA=ROOT/'S218_v2_component_alignment'
if __name__=='__main__':
    assert read(EXTRA/'ACCEPTANCE_V1.json')['status'].startswith('PASS')
    decision=read(EXTRA/'REPEAT_DECISION_V1.json');assert decision['not_full_A3_training_seed_repeats']
    codes=[ROOT/'code'/p for p in ['s215_common_v1.py','s218_score_v2.py','s218_train_launch_v1.py','s218_accept_repeats_v2.py']]
    tasks=[]
    def submit(ident,gpu,cpu,mem,args,needs):
        cmd=['/mnt/workspace/compute-pool/bin/pool','submit','--id',ident,'--group','b16_s218_F_repeats_v1',
            '--gpus',str(gpu),'--cpus',str(cpu),'--mem-gb',str(mem),'--priority','-210','--stall-seconds','1800']
        for dep in needs:cmd+=['--after',dep]
        for code in codes:cmd+=['--code',str(code)]
        result=json.loads(subprocess.check_output(cmd+['--','{python}','-u','-B']+list(map(str,args)),text=True))
        save(ROOT/'resources/tasks'/f'{ident}.json',result);tasks.append(ident);return ident
    for seed in decision['seeds']:
        formal=[]
        for mode in decision['configs']:
            prefix=f'b16_s218_{mode.lower()}_S{seed}'
            real=submit(prefix+'_real16_v1',16,96,384,[ROOT/'code/s218_train_launch_v1.py','--mode',mode,
                '--seed',seed,'--scope','real16_gate_v1','--steps','2'],[])
            formal.append(submit(prefix+'_formal_v1',16,96,384,[ROOT/'code/s218_train_launch_v1.py','--mode',mode,'--seed',seed],[real]))
        submit(f'b16_s218_S{seed}_repeat_accept_v2',0,12,64,[ROOT/'code/s218_accept_repeats_v2.py','--seed',seed],formal)
    save(ROOT/'resources/S218_REPEAT_TASK_GRAPH_V1.json',dict(status='SUBMITTED_F_ONLY_MATCHED_S218_REPEATS',
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(),priority=-210,tasks=tasks,
        decision=ref(EXTRA/'REPEAT_DECISION_V1.json'),fixed_main_A3=True,no_new_training_configuration_type=True))
    print('S218_TWO_F_CONFIGURATIONS_TWO_ADDITIONAL_SEEDS_SUBMITTED',len(tasks),flush=True)
