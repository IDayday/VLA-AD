"""After DSW true-input gate, independent actual16 gates and two formal F configurations."""
from s215_common_v1 import *
import subprocess
EXTRA=ROOT/'S218_v2_component_alignment'
def main():
    gate=read(EXTRA/'DSW_TRAINING_ACCEPTANCE_V2.json')
    assert gate['status']=='PASS_S218_TWO_CONFIG_DSW_LOSS_GRADIENT_AND_READOUT'
    assert gate['source']==ref(ROOT/'code/s218_score_v2.py')
    graph=read(ROOT/'resources/S218_LABEL_TASK_GRAPH_V2.json');tasks=[]
    codes=[ROOT/'code'/name for name in ['s215_common_v1.py','s218_score_v2.py','s218_train_launch_v1.py','s218_accept_v1.py','s218_privileged_v1.py']]
    codes+=[B16/'frozen/train_v1/b13_common.py',B16/'frozen/train_v1/b13_v2_policy_math.py']
    def submit(ident,gpu,cpu,mem,args,needs):
        cmd=['/mnt/workspace/compute-pool/bin/pool','submit','--id',ident,'--group','b16_s218_v2_component_alignment_v1',
            '--gpus',str(gpu),'--cpus',str(cpu),'--mem-gb',str(mem),'--priority','-210','--stall-seconds','1800']
        for dep in needs:cmd+=['--after',dep]
        for p in codes:cmd+=['--code',str(p)]
        d=json.loads(subprocess.check_output(cmd+['--','{python}','-u','-B']+list(map(str,args)),text=True))
        save(ROOT/'resources/tasks'/f'{ident}.json',d);tasks.append(ident);return ident
    complete=[]
    for mode in ['AUX8','JOINT8']:
        base='b16_s218_'+mode.lower()
        real=submit(base+'_real16_v1',16,96,384,[ROOT/'code/s218_train_launch_v1.py','--mode',mode,'--scope','real16_gate_v1','--steps','2'],[])
        formal=submit(base+'_formal_v1',16,96,384,[ROOT/'code/s218_train_launch_v1.py','--mode',mode],
            [real,graph['merge']]);complete.append(formal)
    diagnostic=submit('b16_s218_privileged_v1',0,12,64,[ROOT/'code/s218_privileged_v1.py'],[graph['merge']])
    accepted=submit('b16_s218_four_row_independent_accept_v1',0,12,64,[ROOT/'code/s218_accept_v1.py'],complete+[diagnostic])
    save(ROOT/'resources/S218_TRAINING_TASK_GRAPH_V1.json',dict(status='SUBMITTED_S218_TWO_TRAININGS_FOUR_TIED_COMPARISONS',
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(),priority=-210,tasks=tasks,acceptance=accepted,
        DSW_gate=ref(EXTRA/'DSW_TRAINING_ACCEPTANCE_V2.json'),no_A3_training=True,
        no_existing_task_modified=True,no_global_waiting_barrier=True))
    print('S218_TWO_MATCHED_TRAINING_CONFIGURATIONS_SUBMITTED',flush=True)
if __name__=='__main__':main()
