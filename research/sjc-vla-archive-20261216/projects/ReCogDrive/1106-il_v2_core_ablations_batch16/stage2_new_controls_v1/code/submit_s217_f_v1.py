"""Lowest-priority fixed front context and the two matched F-only trainings."""
from s215_common_v1 import *
import subprocess
if __name__=='__main__':
    prep=read(ROOT/'resources/S217_EXTRA_TRAIN_PREPARATION_V3.json')
    gate=read(ROOT/'resources/S217_EXTRA_F_DSW_ACCEPTANCE_V1.json');assert gate['source']==ref(ROOT/'code/s217_extra_score_v1.py')
    assert gate['status']=='PASS_REAL_AND_SYNTHETIC_EXTRA_BCE_F_DSW'
    pilot=read(ROOT/'synthetic_front_context_v1/DSW/rank00.json');assert pilot['scenes']==1
    source=read(pilot['outputs'][0]['path']);assert source['single_front_vs_four_batched_first_camera_error']<2e-4
    input_graph=read(ROOT/'resources/SYNTHETIC_INPUT_TASK_GRAPH_V1.json');domain=next(d for d in input_graph['domains'] if d['domain']=='SimScale')
    priority=input_graph['priority'];tasks=[]
    codes=[ROOT/'code'/name for name in ['s215_common_v1.py','synthetic_front_context_v1.py','synthetic_pickle_compat_v1.py',
        'synthetic_cache_v1.py','s217_extra_score_v1.py','s217_extra_launch_v1.py','s217_extra_accept_v1.py','s218_accept_v1.py']]
    def submit(suffix,gpu,cpu,mem,args,needs):
        ident='b16_s217_'+suffix+'_v1';cmd=['/mnt/workspace/compute-pool/bin/pool','submit','--id',ident,
            '--group','b16_s217_scoring_aux_v1','--gpus',str(gpu),'--cpus',str(cpu),'--mem-gb',str(mem),
            '--priority',str(priority),'--stall-seconds','1800']
        for dep in needs:cmd+=['--after',dep]
        for code in codes:cmd+=['--code',str(code)]
        result=json.loads(subprocess.check_output(cmd+['--','{python}','-u','-B']+list(map(str,args)),text=True))
        save(ROOT/'resources/tasks'/f'{ident}.json',result);tasks.append(ident);return ident
    visual=ROOT/'code/synthetic_front_context_v1.py'
    real=submit('front_context_real16',16,64,256,[visual,'launch','--scope','real16'],[domain['eligibility']])
    real_accept=submit('front_context_real16_accept',0,12,64,[visual,'accept','--scope','real16'],[real])
    formal=submit('front_context_formal',16,64,256,[visual,'launch'],[real_accept])
    context=submit('front_context_formal_accept',0,12,64,[visual,'accept'],[formal])
    packed=submit('matched_extra_pack',0,12,64,[visual,'pack'],[context,domain['label_merge']])
    formal_fs=[]
    for config in prep['configs']:
        cfg=read(config['path']);short=cfg['extra_kind'].lower();launch=ROOT/'code/s217_extra_launch_v1.py'
        real=submit(short+'_F_real16',16,96,384,[launch,'--config',config['path'],'--scope','real16_gate_v1','--steps','2'],[])
        formal_fs.append(submit(short+'_F_formal',16,96,384,[launch,'--config',config['path']],[real,packed]))
    accepted=submit('matched_extra_F_accept',0,12,64,[ROOT/'code/s217_extra_accept_v1.py'],formal_fs)
    save(ROOT/'resources/S217_F_TASK_GRAPH_V1.json',dict(status='SUBMITTED_TWO_MATCHED_F_AUXILIARY_CONFIGURATIONS',
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(),priority=priority,tasks=tasks,acceptance=accepted,
        preparation=ref(ROOT/'resources/S217_EXTRA_TRAIN_PREPARATION_V3.json'),
        no_A3_training=True,no_new_library=True,no_added_optimizer_steps=True))
    print('S217_FRONT_CONTEXT_AND_TWO_MATCHED_EXTRA_F_TRAINING_TASKS_SUBMITTED',len(tasks),priority,flush=True)
