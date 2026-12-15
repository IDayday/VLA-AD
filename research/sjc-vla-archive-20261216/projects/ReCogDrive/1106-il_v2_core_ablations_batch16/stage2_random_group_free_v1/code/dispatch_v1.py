"""Highest-priority matched end-to-end graph; no in-flight task is modified."""
from pathlib import Path
import json,subprocess,datetime,hashlib
ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
GROUP='b16_random_group_free_v1';CLI='/mnt/workspace/compute-pool/bin/pool'
def read(p):return json.loads(Path(p).read_text())
def write(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(d,f,indent=2);f.write('\n')
def submit(ident,gpus,cpus,mem,deps,args,codes=(),requires=()):
    p=ROOT/'resources/submissions'/(ident+'.json')
    if p.exists():return ident
    cmd=[CLI,'submit','--id',ident,'--group',GROUP,'--gpus',str(gpus),'--cpus',str(cpus),'--mem-gb',str(mem),
        '--priority',('0' if '_feedback_real16_v1' in ident else '1') if gpus else '0','--cwd',str(ROOT),'--stall-seconds','1800','--env','PYTHONDONTWRITEBYTECODE=1']
    for x in deps:cmd+=['--after',x]
    for x in codes:cmd+=['--code',str(x)]
    for x,status in requires:cmd+=['--require-status',str(x)+'='+status]
    d=json.loads(subprocess.check_output(cmd+['--']+list(map(str,args)),text=True));write(p,d);return ident

def main():
    assert read(ROOT/'resources/DSW_FEEDBACK_ACCEPTANCE_V1.json')['status']=='PASS_THREE_RANDOM_GROUP_FREE_ACTUAL_G_DSW'
    models=read(ROOT/'resources/MODELS_V1.json')['models'];tasks=[]
    fcode=[B16/'code/feedback_job.py',*[B16/'frozen/feedback_v1'/n for n in ['b16_feedback_worker.py','b16_feedback_merge.py','b16_cross_kv.py']],B16/'resources/TRAIN_BUILD.json']
    traincode=[ROOT/'code/measured_kernel_v1.py',ROOT/'code/measured_train_job_v1.py',ROOT/'code/measured_a3_launch_v1.py',
        ROOT/'code/measured_score_launch_v1.py',B16/'code/score_ddp.py',B16/'resources/TRAIN_BUILD.json',
        *[B16/'frozen/train_v1'/n for n in ['b13_v1_train.py','b13_v1_prediction.py','b13_v1_launch.py']]]
    # Submit every small actual16 bank gate first, then round-robin full shards.
    for m in models:
        pre='b16_rgroup_free_'+m['slug'];m['prefix']=pre;folder=Path(m['folder']);lib=m['library'];cp=m['config']
        gate=submit(pre+'_feedback_real16_v1',16,160,512,[],['{python}','-u','-B',B16/'code/feedback_job.py','pool','--library',lib,'--scope','real16'],fcode,
            [(folder/'K32/DSW_GATE.json','PASS_B13_IL_FULL_FEEDBACK_DSW')])
        accept=submit(pre+'_feedback_real16_accept_v1',0,8,48,[gate],['{python}','-u','-B',B16/'code/accept_low_dimension_real16_v1.py','--library',lib],[B16/'code/accept_low_dimension_real16_v1.py'])
        m['real_gate_task']=accept;m['feedback_tasks']=[];tasks.extend([gate,accept])
    for shard in range(16):
        for m in models:
            ident=submit(m['prefix']+f'_feedback_p{shard:02d}_v1',16,160,512,[m['real_gate_task']],
                ['{python}','-u','-B',B16/'code/feedback_job.py','pool','--library',m['library'],'--pool',shard,'--world','1024'],fcode)
            m['feedback_tasks'].append(ident);tasks.append(ident)
    for m in models:
        pre=m['prefix'];cp=m['config'];lib=m['library'];folder=Path(m['folder']);deps=m['feedback_tasks'];statusdir=ROOT/'acceptance'/m['slug']
        teacher=submit(pre+'_teacher_v1',0,16,48,deps,['{python}','-u','-B',B16/'code/prepare_teacher.py','--library',lib],[B16/'code/prepare_teacher.py'])
        official=submit(pre+'_official_policy_gate_v1',0,8,48,deps,['{python}','-u','-B',B16/'code/check_actual_policy_gate.py','--library',lib],fcode+[B16/'code/check_actual_policy_gate.py'])
        merge=submit(pre+'_feedback_merge_v1',0,32,128,[official],['{python}','-u','-B',B16/'code/feedback_job.py','merge','--library',lib],fcode)
        accepted=submit(pre+'_source_accept_v1',0,8,48,[teacher,merge],['{python}','-u','-B',B16/'code/accept_library.py','--library',lib],[B16/'code/accept_library.py'])
        a3real=submit(pre+'_A3_real16_v1',16,96,384,[teacher],['{python}','-u','-B',ROOT/'code/measured_train_job_v1.py','train','--config',cp,'--scope','real16','--steps','2'],traincode,
            [(statusdir/'A3_DSW_V1.json','PASS_RANDOM_GROUP_FREE_A3_SINGLE_CARD_UPDATE')])
        a3accept=submit(pre+'_A3_real16_accept_v1',0,4,24,[a3real],['{python}','-u','-B',ROOT/'code/accept_training_gate_v1.py','--config',cp,'--part','A3'],traincode+[ROOT/'code/accept_training_gate_v1.py'])
        train=submit(pre+'_A3_formal_v1',16,96,384,[a3accept],['{python}','-u','-B',ROOT/'code/measured_train_job_v1.py','train','--config',cp],traincode)
        predict=submit(pre+'_prediction_v1',16,96,384,[train],['{python}','-u','-B',ROOT/'code/measured_train_job_v1.py','predict','--config',cp],traincode)
        freal=submit(pre+'_F_real16_v1',16,96,384,[predict,accepted],['{python}','-u','-B',ROOT/'code/measured_score_launch_v1.py','--config',cp,'--scope','real16','--steps','1'],traincode,
            [(statusdir/'F_DSW_V1.json','PASS_RANDOM_GROUP_FREE_SCORER_SINGLE_CARD_UPDATE')])
        faccept=submit(pre+'_F_real16_accept_v1',0,4,24,[freal],['{python}','-u','-B',ROOT/'code/accept_training_gate_v1.py','--config',cp,'--part','F'],traincode+[ROOT/'code/accept_training_gate_v1.py'])
        score=submit(pre+'_F_formal_v1',16,96,384,[faccept],['{python}','-u','-B',ROOT/'code/measured_score_launch_v1.py','--config',cp],traincode)
        final=submit(pre+'_full_accept_v1',0,8,48,[score],['{python}','-u','-B',B16/'code/accept_one_ablation.py','--config',cp],[B16/'code/accept_one_ablation.py',B16/'resources/NEW_BASELINE.json'])
        m.update(teacher_task=teacher,source_accept_task=accepted,A3_real_task=a3real,A3_accept_task=a3accept,A3_formal_task=train,prediction_task=predict,F_real_task=freal,F_accept_task=faccept,F_formal_task=score,final_task=final)
        tasks.extend([teacher,official,merge,accepted,a3real,a3accept,train,predict,freal,faccept,score,final])
    write(ROOT/'resources/TASK_GRAPH_V1.json',dict(status='SUBMITTED_THREE_RANDOM_GROUP_FREE_FULL_WORKFLOWS',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),models=models,tasks=tasks,
        GPU_priority=1,CPU_priority=0,existing_inflight_tasks_untouched=True,no_fixed_node_binding=True,single_training_seed=20261027))
    print('B16_RANDOM_GROUP_FREE_HIGHEST_PRIORITY_SUBMITTED',len(models),len(tasks),flush=True)
if __name__=='__main__':main()
