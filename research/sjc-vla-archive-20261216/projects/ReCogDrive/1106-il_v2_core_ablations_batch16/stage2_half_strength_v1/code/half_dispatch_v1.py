"""Matched half-strength end-to-end DAG, with no node pinning or preemption."""
from half_common_v1 import *
import subprocess

GROUP='b16_s225_half_strength_v1'

def submit(ident,gpus,cpus,mem,priority,parents,argv,codes=(),required=()):
    target=ROOT/'resources/submitted'/(ident+'.json')
    if target.exists():return read(target)['id']
    cmd=['/mnt/workspace/compute-pool/bin/pool','submit','--id',ident,'--group',GROUP,
         '--gpus',str(gpus),'--cpus',str(cpus),'--mem-gb',str(mem),'--priority',str(priority),
         '--cwd',str(W),'--stall-seconds','1800']
    for parent in parents:cmd+=['--after',parent]
    for path in codes:cmd+=['--code',str(path)]
    for path,status in required:cmd+=['--require-status',str(path)+'='+status]
    result=subprocess.run(cmd+['--']+list(map(str,argv)),capture_output=True,text=True,check=True)
    save(target,json.loads(result.stdout));return ident


def main():
    proof=read(ROOT/'resources/PREPARATION_V1.json')
    dsw=read(ROOT/'acceptance/DSW_FEEDBACK_V1.json');assert dsw['status']=='PASS_S225_HALF_STRENGTH_DSW_ACTUAL_FEEDBACK'
    library=Path(proof['library']['path']);cp=Path(proof['config']['path']);lib=read(library);cfg=read(cp)
    assert cfg['lambda_fixed']==lib['dose']==.5 and cfg['seed']==20261027 and cfg['K']==32
    assert ref(library)==proof['library'] and ref(cp)==proof['config'] and ref(lib['artifact']['path'])==lib['artifact']
    folder=B16/'feedback/S2'/lib['variant'];prefix='b16_s225_L05';tasks=[]
    feedback_codes=[B16/'frozen/feedback_v1'/f for f in ['b16_feedback_worker.py','b16_feedback_merge.py','b16_cross_kv.py']]
    common_codes=[B16/'resources/TRAIN_BUILD.json',ROOT/'resources/PREPARATION_V1.json',library,cp]
    codes=common_codes+[B16/'code/score_ddp.py']
    real=submit(prefix+'_real16_v1',16,160,512,130,[],
        ['{python}','-u','-B',B16/'code/feedback_job.py','pool','--library',library,'--scope','real16'],
        feedback_codes+common_codes,[(ROOT/'acceptance/DSW_FEEDBACK_V1.json','PASS_S225_HALF_STRENGTH_DSW_ACTUAL_FEEDBACK')])
    gate=submit(prefix+'_real16_accept_v1',0,8,48,120,[real],
        ['{python}','-u','-B',S/'code/static_workflow_dispatch_v1.py','real16_accept','--library',library],common_codes)
    tasks += [real,gate];shards=[]
    for shard in range(16):
        ident=submit(prefix+f'_feedback_p{shard:02d}_v1',16,160,512,140,[gate],
            ['{python}','-u','-B',B16/'code/feedback_job.py','pool','--library',library,'--pool',shard,'--world',1024],
            feedback_codes+common_codes,[(folder/'K32/REAL16_ACCEPTANCE_V1.json','PASS_B16_S2_STATIC_G_REAL16')])
        shards.append(ident)
    tasks+=shards
    teacher=submit(prefix+'_teacher_v1',0,16,48,130,shards,
        ['{python}','-u','-B',B16/'code/prepare_teacher.py','--library',library],common_codes)
    policy=submit(prefix+'_official_policy_gate_v1',0,8,48,130,shards,
        ['{python}','-u','-B',B16/'code/check_actual_policy_gate.py','--library',library],feedback_codes+common_codes)
    merge=submit(prefix+'_merge_v1',0,32,128,135,[policy],
        ['{python}','-u','-B',B16/'code/feedback_job.py','merge','--library',library],feedback_codes+common_codes)
    accepted=submit(prefix+'_source_accept_v1',0,8,48,130,[teacher,merge],
        ['{python}','-u','-B',B16/'code/accept_library.py','--library',library],common_codes)
    train=submit(prefix+'_A3_train_v1',16,96,384,130,[teacher],
        ['{python}','-u','-B',B16/'code/train_job.py','train','--config',cp],codes)
    predict=submit(prefix+'_A3_predict_v1',16,96,384,135,[train],
        ['{python}','-u','-B',B16/'code/train_job.py','predict','--config',cp],codes)
    score=submit(prefix+'_F_train_evaluate_v1',16,96,384,130,[predict,accepted],
        ['{python}','-u','-B',B16/'code/score_launch_v2.py','--config',cp],codes)
    final=submit(prefix+'_independent_accept_v1',0,8,48,125,[score],
        ['{python}','-u','-B',ROOT/'code/half_accept_v1.py','--config',cp],codes)
    tasks += [teacher,policy,merge,accepted,train,predict,score,final]
    save(ROOT/'resources/TASK_GRAPH_V1.json',dict(status='SUBMITTED_S225_HALF_STRENGTH_FULL_WORKFLOW',group=GROUP,
        library=ref(library),config=ref(cp),tasks=tasks,formal_feedback_world=1024,feedback_shards=16,
        TRAIN=85813,TUNE=17475,TEST=12146,noises=5,one_training_seed=20261027,
        same_A3_F_initialization_and_budget_as_frozen_main=True,main_unchanged=True,
        original_six_dynamic_pool_only=True,no_single_card_DLC_task=True,no_inflight_task_changed=True))
    print('S225_HALF_STRENGTH_FULL_DAG_SUBMITTED',len(tasks),flush=True)

if __name__=='__main__':main()
