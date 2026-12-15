"""Private event-driven DAG; shared facility dispatches all scientific work.

No node assignment, global queue changes, cloud release, or automatic new science.
"""
from cpt_common_v1 import *
import argparse, fcntl, subprocess

POOL=Path('/mnt/workspace/compute-pool/pools/main')
CLI='/mnt/workspace/compute-pool/bin/pool'
TRAIN_FILES=['cpt_common_v1.py','cpt_model_v1.py','cpt_train_v2.py','cpt_reward_v1.py','cpt_schedule_v1.py']
EVAL_FILES=['cpt_common_v1.py','cpt_model_v1.py','cpt_io_v1.py','cpt_evaluate_v1.py','cpt_eval_parallel_v1.py','cpt_eval_validated_dispatch_v1.py']


def submit(ident,script,args,gpus,cpus,memory,priority,after=(),requires=(),code=()):
    receipt=ROOT/'resources/submissions'/(ident+'.json')
    taskfile=POOL/'tasks'/(ident+'.json')
    if taskfile.exists():
        # A crash after facility submission but before our receipt is recoverable.
        existing=read(taskfile)
        assert existing['group']==GROUP and existing['id']==ident
        if not receipt.exists():
            save(receipt,dict(id=ident,recovered_existing_submission=True,task=ref(taskfile),time=stamp()))
        return ident
    assert not receipt.exists(),('Receipt but missing facility task',ident)
    cmd=[CLI,'submit','--id',ident,'--group',GROUP,'--gpus',str(gpus),'--cpus',str(cpus),
         '--mem-gb',str(memory),'--priority',str(priority),'--cwd',str(ROOT),'--stall-seconds','1200']
    for dependency in after:
        cmd+=['--after',dependency]
    for path,status in requires:
        cmd+=['--require-status',str(path)+'='+status]
    for file in code:
        cmd+=['--code',str(ROOT/'code'/file)]
    cmd+=['--env','PYTHONDONTWRITEBYTECODE=1','--','{python}','-u','-B',str(ROOT/'code'/script)]+list(map(str,args))
    result=subprocess.run(cmd,check=True,capture_output=True,text=True,timeout=90)
    save(receipt,dict(id=ident,time=stamp(),argv=cmd,task=ref(taskfile)))
    
    if os.environ.get('CPT_VERBOSE_SUBMISSION')=='1':
        print('CPT_SUBMITTED',ident,priority,flush=True)
    return ident


def train_id(exp,update):
    if exp=='S248' and update==1341 or exp=='S249' and update==335:
        return f'b16_cpt_{exp.lower()}_E01_train_v1'
    return f'b16_cpt_{exp.lower()}_u{update:08d}_train_v2'


def evaluation(exp,update,pop,source_task=None,priority=None):
    tag=f'b16_cpt_{exp.lower()}_u{update:08d}_{pop.lower()}'
    old=[tag+'_plans_v1',tag+'_score_v1',tag+'_merge_v1']
    migration=ROOT/'resources/train_first_schedule_v3/EVALUATION_TASK_ALIASES_V1.json'
    aliases=read(migration)['aliases'] if migration.exists() else {}
    # Preserve already running/completed old evaluation triples. New triples
    # have fresh IDs; the archived originals can never be resubmitted here.
    ids=[aliases[x] if x in aliases else x if (POOL/'tasks'/(x+'.json')).exists() else x+'_par3' for x in old]
    cpu_mapping=read(ROOT/'resources/visual_priority_schedule_v4/CPU_TASK_ALIASES_V1.json')['aliases']
    for j in [1,2]:
        ids[j]=cpu_mapping.get(ids[j],ids[j] if (POOL/'tasks'/(ids[j]+'.json')).exists() else ids[j]+'_vis4')
    offset=read(ROOT/'configs'/(exp+'.json'))['priority']
    args=['--experiment',exp,'--update',update,'--population',pop]
    kind=read(ROOT/'configs'/(exp+'.json'))['kind']
    gen=submit(ids[0],'cpt_eval_validated_dispatch_v1.py',args,16,80 if kind=='SFT' else 64,
               1024 if kind=='SFT' else 384,150+offset,
               after=[source_task] if source_task else [],
               requires=[(ROOT/'engineering/evaluation_parallel_true16_v1/COMPLETE.json',
                          'PASS_CPT_TRUE16_EVALUATION_CONCURRENCY_AND_STRICT_PARITY')],code=EVAL_FILES)
    metric=submit(ids[1],'cpt_evaluate_v1.py',['metric']+args+['--workers',48],0,48,96,151+offset,
                  after=[gen],code=EVAL_FILES)
    return submit(ids[2],'cpt_evaluate_v1.py',['merge']+args,0,16,64,152+offset,after=[metric],code=EVAL_FILES)


def plan_experiment(exp,extended=False):
    cfg=read(ROOT/'configs'/(exp+'.json'))
    U=cfg['updates_per_epoch']
    end=30 if extended else cfg['total_epochs']
    points=([335,670] if cfg['kind']=='GRPO' else [])+[U*epoch for epoch in range(1,end+1)]
    prior=f'b16_cpt_{exp.lower()}_gate16_accept_v1'
    for update in points:
        ident=train_id(exp,update)
        if not (POOL/'tasks'/(ident+'.json')).exists():
            submit(ident,'cpt_train_v2.py',['pool','--experiment',exp,'--scope','formal','--target-update',update],
                   16,64 if cfg['kind']=='SFT' else 80,512 if cfg['kind']=='SFT' else 256,cfg['priority'],
                   after=[prior],requires=[(ROOT/'acceptance'/(exp+'_GATE16_V1.json'),'PASS_CPT_TRUE16_NATIVE_TRAINING_AND_RECOVERY')],code=TRAIN_FILES)
        evaluation(exp,update,'TUNE',ident,priority=-10+cfg['priority'])
        prior=ident


def monitor():
    assert read(ROOT/'engineering/evaluation_parallel_true16_v1/COMPLETE.json')['status']=='PASS_CPT_TRUE16_EVALUATION_CONCURRENCY_AND_STRICT_PARITY'
    assert read(ROOT/'resources/train_first_schedule_v3/EVALUATION_TASK_ALIASES_V1.json')['status']=='WITHDREW_ONLY_UNCLAIMED_OWN_ROUTINE_EVALUATIONS_FOR_NEW_IDS'
    lock=(ROOT/'resources/controller.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for exp in ['S248','S249','S250','S251']:
        plan_experiment(exp)
    # E0 native GRPO deployment is measured, not presumed equal to IL.
    evaluation('S249',0,'TUNE',priority=-9)
    evaluation('S249',0,'TEST',priority=2)
    last={}
    while True:
        state={}
        for exp in ['S248','S249','S250','S251']:
            cfg=read(ROOT/'configs'/(exp+'.json'))
            run=ROOT/'runs'/exp/'formal'
            live=read(run/'LIVE.json') if (run/'LIVE.json').exists() else None
            evaluations=[]
            for update in ([335,670] if cfg['kind']=='GRPO' else [])+[1341*j for j in range(1,cfg['total_epochs']+1)]:
                p=ROOT/'evaluation'/exp/f'U{update:08d}'/'TUNE/COMPLETE.json'
                if p.exists():
                    d=read(p)
                    evaluations.append(dict(update=update,ePDMS=d['ePDMS'],source=ref(p)))
            state[exp]=dict(live=live,full_TUNE=evaluations)
        summary={e:dict(update=v['live']['completed'] if v['live'] else 0,TUNE=len(v['full_TUNE'])) for e,v in state.items()}
        if summary!=last:
            print(json.dumps(dict(event='CPT_STAGE_PROGRESS',time=stamp(),experiments=summary)),flush=True)
            last=summary
        save(ROOT/'resources/controller/LIVE.json',dict(status='MONITORING_CPT_NATIVE_LONG_COURSES',time=stamp(),pid=os.getpid(),experiments=state),replace=True)
        if (ROOT/'acceptance/ALL_FOUR_REQUIRED_EXPERIMENTS_COMPLETE_V1.json').exists():
            return
        time.sleep(60)


if __name__=='__main__':
    monitor()
