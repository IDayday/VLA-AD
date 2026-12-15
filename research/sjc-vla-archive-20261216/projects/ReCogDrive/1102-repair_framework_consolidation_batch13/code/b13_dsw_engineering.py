"""DSW-only execution of explicitly migrated single-card engineering tasks."""
from b13_common import *
import argparse,socket,fcntl

BASE=ROOT/'stage10_single_expert_control_v1/dsw_execution_v1'
MIGRATIONS=[('b13_k1_CAL_DSW','b13_dsw132_k1_CAL_smoke'),
    ('b13_r130_k1_CAL_DSW_gate','b13_dsw132_k1_CAL_parity'),
    ('b13_k1_full_DSW','b13_dsw132_k1_full_smoke'),
    ('b13_r130_k1_full_DSW_gate','b13_dsw132_k1_full_parity'),
    ('b13_k1_A_DSW','b13_dsw132_k1_A_smoke')]


def pool_write(path,value):
    path=Path(path).resolve()
    assert path.parent.parent==POOL/'claims' and path.name in ['OWNER.json','STARTED.json'] or path.parent==POOL/'results'
    ident=path.parent.name if path.parent.parent==POOL/'claims' else path.stem
    assert ident in {i for _,i in MIGRATIONS}
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');os.link(tmp,path)
    finally:
        if tmp.exists():tmp.unlink()


def preflight(a):
    assert not socket.gethostname().startswith('dlc')
    environment('K1_DSW_single_card_preflight')
    import torch
    assert torch.cuda.device_count()==1
    free,total=torch.cuda.mem_get_info();assert free>32*(1<<30)
    x=torch.arange(16,device='cuda',dtype=torch.float32);assert float((x*x).sum())==1240
    atomic(BASE/'PREFLIGHT.json',dict(status='PASS_B13_DSW_SINGLE_CARD_PREFLIGHT',time=stamp(),hostname=socket.gethostname(),
        python=sys.executable,torch=torch.__version__,devices=1,device=torch.cuda.get_device_name(0),
        free_bytes=free,total_bytes=total,arithmetic=True,no_DLC_job_or_registry_change=True),True)


def migrate(a):
    check_code();host=socket.gethostname();pre=read(BASE/'PREFLIGHT.json');assert pre['hostname']==host and pre['status']=='PASS_B13_DSW_SINGLE_CARD_PREFLIGHT'
    holds=ROOT/'resources/ENGINEERING_REPLACEMENTS.json';before=read(holds);atomic(BASE/'BEFORE_ENGINEERING_HOLDS.json',before,True)
    tasks=[];rows=[]
    for old,new in MIGRATIONS:
        source=POOL/f'tasks/{old}.json';d=read(source)
        assert d['resources']['gpu_count']==1 and not (POOL/f'results/{old}.json').exists()
        claim=POOL/'claims'/old;claim.mkdir(parents=True,exist_ok=False)
        owner=dict(status='B13_SUPERSEDED_ENGINEERING_HOLD',time=stamp(),task=old,replacement=new,
            reason='User requires all single-card engineering on DSW, never an exclusive16-GPU DLC node')
        tmp=claim/('OWNER.'+uuid.uuid4().hex+'.tmp');tmp.write_text(json.dumps(owner,indent=2)+'\n');os.link(tmp,claim/'OWNER.json');tmp.unlink()
        d.update(id=new,kind='engineering',allowed_pods=[host],execution_location='DSW_SINGLE_CARD_ONLY',
            execution_host=host,migrated_unchanged_numeric_task=old,dsw_preflight=ref(BASE/'PREFLIGHT.json'))
        d.pop('required_node_admission',None)
        atomic(ROOT/f'resources/tasks/{new}.json',d,True);atomic(POOL/f'tasks/{new}.json',d,True)
        tasks.append(new);rows.append(dict(task=old,replacement=new,reason=owner['reason']))
    before['held_tasks']+=rows;atomic(holds,before)
    atomic(ROOT/'resources/submissions/r132_DSW_single_card.json',dict(time=stamp(),tasks=tasks,
        replacement_rows=rows,execution_host=host,DSW_only=True,same_numerical_scripts_and_dependencies=True),True)
    atomic(BASE/'MIGRATION.json',dict(status='FROZEN_B13_K1_SINGLE_CARD_TASKS_ON_DSW',time=stamp(),tasks=tasks,
        replacement_rows=rows,execution_host=host,preflight=ref(BASE/'PREFLIGHT.json'),
        existing_DLC_tasks_untouched=True,no_global_registry_or_control_change=True),True)
    print('DSW_SINGLE_CARD_MIGRATED',len(tasks),host,flush=True)


def ready(task):
    for item in task.get('requires',[]):
        p=Path(item['path'])
        if not p.exists() or read(p).get('status')!=item['status']:return False
    return True


def runner(a):
    assert not socket.gethostname().startswith('dlc')
    migration=read(BASE/'MIGRATION.json');assert migration['execution_host']==socket.gethostname()
    with (BASE/'runner.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous=None
        while True:
            remaining=[i for i in migration['tasks'] if not (POOL/f'results/{i}.json').exists()]
            failed=[i for i in migration['tasks'] if (POOL/f'results/{i}.json').exists() and read(POOL/f'results/{i}.json')['status']!='COMPLETE']
            assert not failed,failed
            if not remaining:
                atomic(BASE/'COMPLETE.json',dict(status='PASS_B13_K1_DSW_SINGLE_CARD_TASK_WAVE',time=stamp(),tasks=migration['tasks']),True)
                print('DSW_SINGLE_CARD_WAVE_COMPLETE',flush=True);return
            eligible=[read(POOL/f'tasks/{i}.json') for i in remaining if ready(read(POOL/f'tasks/{i}.json'))]
            if not eligible:
                atomic(BASE/'LIVE.json',dict(status='WAITING_DEPENDENCIES',time=stamp(),pid=os.getpid(),remaining=remaining))
                if previous!='WAITING_DEPENDENCIES':print('DSW_ENGINEERING_WAITING_DEPENDENCIES',flush=True)
                previous='WAITING_DEPENDENCIES';time.sleep(60);continue
            task=eligible[0];ident=task['id'];path=POOL/f'tasks/{ident}.json'
            assert task['allowed_pods']==[socket.gethostname()] and task['execution_location']=='DSW_SINGLE_CARD_ONLY'
            assert task['resources']['gpu_count']==1
            for file,digest in task['code_dependencies'].items():assert sha(file)==digest
            assert sha(task['script'])==task['script_sha256']
            claim=POOL/'claims'/ident;claim.mkdir(parents=True,exist_ok=False)
            owner=dict(time=stamp(),node='B13_DSW_SINGLE_CARD',job='DSW_LOCAL',pod=socket.gethostname(),resident_pid=os.getpid(),
                task_sha256=sha(path),execution_location='DSW_SINGLE_CARD_ONLY')
            pool_write(claim/'OWNER.json',owner)
            env=dict(os.environ,**task.get('environment',{}));env.update(CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1',
                RECOG_POOL_TASK=ident,RECOG_POOL_NODE='B13_DSW_SINGLE_CARD',RECOG_POOL_JOB='DSW_LOCAL',
                RECOG_POOL_POD=socket.gethostname(),RECOG_POOL_DEVICES='[0]',RECOG_POOL_DIRECTORY=str(POOL))
            for k in ['RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','GROUP_RANK','ROLE_RANK','ROLE_WORLD_SIZE','MASTER_ADDR','MASTER_PORT']:env.pop(k,None)
            command=[sys.executable,'-u','-B',task['script'],*task['arguments']];log=POOL/f'logs/{ident}.log'
            with log.open('x') as stream:
                child=subprocess.Popen(command,cwd=task['cwd'],env=env,stdout=stream,stderr=subprocess.STDOUT)
                pool_write(claim/'STARTED.json',dict(time=stamp(),pid=child.pid,args=command,owner=owner))
                print('DSW_ENGINEERING_STARTED',ident,flush=True)
                while child.poll() is None:
                    atomic(BASE/'LIVE.json',dict(status='COMPUTING',time=stamp(),pid=os.getpid(),task=ident,child_pid=child.pid,log=str(log)))
                    time.sleep(5)
            result=dict(status='COMPLETE' if child.returncode==0 else 'FAILED',time=stamp(),task=ident,returncode=child.returncode,
                owner=owner,task_sha256=sha(path),script_sha256=task['script_sha256'],log=str(log),execution_location='DSW_SINGLE_CARD_ONLY')
            pool_write(POOL/f'results/{ident}.json',result);print('DSW_ENGINEERING_RESULT',ident,result['status'],flush=True)
            assert child.returncode==0,(ident,child.returncode)
            previous=None


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['preflight','migrate','runner']);a=p.parse_args()
    try:globals()[a.action](a)
    except Exception as error:
        BASE.mkdir(parents=True,exist_ok=True)
        atomic(BASE/'EVENT.json',dict(status='B13_DSW_ENGINEERING_NEEDS_REVIEW',time=stamp(),action=a.action,
            error_type=type(error).__name__,detail=str(error)))
        raise
