"""Append this scope's immutable task graph to public main; no pool control."""
from vp_common_v2 import *
import subprocess
CODE=Path(__file__).resolve().parent
def submit(ident,script,args,gpus=0,cpus=8,mem=16,after=(),requirements=(),priority=100):
    assert ident.startswith('b16_vlm_') or ident.startswith('b16_s2')
    old=Path('/mnt/workspace/compute-pool/pools/main/tasks')/(ident+'.json')
    if old.exists():return ident
    cmd=['/mnt/workspace/compute-pool/bin/pool','submit','--id',ident,'--group',GROUP,'--gpus',str(gpus),'--cpus',str(cpus),'--mem-gb',str(mem),'--priority',str(priority),'--stall-seconds','1800','--env','PYTHONDONTWRITEBYTECODE=1']
    for dep in after:cmd+=['--after',dep]
    for path,status in requirements:cmd+=['--require-status',str(path)+'='+status]
    for p in CODE.glob('*.py'):cmd+=['--code',str(p)]
    # Imported project-side copies are also pinned; adding a new version is allowed,
    # mutating an existing imported version after submission is not.
    for p in (ROOT/'code').glob('*.py'):cmd+=['--code',str(p)]
    cmd+=['--','{python}','-u','-B',str(CODE/script),*map(str,args)]
    result=subprocess.run(cmd,capture_output=True,text=True)
    if result.returncode:raise RuntimeError((ident,result.stdout[-1500:],result.stderr[-1500:]))
    save(ROOT/'resources/submissions'/(ident+'.json'),dict(id=ident,time=stamp(),script=ref(CODE/script),arguments=list(map(str,args)),after=list(after),requirements=[list(map(str,x)) for x in requirements],gpus=gpus,cpus=cpus,mem=mem,priority=priority,code_folder=str(CODE)))
    return ident
def evaluation(exp,segment,population,source,training_scope='formal',scope='formal',case_limit=0,priority=100):
    base=f'b16_vlm_{exp.lower()}_s{segment:02d}_{population.lower()}'+('' if scope=='formal' else '_'+scope)
    args=['--experiment',exp,'--segment',segment,'--population',population,'--training-scope',training_scope,'--scope',scope]
    if case_limit:args+=['--case-limit',case_limit]
    gpu=submit(base+'_plans_v1','vp_evaluate_v2.py',['gpu_pool',*args],16,80,512,after=[source],priority=priority)
    if scope!='formal':return [gpu]
    metric=submit(base+'_metric_v1','vp_evaluate_v2.py',['metric',*args,'--workers','80'],0,88,192,after=[gpu],priority=priority)
    merge=submit(base+'_merge_v1','vp_evaluate_v2.py',['merge',*args],0,8,48,after=[metric],priority=priority)
    return [gpu,metric,merge]
def segment(exp,number,gate,gate_status='PASS_VLM_ACTUAL16_ENGINEERING',after=()):
    cfg=read(ROOT/'configs'/f'{exp}.json');needs=[(gate,gate_status),(ROOT/'acceptance/S226_REAL16_V2.json','PASS_VLM_ACTUAL16_ENGINEERING')]
    if cfg['kind']=='HT':needs.append((ROOT/'acceptance/HT_CALIBRATION_V1.json','PASS_TRAIN_ONLY_HT_GRADIENT_CALIBRATION'))
    train=submit(f'b16_vlm_{exp.lower()}_train_s{number:02d}_v1','vp_train_v3.py',['pool','--experiment',exp,'--segment',number],16,64,512,after=after,requirements=needs)
    stages=evaluation(exp,number,'TUNE',train)
    review=submit(f'b16_vlm_{exp.lower()}_review_s{number:02d}_v1','vp_review_v2.py',['--experiment',exp,'--segment',number],0,4,8,after=[stages[-1]])
    return dict(train=train,evaluation=stages,review=review)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--experiment',required=True);p.add_argument('--segment',type=int,default=0);p.add_argument('--gate',required=True);a=p.parse_args()
    print(segment(a.experiment,a.segment,Path(a.gate)),flush=True)
