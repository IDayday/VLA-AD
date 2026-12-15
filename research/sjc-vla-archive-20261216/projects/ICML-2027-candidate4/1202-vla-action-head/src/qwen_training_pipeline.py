"""Use idle lanes for independent static objectives while preserving each seed's exact warm-start dependency."""
import argparse
from collections import deque,defaultdict
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from score_pack import digest
from train_direct import dump

STAGES={'warm':('warm','warm'),'comparison':('grid','grid'),'scratch':('scratch','scratch')}

def layout(smoke):
    result={}
    tag='pipegate_' if smoke else ''
    for stage,(suffix,folder) in STAGES.items():
        config=Path('config')/('qwen-pipelinegate-'+stage+'.json' if smoke else 'qwen-backbone-'+suffix+'.json')
        root=Path('runtime')/('qwen_backbone_'+tag+folder);root.mkdir(exist_ok=True);(root/'logs').mkdir(exist_ok=True)
        cfg=json.loads(config.read_text());assert cfg['common']['stage']==stage and cfg['common']['init'] is None
        for trial in cfg['trials']:
            spec=cfg['common']|trial
            dep=Path(spec['init']).parent.name if spec.get('init') else None
            name=(stage,spec['name']);result[name]=dict(name=name,config=config,root=root,spec=spec,dependency=('warm',dep) if dep else None)
    return result

def verify(job):
    out=job['root']/job['name'][1]
    receipt=json.loads((out/'complete.json').read_text())
    if (receipt['recipe']!=job['spec'] or receipt['recipe_sha256']!=digest(job['config']) or
        receipt['checkpoint_sha256']!=digest(out/'weights.pt') or receipt['predictions_sha256']!=digest(out/'TUNE-plans.json')):
        raise ValueError('Source or trained outputs differ for '+str(job['name']))
    return receipt

def worker(job,device):
    if (job['root']/job['name'][1]/'complete.json').exists():verify(job);return
    out=job['root']/job['name'][1]
    if out.exists():out.rename(out.with_name(out.name+'.incomplete-'+str(time.time_ns())))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    log=job['root']/'logs'/(job['name'][1]+'.log')
    if log.exists():log.rename(log.with_suffix('.previous-'+str(time.time_ns())+'.log'))
    with log.open('x') as fp:
        subprocess.run([sys.executable,'-u','-B','src/qwen_backbone_train.py','--recipe',str(job['config']),'--trial',job['name'][1],'--out',str(out)],env=env,stdout=fp,stderr=subprocess.STDOUT,check=True)
    verify(job)

def execute(smoke):
    mask=os.environ.get('CUDA_VISIBLE_DEVICES','')
    devices=mask.split(',') if mask else list(map(str,range(16)))
    if len(devices)!=16 or len(set(devices))!=16:raise ValueError('A full 16-device allocation is needed')
    jobs=layout(smoke);pending=set(jobs);done={};running={};spare=deque(devices);history={};start=time.monotonic()
    with ThreadPoolExecutor(16) as executor:
        while pending or running:
            ready=sorted((n for n in pending if jobs[n]['dependency'] in (None,*done)),key=lambda n:({'warm':0,'comparison':1,'scratch':2}[n[0]],n[1]))
            for n in ready:
                if not spare:break
                gpu=spare.popleft();future=executor.submit(worker,jobs[n],gpu);running[future]=(n,gpu);pending.remove(n)
                history['/'.join(n)]=dict(device=gpu,start=time.monotonic()-start)
            if not running:raise ValueError(f'Unmet warm-start dependencies {pending}')
            finished,_=wait(running,return_when=FIRST_COMPLETED)
            for future in finished:
                n,gpu=running.pop(future);future.result();done[n]=True;spare.append(gpu);history['/'.join(n)]['end']=time.monotonic()-start
                print('Complete',n,gpu,flush=True)
    for stage in STAGES:
        family=[v for k,v in jobs.items() if k[0]==stage];groups=defaultdict(list)
        for job in family:
            rec=verify(job);sig=(rec['first_exposure_sha256'],rec['full_exposure_sha256'],rec['initial_sha256'],rec['scene_exposures'])
            groups[job['spec']['seed']].append(sig)
        if any(len(set(group))!=1 for group in groups.values()):raise ValueError('Unequal sampling, initialization, or scene exposures')
        root=family[0]['root'];dump(root/'matched-exposure.json',dict(status='complete',stage=stage,signatures={str(k):v[0] for k,v in groups.items()}))
        dump(root/'receipt.json',dict(devices=devices,failures=[],completed=[v['name'][1] for v in family],grid=str(family[0]['config'])))
    if smoke:
        diffs={}
        for tag,name in [('warm','reversal-s1'),('grid','rank-levels-s1'),('scratch','levels-w192-s1')]:
            origin={'warm':'warm','grid':'compare','scratch':'scratch'}[tag]
            roots=[Path('runtime/qwen_backbone_pipegate_'+tag),Path('runtime/qwen_backbone_dsw_'+origin+'_v2')]
            readings=[json.loads((r/name/'TUNE-plans.json').read_text()) for r in roots];assert readings[0].keys()==readings[1].keys()
            a,b=[np.array([v[t] for t in sorted(v)]) for v in readings]
            xy=np.linalg.norm(a[:,:,:2]-b[:,:,:2],axis=-1)
            if xy.max()>.05 or np.sqrt((xy**2).mean())>.01:raise ValueError(f'Cross-device discrepancy for Qwen {tag}')
            diffs[tag]=dict(scenes=len(a),max_xy_m=float(xy.max()),rms_xy_m=float(np.sqrt((xy**2).mean())))
        if set(x['device'] for x in history.values())!=set(devices):raise ValueError('An allocated device did not process a true training task')
        dump(Path('records/qwen-training-16-gate.json'),dict(matched=diffs,jobs=history,total_s=time.monotonic()-start))
    else:dump(Path('records/qwen-full-training-resources.json'),dict(jobs=history,devices=devices,elapsed_s=time.monotonic()-start))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');a=p.parse_args()
    lock=Path('runtime/qwen_backbone_pipeline_gate.lock' if a.smoke else 'runtime/qwen_backbone_pipeline_formal.lock')
    with lock.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);execute(a.smoke)
