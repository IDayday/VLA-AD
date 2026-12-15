"""Read completed public-task records for declared A/F training occupancy.

Allocated GPU-hours are accounting quantities, not measured GPU utilization.
Shared feedback, queue waits and historic unbound work are not estimated.
"""
from pathlib import Path
import datetime
from comprehensive_data_v1 import read,ref

POOL=Path('/mnt/workspace/compute-pool/pools/main')
WORKSPACE=Path('/mnt/workspace')

def seconds(value):
    return datetime.datetime.fromisoformat(value).timestamp()

def phase(argv):
    if '--steps' in argv and int(argv[argv.index('--steps')+1])>0:return None
    if '--scope' in argv and argv[argv.index('--scope')+1]!='formal':return None
    if any('real16' in value.lower() or value=='DSW' for value in argv):return None
    files=[Path(value).name for value in argv if value.endswith('.py')]
    if any(name=='train_job.py' or name.startswith('train_job_') for name in files):
        j=next(i for i,v in enumerate(argv) if Path(v).name=='train_job.py' or Path(v).name.startswith('train_job_'))
        return {'train':'A','predict':'A_prediction','score':'F'}.get(argv[j+1])
    if any(name.startswith('score_launch') for name in files):return 'F'
    if 's217_extra_launch_v1.py' in files:return 'F'
    if 'noise_matched_F_v1.py' in files and 'launch' in argv:return 'F'
    return None

def compute(data):
    config_models={};rows=[]
    for model in [data['main']]+data['models']:
        source=read(model['receipt']['path'])
        config=model.get('config') or source.get('config')
        if model['group']=='MAIN':config=data['baseline']['config']
        if not isinstance(config,dict) or 'path' not in config:continue
        cp=str(Path(config['path']).resolve())
        # Multiple labels can legitimately refer to one reused workflow. Keep
        # their identity but never infer another configuration's runtime.
        row=dict(label=model['label'],group=model['group'],config=config,tasks=[],
                 phases={key:None for key in ['A','A_prediction','F']})
        config_models.setdefault(cp,[]).append(row);rows.append(row)
    for path in sorted((POOL/'tasks').glob('*.json')):
        task=read(path);argv=[v.replace('{workspace}',str(WORKSPACE)) for v in task['argv']]
        if '--config' not in argv:continue
        cp=str(Path(argv[argv.index('--config')+1]).resolve())
        if cp not in config_models:continue
        kind=phase(argv)
        if not kind:continue
        result=POOL/'results'/(task['id']+'.json');started=POOL/'claims'/task['id']/'STARTED.json'
        if not result.exists() or not started.exists():continue
        done,begin=read(result),read(started)
        if done['status']!='COMPLETE' or done['returncode']!=0:continue
        duration=seconds(done['time'])-seconds(begin['time']);assert duration>=0
        gpus=done['allocation']['devices'];assert len(gpus)==16
        entry=dict(id=task['id'],phase=kind,wall_seconds=duration,allocated_GPUs=len(gpus),
                   allocated_GPU_hours=duration*len(gpus)/3600.,
                   task=ref(path),started=ref(started),result=ref(result))
        for row in config_models[cp]:row['tasks'].append(entry)
    for row in rows:
        for key in row['phases']:
            tasks=[task for task in row['tasks'] if task['phase']==key]
            if tasks:row['phases'][key]=dict(tasks=len(tasks),
                wall_seconds=sum(task['wall_seconds'] for task in tasks),
                allocated_GPU_hours=sum(task['allocated_GPU_hours'] for task in tasks))
    return dict(status='COMPLETE_READONLY_BOUND_PUBLIC_TRAINING_COST_ACCOUNTING',rows=rows,
        queues_and_experiments_unchanged=True,includes_completed_declared_tasks_only=True,
        allocated_GPU_hours_not_measured_GPU_utilization=True,
        excludes_shared_feedback_unbound_historical_work_queue_waits_and_failed_attempts=True,
        not_a_total_research_cost_or_all_method_data_generation_cost=True)
