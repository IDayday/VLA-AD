"""Read own public task start/exit receipts; never claim measured utilization."""
from vp_common_v2 import *
def main():
    pool=Path('/mnt/workspace/compute-pool/pools/main');rows=[]
    ids={p.stem for p in (ROOT/'resources/submissions').glob('*.json')}
    for entry in read(ROOT/'resources/FIRST_REAL16_TASKS_V1.json'):ids.update([entry['task'],entry['accept_task']])
    for ident in sorted(ids):
        start=pool/'claims'/ident/'STARTED.json';end=pool/'results'/(ident+'.json')
        if not start.exists() or not end.exists():continue
        a,b=read(start),read(end);assert a['task']==b['task']==ident
        spec=read(pool/'tasks'/(ident+'.json'));assert spec['group']==GROUP
        seconds=(datetime.datetime.fromisoformat(b['time'])-datetime.datetime.fromisoformat(a['time'])).total_seconds();assert seconds>=0
        argv=spec['argv'];args=argv;exp=args[args.index('--experiment')+1] if '--experiment' in args else None
        name=next((Path(x).name for x in argv if Path(x).name.startswith('vp_') and x.endswith('.py')),'other')
        if b['status']!='COMPLETE':category='failed_engineering_attempt'
        elif name.startswith('vp_train') and '--scope' not in args:category='formal_parameter_training'
        elif name.startswith('vp_evaluate') and '--case-limit' not in args:category='ordinary_policy_evaluation'
        elif 'frozen_prefix' in ident:category='reusable_frozen_input_cache'
        elif 'minifit' in ident:category='TRAIN_only_fit_diagnosis'
        else:category='engineering_gates_or_analysis'
        resources=spec['resources'];rows.append(dict(task=ident,experiment=exp,category=category,status=b['status'],node=b.get('node'),
            seconds=seconds,allocated_GPUs=resources['gpus'],reserved_CPUs=resources['cpus'],GPU_hours=seconds*resources['gpus']/3600,
            CPU_hours=seconds*resources['cpus']/3600,script=name,task_spec=ref(pool/'tasks'/(ident+'.json')),start=ref(start),exit=ref(end)))
    totals={}
    for row in rows:
        d=totals.setdefault(row['category'],dict(tasks=0,GPU_hours=0.,CPU_hours=0.));d['tasks']+=1;d['GPU_hours']+=row['GPU_hours'];d['CPU_hours']+=row['CPU_hours']
    save(ROOT/'analysis/VLM_PUBLIC_COST_LEDGER_V1.json',dict(status='PASS_VLM_PUBLIC_RESOURCE_TIME_LEDGER',rows=rows,totals=totals,
        allocated_resource_time_is_not_compute_utilization=True,overlapping_tasks_not_added_as_completion_latency=True,
        DSW_debug_and_historical_teacher_assets_not_included=True,time=stamp()))
if __name__=='__main__':main()
