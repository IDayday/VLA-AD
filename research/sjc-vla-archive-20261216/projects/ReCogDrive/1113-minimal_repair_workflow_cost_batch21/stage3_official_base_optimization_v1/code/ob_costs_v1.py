"""Stage-three actual allocations and same-node no-fill claim audit."""
from ob_common_v1 import *

def allocation(task):
    path=POOL/'tasks'/(task+'.json');spec=read(path)
    begin=POOL/'claims'/task/'STARTED.json';end=POOL/'results'/(task+'.json')
    if not begin.exists():return None
    assert end.exists(),('Wait for completed benchmark tasks',task)
    a,b=read(begin),read(end);start=datetime.datetime.fromisoformat(a['time']);finish=datetime.datetime.fromisoformat(b['time'])
    seconds=(finish-start).total_seconds();assert seconds>=0
    node=a['owner']['node'];guard=B21/'resources/no_fill_measurements_v1'/node/(task+'_COST.json')
    guarded=read(guard) if guard.exists() else None
    if b['status']=='COMPLETE':
        assert guarded and guarded['returncode']==0
        assert spec['exclusive'] and a['allocation']['exclusive']
    return dict(task=task,status=b['status'],start=a['time'],end=b['time'],node=node,
        wall_seconds=seconds,GPU_hours=seconds*spec['resources']['gpus']/3600,
        reserved_CPU_hours=seconds*spec['resources']['cpus']/3600,
        resources=spec['resources'],spec=ref(path),started=ref(begin),ended=ref(end),
        no_fill_guard=ref(guard) if guarded else None,exclusive=spec['exclusive'],
        measured_child_seconds=guarded['measured_child_wall_seconds'] if guarded else None,
        fill_quiescence_wait_seconds=guarded['fill_quiescence_wait_seconds'] if guarded else None)

def ledger():
    rows=[];pending=[]
    for path in sorted((POOL/'tasks').glob('b21_s3_infer_*.json')):
        d=read(path);assert d['group']==GROUP
        if (POOL/'results'/(path.stem+'.json')).exists():
            item=allocation(path.stem)
            if item:rows.append(item)
        else:pending.append(path.stem)
    current=os.getenv('COMPUTE_POOL_TASK')
    assert all(t==current for t in pending),('Scientific dependencies still pending',pending,current)
    # Read actual public fill claims, including claims predating this study.
    # No timestamp/m-time heuristic may hide a long-running earlier fill.
    fills=[]
    for folder in (POOL/'claims').glob('idlefill_*'):
        p=folder/'STARTED.json'
        if not p.exists():continue
        start=read(p);endfile=POOL/'results'/(folder.name+'.json')
        end=read(endfile) if endfile.exists() else None
        fills.append((folder.name,start,end,p,endfile))
    overlaps=[]
    for r in rows:
        if r['status']!='COMPLETE':continue
        a=datetime.datetime.fromisoformat(r['start']);b=datetime.datetime.fromisoformat(r['end'])
        for ident,start,end,p,q in fills:
            if start['owner']['node']!=r['node']:continue
            c=datetime.datetime.fromisoformat(start['time']);d=datetime.datetime.fromisoformat(end['time']) if end else datetime.datetime.max.replace(tzinfo=datetime.timezone.utc)
            if max(a,c)<min(b,d):overlaps.append(dict(measurement=r['task'],fill=ident,start=ref(p),end=ref(q) if end else None))
    assert not overlaps,overlaps
    done=dict(tasks=len(rows),GPU_hours=sum(v['GPU_hours'] for v in rows),
        reserved_CPU_hours=sum(v['reserved_CPU_hours'] for v in rows),task_wall_seconds_sum=sum(v['wall_seconds'] for v in rows))
    return dict(status='PASS_B21_S3_COMPLETED_POOL_ALLOCATION_AND_NO_FILL',time=stamp(),tasks=rows,totals=done,
        no_fill_public_claims_checked=len(fills),overlapping_fill_allocations=overlaps,
        all_successful_jobs_exclusive_and_wrapped=True,
        current_CPU_reporting_task_excluded_until_actual_finish=current,
        reservation_is_not_actual_CPU_busy_time_or_monetary_bill=True,
        DSW_engineering_time_not_fully_metered_not_claimed_zero=True,
        fill_never_counted_as_scientific_work=True,first_stage_costs_excluded=True)

def main():
 value=ledger();save(ROOT/'analysis/POOL_COSTS_V1.json',value)
 print('B21_S3_COST_AND_NO_FILL_ACCEPTED',value['totals'],flush=True)

if __name__=='__main__':main()
