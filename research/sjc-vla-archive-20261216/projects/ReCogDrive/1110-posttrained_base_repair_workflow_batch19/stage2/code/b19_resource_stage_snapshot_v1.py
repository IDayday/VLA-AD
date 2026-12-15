"""B19 science can close while shared replacements continue new B16 science.

Honest timestamped resource snapshot; never relabel running instances as released.
"""
from b19_common import *
from b19_allocation_record_v1 import allocation_record, POOL, parse


def main():
    folder=ROOT/'analysis/resource_stage_snapshot_v1'
    folder.mkdir(parents=True,exist_ok=False)
    old=read(ROOT/'resources/utilization_watch/FINAL_LIFETIME_UTILIZATION_V3.json')
    releases=read(ROOT/'acceptance/RESOURCE_RELEASE_V3.json')
    final=read(old['measurement']['path'])
    latest_path=ROOT/'resources/replacement_nodes_v1/utilization_watch/LIFETIME_LATEST_V1.json'
    latest=read(latest_path)
    save(folder/'REPLACEMENTS_AT_REPORT_TIME.json',latest)
    rows=[]
    for row in final['rows']:
        state=next(r for r in releases['states'] if r['JobId']==row['job'])
        assert state['Status'] in {'Stopped','Failed','Succeeded','Cancelled','Canceled','Deleted'}
        records=ROOT/'resources/resource_release_v2'/row['job']
        active=(records/'STOP_RESPONSE.json').exists() or (records/'STOP_RESPONSE_UNKNOWN.json').exists()
        if active:
            assert row['utilization']['util_low']>=75
        rows.append(dict(**row,group='original_six',active_stop=active,terminal=True,
                         ending='主动释放' if active else '自然／外部终止',actual_individual75_met=row['utilization']['util_low']>=75))
    assert len(rows)==6
    for row in latest['rows']:
        assert row['cloud_status']=='Running'
        rows.append(dict(**row,group='replacement_two',active_stop=False,terminal=False,ending='继续执行新授权第16批；阶段快照',
                         actual_individual75_met=row['utilization']['util_low']>=75))
    assert len(rows)==8
    save(ROOT/'acceptance/RESOURCE_STAGE_SNAPSHOT_V1.json',dict(status='PASS_B19_RESOURCE_SNAPSHOT_WITH_SHARED_NODES_CONTINUING_B16',time=stamp(),rows=rows,
         natural_or_external_under75_jobs=[r['job'] for r in rows if r['terminal'] and not r['actual_individual75_met']],
         active_shared_nodes_not_released=[r['job'] for r in rows if not r['terminal']],
         every_active_stop_has_final_individual_mean_at_least75=True,
         resources_released=False,B19_science_completion_separate_from_shared_resource_release=True,
         old_final=ref(ROOT/'resources/utilization_watch/FINAL_LIFETIME_UTILIZATION_V3.json'),
         replacements_snapshot=ref(folder/'REPLACEMENTS_AT_REPORT_TIME.json'),
         continuing_dependency=ref(ROOT/'resources/ADDITIONAL_RELEASE_DEPENDENCY_batch16_s248_s251_v1.json')))
    complete,unallocated,running=[],[],[]
    now=datetime.datetime.now(datetime.timezone.utc)
    for path in sorted((ROOT/'auxiliary_gpu_fill_v1/submissions').glob('*.json')):
        ident=read(path)['id']
        started=POOL/'claims'/ident/'STARTED.json'
        outcome=POOL/'results'/(ident+'.json')
        if not started.exists():
            unallocated.append(ident)
        elif outcome.exists():
            row=allocation_record(ident)
            complete.append(dict(row,allocated_GPU_hours=row['GPU_hours'],scientific_training=False))
        else:
            a=read(started)
            spec=read(POOL/'tasks'/(ident+'.json'))
            seconds=(now-parse(a['time'])).total_seconds()
            running.append(dict(task=ident,allocated_GPU_hours=seconds*spec['resources']['gpus']/3600,
                                snapshot_only=True,job=a['owner']['instance_id']))
    save(ROOT/'analysis/NONRESEARCH_AUXILIARY_COSTS_SNAPSHOT_V4.json',dict(status='PASS_NONRESEARCH_COSTS_TIMESTAMPED_NOT_FINAL',time=now.isoformat(),
         rows=complete,ongoing_rows=running,allocated_GPU_hours=sum(r['allocated_GPU_hours'] for r in complete+running),
         unallocated_queued_tasks=unallocated,excluded_from_every_scientific_recipe=True,
         queued_tasks_not_charged=True,not_a_final_resource_bill=True))
    print('B19_SHARED_RESOURCE_STAGE_SNAPSHOT_PASS',len(complete),len(running),flush=True)


if __name__=='__main__':
    main()
