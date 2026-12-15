"""User-defined cumulative average window; no instantaneous utilization floor.

Use the public metric collector only for the six authorized jobs. The old
lifetime and rolling measurements remain separate. No mail or queue changes.
"""
from b19_common import *
import math
sys.path.insert(0,'/mnt/workspace/dlc-gpu-report')
from gpu_report.client import Client
from gpu_report.collect import sanitize_job,fetch_metric,prepare
from gpu_report.model import integrate,utilization,timestamp


def once(final=False):
    window=read(ROOT/'resources/GPU_UTILIZATION_TARGET_WINDOW_V3.json')
    begin=window['start_epoch']
    release=ROOT/'acceptance/RESOURCE_RELEASE_V1.json'
    if final:
        assert release.exists()
        end=timestamp(read(release)['time'])
        if time.time()-end<180:return False
    else:end=math.floor((time.time()-180)/60)*60
    if end-begin<120:return False
    ids=[x['job'] for x in read(ROOT/'resources/NODE_AUTHORIZATION_V1.json')['nodes']]
    assert len(ids)==len(set(ids))==6
    out=ROOT/'analysis/gpu_utilization_target_window'/datetime.datetime.fromtimestamp(end,datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')
    out.mkdir(parents=True,exist_ok=False);(out/'metrics').mkdir()
    client=Client('cn-wulanchabu');jobs=[];rows=[]
    for ident in ids:
        value=client.request('pai-dlc','GetJob',job_id=ident)
        job=sanitize_job(value.get('Job',value));assert job['JobId']==ident;jobs.append(job)
    quotas={x['ResourceId'] for x in jobs};assert len(quotas)==1
    items,unresolved=prepare(jobs,next(iter(quotas)),begin,end)
    assert {x['job']['JobId'] for x in items}==set(ids),(len(items),unresolved)
    for item in items:
        assert item['gpu_count']==16
        points=fetch_metric(client,item,out,'cn-wulanchabu')
        total=integrate(item['segments'],16,points)
        t=total[0] if isinstance(total,tuple) else total
        rows.append(dict(job=item['job']['JobId'],totals=dict(t),utilization=utilization(t),minute_points=len(points)))
    combined={k:sum(x['totals'][k] for x in rows) for k in rows[0]['totals']}
    u=utilization(combined)
    summary=dict(status='PASS_USER_DEFINED_OCCUPIED_CARD_TIME_AVERAGE_MEASUREMENT',time=stamp(),start=begin,end=end,
        definition=ref(ROOT/'resources/GPU_UTILIZATION_TARGET_WINDOW_V3.json'),rows=rows,totals=combined,utilization=u,
        metric='JOB_GPU_ACCELERATOR_DUTTY_UTIL',period_seconds=60,instantaneous_floor_applied=False,
        target_average_percent=80,minimum_acceptable_average_percent=75,
        mean_lower_bound_meets_target=u['util_low']>=80,mean_lower_bound_meets_minimum=u['util_low']>=75,
        prior_lifecycle_excluded=True,queue_and_released_time_excluded=True,weighting='occupied GPU-seconds',
        fill_if_any_is_platform_duty_not_useful_scientific_training=True,final=final)
    save(out/'SUMMARY.json',summary)
    save(ROOT/'resources/utilization_watch/TARGET_WINDOW_LATEST.json',summary,replace=True)
    print(json.dumps(dict(kind='B19_OWN_GPU_UTILIZATION',window='user_start_to_current_or_release_cumulative',
        summary=str(out/'SUMMARY.json'),result=u,meets_average_minimum75=summary['mean_lower_bound_meets_minimum'],
        meets_average_target80=summary['mean_lower_bound_meets_target'],final=final)),flush=True)
    if final:
        save(ROOT/'resources/utilization_watch/FINAL_TARGET_WINDOW_V1.json',dict(
            status='PASS_USER_TARGET_WINDOW_FINAL_AVERAGE_COMPUTE_UTILIZATION',measurement=ref(out/'SUMMARY.json'),
            measured_average_bounds=u,actual_goal_met=summary['mean_lower_bound_meets_target'],
            actual_minimum_met=summary['mean_lower_bound_meets_minimum'],time=stamp(),no_metric_relabeling=True))
    return True


def main():
    next_query=0
    while True:
        released=(ROOT/'acceptance/RESOURCE_RELEASE_V1.json').exists()
        if time.time()>=next_query or released:
            try:
                if once(final=released):
                    if released:return
                    next_query=time.time()+1800
            except Exception as error:
                print(json.dumps(dict(kind='B19_UTILIZATION_MONITOR_ATTENTION',error=type(error).__name__,
                    message=str(error)[:400],time=stamp())),flush=True)
                next_query=time.time()+1800
        save(ROOT/'resources/utilization_watch/LIVE.json',dict(status='ACTIVE_USER_WINDOW_AVERAGE_UTILIZATION_WATCH',
            pid=os.getpid(),time=stamp(),no_instantaneous_floor=True),replace=True)
        time.sleep(60)


if __name__=='__main__':main()
