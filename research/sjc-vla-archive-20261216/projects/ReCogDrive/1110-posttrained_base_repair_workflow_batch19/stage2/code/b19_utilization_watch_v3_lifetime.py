"""Full occupied-lifecycle means for the user's final >=75% release policy."""
from b19_common import *
import math
sys.path.insert(0,'/mnt/workspace/dlc-gpu-report')
from gpu_report.client import Client
from gpu_report.collect import sanitize_job,fetch_metric,prepare
from gpu_report.model import integrate,utilization,timestamp


def once(final=False):
    policy=read(ROOT/'resources/LIFETIME75_IDLE_FILL_RELEASE_POLICY_V4.json')
    stopped=ROOT/'acceptance/RESOURCE_CLOUD_STOPPED_V2.json'
    if final:
        end=timestamp(read(stopped)['time'])
        if time.time()-end<180:return False
    else:end=math.floor((time.time()-180)/60)*60
    ids=[r['job'] for r in read(ROOT/'resources/NODE_AUTHORIZATION_V1.json')['nodes']]
    client=Client('cn-wulanchabu');jobs=[]
    for ident in ids:
        raw=client.request('pai-dlc','GetJob',job_id=ident);job=sanitize_job(raw.get('Job',raw))
        assert job['JobId']==ident;jobs.append(job)
    begin=min(timestamp(x['GmtCreateTime']) for x in jobs)
    out=ROOT/'analysis/gpu_utilization_lifetime_v3'/datetime.datetime.fromtimestamp(end,datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')
    out.mkdir(parents=True,exist_ok=False);(out/'metrics').mkdir()
    quotas={x['ResourceId'] for x in jobs};assert len(quotas)==1
    items,unresolved=prepare(jobs,next(iter(quotas)),begin,end)
    assert {x['job']['JobId'] for x in items}==set(ids),(len(items),unresolved)
    rows=[]
    for item in items:
        assert item['gpu_count']==16
        points=fetch_metric(client,item,out,'cn-wulanchabu');v=integrate(item['segments'],16,points)
        totals=v[0] if isinstance(v,tuple) else v;u=utilization(totals)
        rows.append(dict(job=item['job']['JobId'],cloud_status=item['job']['Status'],totals=dict(totals),utilization=u,
            occupied_start=min(x['start'] for x in item['segments']),occupied_end=max(x['end'] for x in item['segments']),
            minute_points=len(points),ready_for_release_mean_guard=u['has_monitor_data'] and u['coverage']>=99 and u['util_low']>=policy['operational_release_guard_percent']))
    totals={k:sum(x['totals'][k] for x in rows) for k in rows[0]['totals']};u=utilization(totals)
    summary=dict(status='PASS_AUTHORIZED_SIX_FULL_OCCUPIED_LIFECYCLE_AVERAGES',time=stamp(),start=begin,end=end,
        rows=rows,totals=totals,utilization=u,policy=ref(ROOT/'resources/LIFETIME75_IDLE_FILL_RELEASE_POLICY_V4.json'),
        metric='JOB_GPU_ACCELERATOR_DUTTY_UTIL',minute_timestamp_is_right_endpoint=True,
        denominator='actual occupied GPU-seconds including preparation and retained resource time; queue and released time excluded',
        release_minimum_mean_percent=75,operational_release_guard_percent=policy['operational_release_guard_percent'],
        no_instantaneous_floor=True,previous_4_35_window_not_used_as_release_basis=True,final=final,
        filler_is_not_scientific_training=True)
    save(out/'SUMMARY.json',summary);save(ROOT/'resources/utilization_watch/LIFETIME_LATEST_V3.json',summary,replace=True)
    print(json.dumps(dict(kind='B19_OWN_GPU_UTILIZATION',window='full_job_occupied_lifecycle_release75',summary=str(out/'SUMMARY.json'),
        result=u,per_job=[dict(job=x['job'],mean=x['utilization']['util_low'],ready=x['ready_for_release_mean_guard']) for x in rows],final=final)),flush=True)
    if final:
        save(ROOT/'resources/utilization_watch/FINAL_LIFETIME_UTILIZATION_V3.json',dict(status='PASS_FINAL_FULL_LIFECYCLE_MEAN_MEASUREMENT',
            time=stamp(),measurement=ref(out/'SUMMARY.json'),rows=rows,utilization=u,
            all_actual_node_mean_lower_bounds_at_least75=all(x['utilization']['util_low']>=75 for x in rows),
            no_metric_relabeling=True))
    return True


def main():
    next_query=0
    while True:
        closed=(ROOT/'acceptance/SCIENCE_TASKS_CLOSED_FOR_RELEASE_V2.json').exists()
        final=(ROOT/'acceptance/RESOURCE_CLOUD_STOPPED_V2.json').exists()
        if time.time()>=next_query or final:
            try:
                if once(final):
                    if final:return
                    next_query=time.time()+(300 if closed else 1800)
            except Exception as error:
                print(json.dumps(dict(kind='B19_UTILIZATION_MONITOR_ATTENTION',error=type(error).__name__,message=str(error)[:400],time=stamp())),flush=True)
                next_query=time.time()+300
        if closed:next_query=min(next_query,time.time()+300)
        save(ROOT/'resources/utilization_watch/LIVE.json',dict(status='ACTIVE_FULL_LIFECYCLE_RELEASE75_AVERAGE_MONITOR',
            pid=os.getpid(),time=stamp(),final_padding_phase=closed,no_instantaneous_floor=True),replace=True)
        time.sleep(60)


if __name__=='__main__':main()
