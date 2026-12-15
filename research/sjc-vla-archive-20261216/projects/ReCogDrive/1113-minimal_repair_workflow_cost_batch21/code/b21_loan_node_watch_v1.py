"""Private loan window and occupied-lifecycle accounting; public queue unchanged."""
from b21_common_v1 import *
import math,subprocess,fcntl

JOB='dlc1thuozvqgzcyv';NODE=JOB+'-master-0';FOLDER=ROOT/'resources/loan_node_v1'


def measurement(final=False):
    sys.path.insert(0,'/mnt/workspace/dlc-gpu-report')
    from gpu_report.client import Client
    from gpu_report.collect import sanitize_job,fetch_metric,prepare
    from gpu_report.model import integrate,utilization,timestamp
    client=Client('cn-wulanchabu');raw=client.request('pai-dlc','GetJob',job_id=JOB);job=sanitize_job(raw.get('Job',raw))
    end=math.floor((time.time()-180)/60)*60;begin=timestamp(job['GmtCreateTime']);assert end>begin
    out=FOLDER/'analysis'/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S');out.mkdir(parents=True,exist_ok=False);(out/'metrics').mkdir()
    items,unresolved=prepare([job],job['ResourceId'],begin,end);rows=[]
    for item in items:
        assert item['gpu_count']==16
        points=fetch_metric(client,item,out,'cn-wulanchabu');result=integrate(item['segments'],16,points)
        totals=result[0] if isinstance(result,tuple) else result;value=utilization(totals)
        rows.append(dict(job=JOB,cloud_status=job['Status'],totals=dict(totals),utilization=value,
            occupied_start=min(segment['start'] for segment in item['segments']),occupied_end=max(segment['end'] for segment in item['segments']),
            minute_points=len(points),ready_for_release_mean_guard=value['has_monitor_data'] and value['coverage']>=99 and value['util_low']>=75.3))
    result=dict(status='PASS_LOAN_OCCUPIED_LIFECYCLE_MEASUREMENT',time=stamp(),end=end,rows=rows,unresolved=unresolved,
        metric='JOB_GPU_ACCELERATOR_DUTTY_UTIL',final=final,queued_time_excluded=True,preparation_and_retention_included=True,
        target_each_node_mean=80,minimum_mean=75,no_other_node_mean_offsets=True,fill_excluded_from_scientific_cost=True)
    save(out/'SUMMARY.json',result);save(FOLDER/'utilization_watch/LIFETIME_LATEST_V1.json',result,replace=True)
    print('B21_LOAN_UTILIZATION',[(r['utilization']['util_low'],r['utilization']['coverage']) for r in rows],flush=True)
    return result


def main():
    lock=(FOLDER/'watch.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sys.path.insert(0,str(W/'1016-rl_representation_analysis/code'));from cloud_api import request
    bound=read(FOLDER/'BOUND.json');deadline=datetime.datetime.fromisoformat(bound['conservative_compute_deadline']).timestamp()
    next_metric=0;warned=set();previous=None;terminal_seen=None
    while True:
        cloud=request('pai-dlc','2020-12-03','GetJob','GET','/api/v1/jobs/'+JOB);status=cloud['Status'];remaining=deadline-time.time()
        live=read(POOL/'nodes'/NODE/'LIVE.json');tasks=[r['id'] for r in live.get('tasks',[])]
        if status!=previous:
            print('B21_LOAN_CLOUD_STAGE',JOB,status,flush=True);previous=status
        for minutes in [120,60,30,15,5]:
            if remaining<=minutes*60 and minutes not in warned:
                print('B21_LOAN_WINDOW_ATTENTION',minutes,'minutes',tasks,flush=True);warned.add(minutes)
        # Conservative automatic fallback only; the earlier notices let the
        # active agent plan long-job intake from actual remaining runtimes.
        if remaining<=15*60 and not (FOLDER/'DRAINED_NEAR_DEADLINE.json').exists():
            subprocess.run(['/mnt/workspace/compute-pool/bin/pool','node','drain',NODE],check=True,capture_output=True,text=True)
            save(FOLDER/'DRAINED_NEAR_DEADLINE.json',dict(status='ONLY_LOAN_NODE_NEW_INTAKE_DRAINED',time=stamp(),remaining_seconds=remaining,
                current_tasks=tasks,inflight_processes_not_signalled=True,global_queue_unchanged=True))
        if time.time()>=next_metric:
            try:measurement();next_metric=time.time()+900
            except Exception as error:
                print('B21_LOAN_METRIC_ATTENTION',type(error).__name__,str(error)[:250],flush=True);next_metric=time.time()+300
        terminal=status in {'Stopped','Succeeded','Failed','Cancelled','Canceled','Deleted'}
        if terminal:
            terminal_seen=terminal_seen or time.time()
            if time.time()-terminal_seen>=190:
                measured=measurement(final=True)
                save(FOLDER/'COMPLETE.json',dict(status='CLOUD_CLOSED_AND_FINAL_LOAN_MEAN_RECORDED',time=stamp(),job=JOB,cloud_status=status,
                    last_visible_tasks=tasks,measurement=ref(FOLDER/'utilization_watch/LIFETIME_LATEST_V1.json'),
                    all_means_at_least75=bool(measured['rows']) and all(r['utilization']['util_low']>=75 for r in measured['rows']),
                    cloud_deadline_science_priority_exception_if_below75=True,no_active_instance_stop_issued=True,
                    queued_claims_must_be_reviewed_before_retirement=True))
                print('B21_LOAN_CLOUD_CLOSED_CHECK_PENDING_CLAIMS',tasks,flush=True);return
        save(FOLDER/'window_watch/LIVE.json',dict(status='MONITORING_EIGHT_HOUR_LOAN',time=stamp(),pid=os.getpid(),job=JOB,
            cloud_status=status,remaining_conservative_seconds=remaining,current_tasks=tasks,
            compute_minutes=480,retention_minutes=10,no_lifetime_extension=True),replace=True)
        time.sleep(60)


if __name__=='__main__':main()
