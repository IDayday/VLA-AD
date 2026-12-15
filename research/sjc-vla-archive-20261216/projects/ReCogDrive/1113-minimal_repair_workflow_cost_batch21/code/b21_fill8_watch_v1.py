"""Dedicated8 public-facility admission, real activity and lifecycle measurement."""
from b21_common_v1 import *
import math,subprocess,fcntl
JOB='dlcsll4i3gopzrpb';NODE=JOB+'-master-0'
FOLDER=ROOT/'infrastructure/dedicated_fill8_v1'
PRIVATE=FOLDER/'pool'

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
        assert item['gpu_count']==8
        points=fetch_metric(client,item,out,'cn-wulanchabu');result=integrate(item['segments'],8,points)
        totals=result[0] if isinstance(result,tuple) else result;value=utilization(totals)
        rows.append(dict(job=JOB,cloud_status=job['Status'],totals=dict(totals),utilization=value,
            occupied_start=min(segment['start'] for segment in item['segments']),occupied_end=max(segment['end'] for segment in item['segments']),
            minute_points=len(points),ready_for_release_mean_guard=value['has_monitor_data'] and value['coverage']>=99 and value['util_low']>=75.3))
    result=dict(status='PASS_LOAN_OCCUPIED_LIFECYCLE_MEASUREMENT',time=stamp(),end=end,rows=rows,unresolved=unresolved,
        metric='JOB_GPU_ACCELERATOR_DUTTY_UTIL',final=final,queued_time_excluded=True,preparation_and_retention_included=True,
        target_each_node_mean=80,minimum_mean=75,no_other_node_mean_offsets=True,fill_excluded_from_scientific_cost=True)
    save(out/'SUMMARY.json',result);save(FOLDER/'utilization_watch/LIFETIME_LATEST_V1.json',result,replace=True)
    print('DEDICATED_FILL8_UTILIZATION',[(r['utilization']['util_low'],r['utilization']['coverage']) for r in rows],flush=True)
    return result



def main():
    sys.path.insert(0,'/mnt/workspace/compute-pool')
    from poollib.common import Pool
    from poollib.monitor import snapshot
    folder=FOLDER;lock=(folder/'watch.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pool=Pool(PRIVATE);last=None;next_metric=0;terminal_seen=None;ready_checked=False
    sys.path.insert(0,str(W/'1016-rl_representation_analysis/code'));from cloud_api import request
    while True:
        hello_path=PRIVATE/'nodes'/NODE/'HELLO.json'
        if not (folder/'BOUND.json').exists():
            if not hello_path.exists():
                save(folder/'WATCH_LIVE.json',dict(status='WAITING_NODE_CONSOLE_ENABLE_COMMAND',time=stamp(),pid=os.getpid(),job=JOB),replace=True)
                time.sleep(15);continue
            hello=read(hello_path);live=read(hello_path.parent/'LIVE.json')
            assert hello['instance_id']==live['instance_id']==JOB
            assert hello['shared_id']==pool.shared_id and not hello['test_mode']
            assert hello['devices']==list(range(8)) and hello['gpu_groups']==[list(range(8))]
            assert hello['labels'].get('dedicated_fill8')=='1' and len(hello['gpu_names'])==8
            assert all(name=='PPU-ZW810E' for name in hello['gpu_names'])
            assert not live.get('tasks') and not live.get('unresolved')
            if not (PRIVATE/'bindings'/(NODE+'.json')).exists():
                subprocess.run(['/mnt/workspace/compute-pool/bin/pool','--pool',str(PRIVATE),'bind','--job-id',JOB,'--node',NODE,
                    '--reserve-cpus','1','--reserve-mem-gb','1'],check=True,capture_output=True,text=True)
            save(folder/'BOUND.json',dict(status='PASS_USER_DEDICATED_EIGHT_GPU_NODE_BOUND',time=stamp(),job=JOB,node=NODE,
                HELLO=hello,binding=ref(PRIVATE/'bindings'/(NODE+'.json')),CPU_tasks_may_share=True,
                scientific_cost_measurement_not_submitted_here=True,main_science_queue_unchanged=True))
            print('DEDICATED_FILL8_BOUND',JOB,flush=True)
        state=snapshot(pool,'dedicated_fill8_only_v1',heartbeat_seconds=120)
        brief=[dict(id=t['id'],status=t['status'],node=t.get('node')) for t in state['tasks']]
        signature=json.dumps(brief,sort_keys=True)
        if signature!=last:
            print('DEDICATED_FILL8_TASK_STAGE',brief,flush=True);last=signature
        if state['alerts']:
            print('DEDICATED_FILL8_ATTENTION',state['alerts'],flush=True)
        run=folder/'runs/formal_v2'
        if not ready_checked and all((run/f'rank{i:02d}_LIVE.json').exists() for i in range(8)):
            rows=[read(run/f'rank{i:02d}_LIVE.json') for i in range(8)]
            assert all(row['iterations']>0 for row in rows)
            save(folder/'ALL_EIGHT_ACTIVE.json',dict(status='PASS_ALL_EIGHT_REAL_DEVICES_EXECUTING_FILL_GEMMS',time=stamp(),rows=rows))
            print('DEDICATED_FILL8_ALL_EIGHT_ACTIVE',flush=True);ready_checked=True
        if time.time()>=next_metric:
            try:measurement();next_metric=time.time()+300
            except Exception as error:
                print('DEDICATED_FILL8_METRIC_ATTENTION',type(error).__name__,str(error)[:200],flush=True);next_metric=time.time()+300
        cloud=request('pai-dlc','2020-12-03','GetJob','GET','/api/v1/jobs/'+JOB)
        terminal=cloud['Status'] in {'Stopped','Succeeded','Failed','Cancelled','Canceled','Deleted'}
        if terminal:
            terminal_seen=terminal_seen or time.time()
            if time.time()-terminal_seen>=190:
                value=measurement(final=True)
                save(folder/'FINAL.json',dict(status='DEDICATED_FILL8_CLOUD_CLOSED_AND_METRICS_RECORDED',time=stamp(),cloud_status=cloud['Status'],measurement=value))
                print('DEDICATED_FILL8_FINAL_MEASURED',flush=True);return
        save(folder/'WATCH_LIVE.json',dict(status='MONITORING_DEDICATED_EIGHT_GPU_FILL',time=stamp(),pid=os.getpid(),job=JOB,
            cloud_status=cloud['Status'],tasks=brief,all_eight_active_verified=ready_checked),replace=True)
        time.sleep(60)

if __name__=='__main__':main()
