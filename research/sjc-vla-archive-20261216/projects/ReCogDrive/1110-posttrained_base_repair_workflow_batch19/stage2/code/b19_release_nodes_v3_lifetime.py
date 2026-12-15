"""Release each authorized node separately after science and its own >=75% mean."""
from b19_release_nodes_v1 import authorized,science_closed,node_idle,cloud,request,TERMINAL,CLI,POOL
from b19_common import *
import subprocess
FOLDER=ROOT/'resources/resource_release_v2'
AUX=ROOT/'auxiliary_gpu_fill_v1'

def once(p,d):
    if not p.exists():save(p,d)

def complete_gate():
    dependency=ROOT/'resources/ADDITIONAL_RELEASE_DEPENDENCY_RANDOM_PAIR_DIFF_V1.json'
    if dependency.exists():
        required=Path(read(dependency)['required_completion'])
        if not required.exists() or not read(required).get('status','').startswith('PASS'):return False
    try:science_closed()
    except (FileNotFoundError,AssertionError):return False
    once(ROOT/'acceptance/SCIENCE_TASKS_CLOSED_FOR_RELEASE_V2.json',dict(
        status='PASS_ALL_SEVEN_SCIENCE_AND_REQUIRED_PUBLIC_CPU_TASKS_CLOSED',time=stamp(),
        release_requires_each_nodes_own_full_lifecycle_mean=True,minimum_mean_percent=75))
    return True

def release_one(row,metric):
    job=row['job'];node=row['node'];record=FOLDER/job
    once(record/'ELIGIBLE_METRIC.json',dict(time=stamp(),metric=metric,each_node_threshold=75,operational_guard=75.05))
    before=cloud(job);once(record/'BEFORE.json',before)
    if before['Status'] not in TERMINAL:
        live=read(POOL/'nodes'/node/'LIVE.json')
        # Do not drain an unrelated thread or a newly arrived genuine task.
        if any(not t['id'].startswith('idlefill_b16b19_v1_') for t in live.get('tasks',[])):return False
        once(AUX/'retiring_nodes'/(node+'.json'),dict(time=stamp(),reason='science_closed_and_this_node_lifecycle_mean_eligible',job=job))
        subprocess.run([CLI,'node','drain',node],check=True,capture_output=True,text=True)
        for attempt in range(30):
            try:idle=node_idle(row);break
            except AssertionError:
                if attempt==29:raise
                save(FOLDER/'LIVE.json',dict(status='WAITING_OWN_FILL_EXIT_AND_NODE_DRAIN',pid=os.getpid(),time=stamp(),node=node),replace=True)
                time.sleep(10)
        once(record/'DRAINED_IDLE.json',dict(time=stamp(),live=idle))
        latest=cloud(job)
        if latest['Status'] not in TERMINAL:
            # Exact job, identity and live-task checks were just repeated.
            node_idle(row)
            if not (record/'STOP_RESPONSE.json').exists() and not (record/'STOP_RESPONSE_UNKNOWN.json').exists():
                try:
                    response=request('pai-dlc','2020-12-03','StopJob','POST','/api/v1/jobs/'+job+'/stop')
                    once(record/'STOP_RESPONSE.json',dict(time=stamp(),status='STOP_REQUEST_ACCEPTED',response={k:response[k] for k in ['RequestId','JobId'] if k in response}))
                except Exception as error:
                    once(record/'STOP_RESPONSE_UNKNOWN.json',dict(time=stamp(),exception_type=type(error).__name__))
                print('B19_NODE_RELEASE_STOP_REQUESTED '+job,flush=True)
    for attempt in range(120):
        state=cloud(job)
        if state['Status'] in TERMINAL:break
        if attempt==119:raise RuntimeError('Cloud terminal state not yet verified for '+job)
        save(FOLDER/'LIVE.json',dict(status='WAITING_CLOUD_STOP',pid=os.getpid(),time=stamp(),job=job,cloud_status=state['Status']),replace=True)
        time.sleep(30)
    once(record/'TERMINAL.json',state)
    binding=read(POOL/'bindings'/(node+'.json'))
    if binding.get('status')!='RETIRED':
        subprocess.run([CLI,'node','retire',node,'--confirm-stopped'],check=True,capture_output=True,text=True)
    once(record/'RETIRED.json',dict(time=stamp(),status='PASS_NODE_STOPPED_AND_BINDING_RETIRED',job=job,node=node))
    print('B19_NODE_RELEASED '+json.dumps(dict(job=job,eligible_full_lifecycle_mean=metric['utilization']['util_low'])),flush=True)
    return True

def main():
    rows=authorized();last=None
    while True:
        try:
            closed=complete_gate();released=[r for r in rows if (FOLDER/r['job']/'RETIRED.json').exists()]
            save(FOLDER/'LIVE.json',dict(status='ACTIVE_PER_NODE_LIFECYCLE75_RELEASE_MANAGER',pid=os.getpid(),time=stamp(),science_closed=closed,released=[r['job'] for r in released]),replace=True)
            if closed:
                summary=read(ROOT/'resources/utilization_watch/LIFETIME_LATEST_V3.json')
                assert time.time()-summary['end']<2400,'utilization measurement stale'
                metrics={m['job']:m for m in summary['rows']}
                for row in rows:
                    if row in released:continue
                    m=metrics[row['job']]
                    if m['ready_for_release_mean_guard']:
                        assert m['utilization']['util_low']>=75.05 and m['utilization']['coverage']>=99
                        release_one(row,m)
                released=[r for r in rows if (FOLDER/r['job']/'RETIRED.json').exists()]
                if len(released)==6:
                    states=[read(FOLDER/r['job']/'TERMINAL.json') for r in rows]
                    once(ROOT/'acceptance/RESOURCE_CLOUD_STOPPED_V2.json',dict(status='PASS_SIX_AUTHORIZED_NODES_STOPPED_AND_RETIRED',time=stamp(),states=states))
                    final=ROOT/'resources/utilization_watch/FINAL_LIFETIME_UTILIZATION_V3.json'
                    if final.exists():
                        result=read(final);assert result['all_actual_node_mean_lower_bounds_at_least75'], 'Final per-node average below75; do not relabel'
                        once(ROOT/'acceptance/RESOURCE_RELEASE_V2.json',dict(status='PASS_SIX_NODES_RELEASED_EACH_FULL_LIFECYCLE_MEAN_AT_LEAST75',
                            time=stamp(),states=states,final_utilization=ref(final),minimum_applies_to_each_node=True,
                            queue_and_scientific_assets_retained=True,filler_costs_not_scientific_costs=True))
                        print('B19_SIX_NODES_RELEASED_EACH_LIFECYCLE75',flush=True);return
            last=None
        except Exception as error:
            signature=(type(error).__name__,str(error)[:300])
            if signature!=last:print('B19_RESOURCE_RELEASE_ATTENTION '+json.dumps(dict(error=signature,time=stamp())),flush=True)
            last=signature
        time.sleep(60)

if __name__=='__main__':main()
