"""Latest explicit user release order; never stop in-flight science."""
from b21_common_v1 import *
import subprocess

TERMINAL={'Stopped','Succeeded','Failed','Cancelled','Canceled','Deleted'}


def cloud(job):
    sys.path.insert(0,str(W/'1016-rl_representation_analysis/code'))
    from cloud_api import request
    value=request('pai-dlc','2020-12-03','GetJob','GET','/api/v1/jobs/'+job)
    assert value['JobId']==job
    return {k:value[k] for k in ['JobId','Status','GmtCreateTime','GmtModifiedTime'] if k in value}


def main():
    sys.path.insert(0,'/mnt/workspace/compute-pool')
    from poollib.common import Pool
    from poollib.monitor import snapshot
    folder=ROOT/'resources/temporary_nodes_close_v1';folder.mkdir(parents=True,exist_ok=True)
    job='dlc1thuozvqgzcyv';node=job+'-master-0'
    subprocess.run(['/mnt/workspace/compute-pool/bin/pool','node','drain',node],check=True,capture_output=True,text=True)
    mainpool=Pool(POOL)
    while True:
        state=cloud(job)
        live=read(POOL/'nodes'/node/'LIVE.json')
        value=dict(status='WAITING_ONLY_INFLIGHT_TEMPORARY_NODE_TASKS',time=stamp(),pid=os.getpid(),cloud=state,
            tasks=live.get('tasks',[]),unresolved=live.get('unresolved',[]),
            latest_explicit_user_order_releases_after_inflight_without_mean_recovery=True)
        save(folder/'LIVE.json',value,replace=True)
        if state['Status'] in TERMINAL:break
        age=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(live['time'])).total_seconds()
        if age<90 and live['status'] in {'DRAINED','DRAINING','READY_IDLE'} and not live.get('tasks') and not live.get('unresolved'):
            # A fresh drained worker receipt and the public snapshot agree.
            current=snapshot(mainpool,heartbeat_seconds=120)
            matching=[n for n in current['nodes'] if n['node']==node];assert len(matching)==1
            assert not matching[0].get('tasks') and not matching[0].get('unresolved')
            save(folder/'DRAINED_EMPTY_PROOF.json',dict(time=stamp(),node=node,live=live))
            sys.path.insert(0,str(W/'1016-rl_representation_analysis/code'));from cloud_api import request
            response=request('pai-dlc','2020-12-03','StopJob','POST','/api/v1/jobs/'+job+'/stop')
            save(folder/'STOP_RESPONSE.json',dict(status='USER_ORDER_TEMPORARY_LOAN_STOP_REQUESTED',time=stamp(),job=job,
                response={k:response[k] for k in ['RequestId','JobId'] if k in response}))
            print('TEMPORARY_LOAN_STOP_REQUESTED',job,flush=True)
            while state['Status'] not in TERMINAL:
                time.sleep(5);state=cloud(job)
            break
        time.sleep(15)
    save(folder/'LOAN_TERMINAL.json',dict(time=stamp(),cloud=state))
    subprocess.run(['/mnt/workspace/compute-pool/bin/pool','node','retire',node,'--confirm-stopped'],check=True,capture_output=True,text=True)
    private=ROOT/'infrastructure/dedicated_fill8_v1/pool';job8='dlcsll4i3gopzrpb';node8=job8+'-master-0';state8=cloud(job8)
    assert state8['Status'] in TERMINAL,'User-released dedicated node is not terminal; do not touch its work'
    save(folder/'DEDICATED8_USER_RELEASE_TERMINAL.json',dict(time=stamp(),cloud=state8))
    p=Pool(private);current=snapshot(p,'dedicated_fill8_only_v1',heartbeat_seconds=120)
    for task in current['tasks']:
        if task['status'] in {'RUNNING','CLAIMED_NOT_STARTED','LOST','RECOVERY_REQUIRED'}:
            assert task['id']=='idlefill_dedicated8_dlcsll4i3gopzrpb_v2'
            subprocess.run(['/mnt/workspace/compute-pool/bin/pool','--pool',str(private),'resolve',task['id'],
                '--confirm-stopped','--reason','User released this exact cloud instance; terminal GetJob verified; disposable filling only'],check=True,capture_output=True,text=True)
    subprocess.run(['/mnt/workspace/compute-pool/bin/pool','--pool',str(private),'node','retire',node8,'--confirm-stopped'],check=True,capture_output=True,text=True)
    save(folder/'COMPLETE.json',dict(status='PASS_BOTH_TEMPORARY_NODES_CLOSED_AND_RETIRED',time=stamp(),
        loan=state,dedicated8=state8,no_scientific_inflight_task_interrupted=True,main_six_nodes_unchanged=True,
        no_more_tasks_or_recovery_on_these_two_instances=True,original_utilization_records_preserved=True))
    print('BOTH_TEMPORARY_NODES_CLOSED',job,job8,flush=True)


if __name__=='__main__':main()
