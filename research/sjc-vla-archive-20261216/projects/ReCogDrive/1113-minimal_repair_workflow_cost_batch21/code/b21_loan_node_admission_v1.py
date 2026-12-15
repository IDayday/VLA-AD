"""Admit only the user's eight-hour loan, using the public bind command."""
from b21_common_v1 import *
import subprocess,fcntl

JOB='dlc1thuozvqgzcyv';NODE=JOB+'-master-0'


def main():
    folder=ROOT/'resources/loan_node_v1';folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'admission.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sys.path.insert(0,str(W/'1016-rl_representation_analysis/code'));from cloud_api import request
    template=read(POOL/'nodes/dlc1w6i1ajtowkel-master-0/HELLO.json')
    while True:
        hello_path=POOL/'nodes'/NODE/'HELLO.json';live_path=hello_path.parent/'LIVE.json'
        if not hello_path.exists() or not live_path.exists():
            save(folder/'LIVE.json',dict(status='WAITING_PUBLIC_WORKER_HELLO',time=stamp(),pid=os.getpid(),job=JOB),replace=True);time.sleep(15);continue
        hello,live=read(hello_path),read(live_path)
        assert hello['instance_id']==live['instance_id']==JOB and hello['node']==live['node']==NODE
        assert hello['identity']==live['identity'] and hello['session']==live['session']
        assert hello['shared_id']==template['shared_id'] and not hello['test_mode']
        assert not live.get('unresolved') and (datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(live['time'])).total_seconds()<120
        for key in ['python','gpu_names','devices','gpu_groups','labels']:assert hello[key]==template[key],key
        assert len(hello['devices'])==16 and hello['cpu_count']>=161 and hello['memory_gb']>=513
        cloud=request('pai-dlc','2020-12-03','GetJob','GET','/api/v1/jobs/'+JOB)
        assert cloud['JobId']==JOB and cloud['Status']=='Running' and cloud['JobMaxRunningTimeMinutes']==480
        assert cloud['Settings']['JobReservedMinutes']==10
        begin=cloud.get('GmtStartTime') or cloud['GmtCreateTime'];deadline=datetime.datetime.fromisoformat(begin.replace('Z','+00:00'))+datetime.timedelta(hours=8)
        bind=POOL/'bindings'/(NODE+'.json')
        if not bind.exists():subprocess.run(['/mnt/workspace/compute-pool/bin/pool','bind','--job-id',JOB,'--node',NODE,
            '--reserve-cpus','1','--reserve-mem-gb','1','--expires-at',deadline.isoformat()],check=True,capture_output=True,text=True)
        proof=read(bind);assert proof['instance_id']==JOB and proof.get('status')!='RETIRED'
        cloud_safe={key:cloud.get(key) for key in ['JobId','Status','GmtCreateTime','GmtStartTime','JobMaxRunningTimeMinutes']}
        save(folder/'BOUND.json',dict(status='PASS_B21_AUTHORIZED_EIGHT_HOUR_LOAN_NODE_BOUND',time=stamp(),job=JOB,node=NODE,
            HELLO=hello,cloud=cloud_safe,JobReservedMinutes=10,binding=ref(bind),
            conservative_compute_deadline=deadline.isoformat(),deadline_uses_create_time_if_start_unavailable=not bool(cloud.get('GmtStartTime')),
            shared_scientific16_gates_reused_on_identical_environment=True,permanent_experiment_node_assignment=False,
            no_fill_during_B21_cost_measurement=True,cloud_limit_and_ten_minute_closeout_not_extended=True))
        save(folder/'LIVE.json',dict(status='BOUND',time=stamp(),pid=os.getpid(),job=JOB),replace=True)
        print('B21_EIGHT_HOUR_LOAN_BOUND',JOB,deadline.isoformat(),flush=True);return


if __name__=='__main__':main()
