"""File-based HELLO readiness, exact authorized identity checks, public binding only."""
from cpt_common_v1 import *
import argparse, subprocess, fcntl

POOL=Path('/mnt/workspace/compute-pool/pools/main')
JOBS=('dlc11xxbm3ynxl7w','dlc1n1uk23b5iyuu')


def main():
    lock=(ROOT/'resources/additional_node_admission.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sys.path.insert(0,str(W/'1110-posttrained_base_repair_workflow_batch19/stage2/code'))
    from b19_release_nodes_v1 import cloud
    template=read(POOL/'nodes/dlc1w6i1ajtowkel-master-0/HELLO.json')
    done=set()
    while True:
        for job in JOBS:
            if job in done:
                continue
            proof=ROOT/'resources/additional_node_admissions'/job/'BOUND_V1.json'
            if proof.exists():
                done.add(job)
                continue
            node=job+'-master-0'
            folder=POOL/'nodes'/node
            if not (folder/'HELLO.json').exists() or not (folder/'LIVE.json').exists():
                continue
            hello,live=read(folder/'HELLO.json'),read(folder/'LIVE.json')
            age=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(live['time'])).total_seconds()
            if age>=120 or live['status'] not in {'UNBOUND','READY_IDLE','COMPUTING'}:
                continue
            assert hello['instance_id']==live['instance_id']==job
            assert hello['node']==live['node']==node and hello['session']==live['session']
            assert hello['identity']==live['identity'] and not live.get('unresolved')
            assert hello['shared_id']==template['shared_id'] and not hello['test_mode']
            for k in ['python','gpu_names','devices','gpu_groups','labels']:
                assert hello[k]==template[k],(job,k)
            assert len(hello['devices'])==16 and hello['cpu_count']>=161 and hello['memory_gb']>=513
            state=cloud(job)
            assert state['Status'] in {'EnvPreparing','SanityChecking','Running'}
            assert state['JobMaxRunningTimeMinutes']==4320
            binding_path=POOL/'bindings'/(node+'.json')
            if not binding_path.exists():
                subprocess.run(['/mnt/workspace/compute-pool/bin/pool','bind','--job-id',job,'--node',node,
                                '--reserve-cpus','1','--reserve-mem-gb','1'],check=True,capture_output=True,text=True)
            binding=read(binding_path)
            assert binding['instance_id']==job and binding['shared_id']==hello['shared_id'] and binding.get('status')!='RETIRED'
            save(proof,dict(status='PASS_CPT_EXACT_AUTHORIZED_NODE_IDENTITY_RESOURCES_AND_BINDING',time=stamp(),job=job,node=node,
                 HELLO=hello,LIVE_before_binding_snapshot=live,cloud=state,binding=ref(binding_path),
                 shared_pool_hardware_and_environment_scope_reused=True,new_node_specific_model_smoke_not_claimed=True,
                 existing_scientific16_gates_and_early_content_checks_required=True,no_global_scheduler_worker_or_environment_changes=True))
            print('CPT_NEW_NODE_BOUND',job,flush=True)
            done.add(job)
        save(ROOT/'resources/additional_node_admissions/LIVE.json',dict(status='WAITING_AUTHORIZED_NODE_HELLO_OR_BINDING',time=stamp(),pid=os.getpid(),admitted=sorted(done),remaining=sorted(set(JOBS)-done)),replace=True)
        if len(done)==len(JOBS):
            save(ROOT/'resources/additional_node_admissions/COMPLETE_V3.json',dict(status='PASS_TWO_ADDITIONAL_CPT_NODES_ADMITTED',time=stamp(),nodes=sorted(done)))
            return
        time.sleep(15)


if __name__=='__main__':
    main()
