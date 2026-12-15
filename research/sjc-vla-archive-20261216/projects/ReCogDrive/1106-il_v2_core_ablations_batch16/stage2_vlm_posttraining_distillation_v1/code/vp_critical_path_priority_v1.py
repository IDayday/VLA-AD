"""Own pending GPU priority only: advance late full-SFT calibration dependency chains.

Smaller public priority values run first. Keep cal GPUs100, CPU QoS99 unchanged;
other own ready/pending GPUs use101 until both calibration FULL acceptances exist.
No reservation, preemption, node binding, argv/resources/dependency/code edits.
"""
from vp_common_v2 import *
import argparse,fcntl
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib.common import atomic

def scan():
    pool=Path('/mnt/workspace/compute-pool/pools/main');folder=ROOT/'resources/critical_path_priority_v1'
    active=any(not (ROOT/'acceptance'/f'{exp}_FULL_V1.json').exists() for exp in ['S244','S245']);changes=[]
    for submission in sorted((ROOT/'resources/submissions').glob('*.json')):
        entry=read(submission);ident=entry['id'];taskfile=pool/'tasks'/(ident+'.json')
        if not ident.startswith('b16_vlm_') or not taskfile.exists():continue
        if any(p.exists() for p in [pool/'claims'/ident,pool/'results'/(ident+'.json'),pool/'invalid'/(ident+'.json')]):continue
        raw=taskfile.read_bytes();task=json.loads(raw);assert task['group']==GROUP
        if task['resources']['gpus']!=16 or task['priority'] not in [100,101]:continue
        critical=ident.startswith('b16_vlm_s244_') or ident.startswith('b16_vlm_s245_')
        target=100 if critical or not active else 101
        if task['priority']==target:continue
        if not active and not (folder/'changes'/ident/'100_to_101.json').exists():continue
        new=dict(task,priority=target);assert {k for k in task if task[k]!=new[k]}=={'priority'}
        if (pool/'claims'/ident).exists() or taskfile.read_bytes()!=raw:continue
        destination=folder/'changes'/ident;destination.mkdir(parents=True,exist_ok=True)
        tag=f"{task['priority']}_to_{target}";before=destination/(tag+'_BEFORE.json')
        with before.open('xb') as f:f.write(raw)
        atomic(taskfile,new);assert read(taskfile)==new
        save(destination/(tag+'.json'),dict(task=ident,time=stamp(),old_priority=task['priority'],new_priority=target,
            before=ref(before),after_metadata_sha=sha(taskfile),changed_fields=['priority'],
            scientific_identity_resources_dependencies_code_unchanged=True,only_own_pending_gpu_tasks=True,
            public_CPU99_policy_unchanged=True,claim_visible_after_update=(pool/'claims'/ident).exists()))
        changes.append(dict(task=ident,old_priority=task['priority'],new_priority=target))
    return active,changes

def main(mode):
    folder=ROOT/'resources/critical_path_priority_v1';folder.mkdir(parents=True,exist_ok=True)
    with (folder/'controller.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            active,changes=scan()
            save(folder/'LIVE.json',dict(status='OWN_PENDING_GPU_LONG_DEPENDENCY_PRIORITY',time=stamp(),pid=os.getpid(),
                calibration_critical_chains_active=active,changes_this_scan=changes,allowed_fields=['priority'],
                calibrated_GPU_priority=100,other_own_GPU_priority=101 if active else 100,CPU_QoS_priority=99,
                smaller_numeric_priority_runs_first=True,no_node_binding_reservation_or_global_changes=True),replace=True)
            if changes:print(json.dumps(dict(kind='OWN_GPU_CRITICAL_CHAIN_PRIORITY',tasks=changes,time=stamp()),ensure_ascii=False),flush=True)
            if mode=='once' or (ROOT/'acceptance/ALL_18_AND_REPORT_COMPLETE.json').exists():return
            time.sleep(60)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['once','watch']);main(p.parse_args().mode)
