"""Own pending priority only: calibration and declared full-language tail chains.

Smaller numbers run first. All GPU tasks remain16-card, CPU QoS remains99;
critical GPU100 and other own GPU101 while a long dependency chain remains.
"""
from vp_common_v2 import *
import argparse,fcntl
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib.common import atomic

FOLDER=ROOT/'resources/critical_path_priority_v2'
POOL=Path('/mnt/workspace/compute-pool/pools/main')

def raw_read(path):
    for trial in range(8):
        try:return path.read_bytes()
        except OSError:
            if trial==7:raise
            time.sleep(min(3.,.2*2**trial))

def scan(dry=False):
    critical={e for e in ['S244','S245'] if not (ROOT/'acceptance'/f'{e}_FULL_V1.json').exists()}
    for path in (ROOT/'configs/conditional_tails').glob('S*_TAIL_V1.json'):
        tail=read(path);exp=tail['experiment'];cfg=read(ROOT/'configs'/f'{exp}.json')
        if cfg['language_scope']=='FULL' and not (ROOT/'acceptance'/f'{exp}_FULL_V1.json').exists():critical.add(exp)
    changes=[]
    for submission in sorted((ROOT/'resources/submissions').glob('*.json')):
        entry=read(submission);ident=entry['id']
        if entry.get('gpus')!=16 or not ident.startswith('b16_vlm_'):continue
        taskfile=POOL/'tasks'/(ident+'.json')
        if not taskfile.exists() or any(p.exists() for p in [POOL/'claims'/ident,POOL/'results'/(ident+'.json'),POOL/'invalid'/(ident+'.json')]):continue
        raw=raw_read(taskfile);task=json.loads(raw);assert task['group']==GROUP and task['resources']['gpus']==16
        if task['priority'] not in [100,101]:continue
        target=100 if not critical or any(ident.startswith(f'b16_vlm_{exp.lower()}_') for exp in critical) else 101
        if task['priority']==target:continue
        previously_controlled=(ROOT/'resources/critical_path_priority_v1/changes'/ident/'100_to_101.json').exists() or (FOLDER/'changes'/ident).exists()
        if not critical and not previously_controlled:continue
        change=dict(task=ident,old_priority=task['priority'],new_priority=target)
        if dry:changes.append(change);continue
        new=dict(task,priority=target);assert {k for k in task if task[k]!=new[k]}=={'priority'}
        if (POOL/'claims'/ident).exists() or raw_read(taskfile)!=raw:continue
        dest=FOLDER/'changes'/ident;dest.mkdir(parents=True,exist_ok=True)
        tag=f'{time.time_ns()}_{task["priority"]}_to_{target}';before=dest/(tag+'_BEFORE.json')
        with before.open('xb') as f:f.write(raw)
        atomic(taskfile,new);assert read(taskfile)==new
        save(dest/(tag+'.json'),dict(**change,time=stamp(),before=ref(before),after_metadata_sha=sha(taskfile),
            changed_fields=['priority'],scientific_identity_resources_dependencies_code_unchanged=True,
            only_own_pending_gpu_tasks=True,public_CPU99_policy_unchanged=True,
            claim_visible_after_update=(POOL/'claims'/ident).exists()))
        changes.append(change)
    return sorted(critical),changes

def main(mode):
    FOLDER.mkdir(parents=True,exist_ok=True)
    if mode=='dry':
        critical,changes=scan(True);print(json.dumps(dict(critical=critical,planned_changes=changes,no_mutations=True)),flush=True);return
    with (FOLDER/'controller.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            critical,changes=scan()
            save(FOLDER/'LIVE.json',dict(status='OWN_PENDING_GPU_LONG_DEPENDENCY_PRIORITY_V2',time=stamp(),pid=os.getpid(),
                critical_chains=critical,changes_this_scan=changes,allowed_fields=['priority'],critical_GPU_priority=100,
                other_own_GPU_priority=101 if critical else 100,CPU_QoS_priority=99,
                no_node_binding_preemption_resource_or_global_control_changes=True),replace=True)
            if changes:print(json.dumps(dict(kind='OWN_GPU_CRITICAL_CHAIN_PRIORITY',tasks=changes,time=stamp())),flush=True)
            if mode=='once' or (ROOT/'acceptance/ALL_18_AND_REPORT_COMPLETE.json').exists():return
            time.sleep(60)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['dry','once','watch']);main(p.parse_args().mode)
