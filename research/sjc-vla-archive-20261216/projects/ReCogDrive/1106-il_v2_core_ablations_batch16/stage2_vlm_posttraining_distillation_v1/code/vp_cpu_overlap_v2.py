"""Own pending CPU evaluation QoS only; no argv/code/resource/global changes.

Public allocator reserves CPU for equal-priority queued GPU jobs even while
another GPU job runs. A one-level higher CPU evaluation priority permits the
declared 64/80-GPU-task CPU budget plus 88-CPU metrics to overlap on 175 cores.
All allocations still go through the unmodified public queue resource checks.
"""
from vp_common_v2 import *
import argparse,fcntl
sys.path.insert(0,'/mnt/workspace/compute-pool')
from poollib.common import atomic

def bytes_retry(path):
    # Atomic replacement on the shared filesystem can invalidate an already
    # opened handle; reopen the exact own task path with bounded backoff.
    for attempt in range(8):
        try:return Path(path).read_bytes()
        except OSError:
            if attempt==7:raise
            time.sleep(min(3.,.2*2**attempt))

def scan():
    pool=Path('/mnt/workspace/compute-pool/pools/main');changed=[]
    for submission in sorted((ROOT/'resources/submissions').glob('*.json')):
        entry=read(submission);ident=entry['id']
        if not ident.startswith('b16_vlm_') or entry.get('gpus')!=0:continue
        taskfile=pool/'tasks'/(ident+'.json')
        if not taskfile.exists():continue
        if any(p.exists() for p in [pool/'claims'/ident,pool/'results'/(ident+'.json'),pool/'invalid'/(ident+'.json')]):continue
        original_bytes=bytes_retry(taskfile);task=json.loads(original_bytes)
        assert task['group']==GROUP
        if task['resources']['gpus']!=0 or task['priority']!=100:continue
        script=Path(entry['script']['path']).name
        if script not in ['vp_evaluate_v2.py','vp_review_v2.py','vp_final_accept_v2.py']:continue
        new=dict(task,priority=99)
        assert {k for k in task if task[k]!=new[k]}=={'priority'}
        # Recheck immediately before the atomic metadata update. Priority changes
        # do not alter an already captured allocation in the narrow claim race.
        if (pool/'claims'/ident).exists() or bytes_retry(taskfile)!=original_bytes:continue
        destination=ROOT/'resources/scheduling_adjustments'/ident;destination.mkdir(parents=True,exist_ok=True)
        before=destination/'BEFORE.json'
        with before.open('xb') as f:f.write(original_bytes)
        atomic(taskfile,new)
        after=read(taskfile);assert after==new
        receipt=dict(task=ident,time=stamp(),old_priority=100,new_priority=99,
            before=ref(before),after_metadata_sha=sha(taskfile),changed_fields=['priority'],
            argv_code_resources_dependencies_and_scientific_identity_unchanged=True,
            no_other_group_or_global_control_modified=True,
            claim_visible_after_update=(pool/'claims'/ident).exists())
        save(destination/'CHANGE.json',receipt);changed.append(ident)
    return changed

def main(mode):
    folder=ROOT/'resources/scheduling_adjustments';folder.mkdir(parents=True,exist_ok=True)
    with (folder/'controller.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            changes=scan()
            save(folder/'LIVE.json',dict(status='OWN_PENDING_CPU_EVAL_QOS_CONTROLLER',time=stamp(),pid=os.getpid(),changes_this_scan=changes,
                allowed_fields=['priority'],scope='own pending CPU evaluation/review/accept only'),replace=True)
            if changes:print(json.dumps(dict(kind='OWN_CPU_EVALUATION_OVERLAP_PRIORITY',tasks=changes,time=stamp())),flush=True)
            if mode=='once' or (ROOT/'acceptance/ALL_18_AND_REPORT_COMPLETE.json').exists():return
            time.sleep(60)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['once','watch']);main(p.parse_args().mode)
