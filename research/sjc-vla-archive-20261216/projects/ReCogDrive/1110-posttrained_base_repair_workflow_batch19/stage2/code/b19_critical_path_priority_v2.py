"""Promote only own unclaimed upstream and feedback/learning GPU chains, never preempt.

Batch16 GPU100/101 stays ahead. Other stage2 GPU120 and rest-feedback140
keep their declared priorities. Model code, resources and dependencies do
not change. Before/after scheduling metadata are independently retained.
"""
from b19_common import *
import argparse, fcntl, re
sys.path.insert(0, '/mnt/workspace/compute-pool')
from poollib.common import atomic

POOL = Path('/mnt/workspace/compute-pool/pools/main')
FOLDER = ROOT / 'resources/critical_path_priority_v2'


def target(ident):
    if '_post_' in ident or '_GT_initial_' in ident or '_GT_A64_' in ident:
        return 117
    if re.search(r'_(feedback_real16_v1|A3_real16_v1|A3_formal_S20261027_v1|A3_prediction_S20261027_v1|F_formal_S20261027_v1)$', ident):
        return 118
    if '_feedback_teacher_p' in ident:
        return 119
    return None


def scan(dry=False):
    changes = []
    for submission in sorted((ROOT / 'resources/submissions').glob('*.json')):
        entry = read(submission)
        ident = entry['id']
        wanted = target(ident)
        if wanted is None or entry.get('gpus') != 16:
            continue
        assert ident.startswith('b19_s2_')
        taskfile = POOL / 'tasks' / (ident + '.json')
        if not taskfile.exists() or any(p.exists() for p in (POOL/'claims'/ident, POOL/'results'/(ident+'.json'), POOL/'invalid'/(ident+'.json'))):
            continue
        raw = taskfile.read_bytes()
        spec = json.loads(raw)
        assert spec['group'] == 'b19_stage2_v1' and spec['resources']['gpus'] == 16
        if spec['priority'] == wanted:
            continue
        assert spec['priority'] == 120, (ident, spec['priority'])
        change = dict(task=ident, old_priority=spec['priority'], new_priority=wanted)
        if dry:
            changes.append(change)
            continue
        updated = dict(spec, priority=wanted)
        assert {key for key in spec if spec[key] != updated[key]} == {'priority'}
        if (POOL/'claims'/ident).exists() or taskfile.read_bytes() != raw:
            continue
        folder = FOLDER/'changes'/ident
        folder.mkdir(parents=True, exist_ok=True)
        tag = str(time.time_ns())
        before = folder/(tag+'_BEFORE.json')
        before.open('xb').write(raw)
        atomic(taskfile, updated)
        assert read(taskfile) == updated
        save(folder/(tag+'.json'), dict(**change, time=stamp(), before=ref(before), after_metadata_sha=sha(taskfile),
            changed_fields=['priority'], scientific_code_resources_dependencies_unchanged=True,
            claim_visible_after_update=(POOL/'claims'/ident).exists(), no_node_or_global_worker_changes=True))
        changes.append(change)
    return changes


def main(mode):
    FOLDER.mkdir(parents=True, exist_ok=True)
    if mode == 'dry':
        print(json.dumps(dict(planned_changes=scan(True), no_mutations=True)), flush=True)
        return
    with (FOLDER/'controller.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            changes = scan()
            save(FOLDER/'LIVE.json', dict(status='ACTIVE_OWN_PENDING_B19_FEEDBACK_AND_LEARNING_PRIORITY', pid=os.getpid(), time=stamp(),
                changed_this_scan=changes, upstream_cache_and_GT_priority=117, gate_and_learning_priority=118, teacher_feedback_priority=119,
                other_GPU_priority_unchanged=120, rest_feedback_priority_unchanged=140, CPU_priority_unchanged=99,
                batch16_remains_higher_priority=True, only_priority_field_may_change=True,
                no_preemption_node_binding_resource_or_global_control_changes=True), replace=True)
            if changes:
                print('B19_OWN_CRITICAL_CHAIN_PRIORITY', json.dumps(changes), flush=True)
            if mode == 'once' or (ROOT/'acceptance/STAGE2_COMPLETE.json').exists():
                return
            time.sleep(60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['dry', 'once', 'watch'])
    main(parser.parse_args().mode)
