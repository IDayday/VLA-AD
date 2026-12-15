"""Scientific closure after traceable resource retries, never rewriting old outcomes."""
from b19_common import *
from b19_release_nodes_v1 import TERMINAL

POOL = Path('/mnt/workspace/compute-pool/pools/main')
ALIAS_FILE = ROOT / 'resources/replacement_nodes_v1/RECOVERY_TASK_ALIASES_LATEST.json'


def canonical_task(ident, aliases):
    seen = set()
    while ident in aliases:
        assert ident not in seen, 'Recovery alias cycle'
        seen.add(ident)
        ident = aliases[ident]
    return ident


def validated_aliases(tasks):
    if not ALIAS_FILE.exists():
        return {}
    proof = read(ALIAS_FILE)
    assert proof['status'] == 'APPLIED_OWN_TASK_RECOVERY_GRAPH_WITH_PRESERVED_ORIGINALS'
    aliases = proof['aliases']
    assert set(aliases) <= set(tasks) and set(aliases.values()) <= set(tasks)
    confirmed = {}
    for root in proof['confirmed_roots']:
        ident = root['task']
        assert ident in aliases
        source = root['terminal_cloud_identity']
        assert Path(source['path']).resolve().is_relative_to(ROOT.resolve())
        assert ref(source['path']) == source
        state = read(source['path'])
        assert state['Status'] in TERMINAL
        started = read(POOL / 'claims' / ident / 'STARTED.json')
        outcome = read(POOL / 'results' / (ident + '.json'))
        assert outcome['status'] in {'LOST', 'FAILED'}
        assert started['owner']['instance_id'] == state['JobId']
        confirmed[ident] = root
    assert confirmed
    def has_confirmed_ancestor(ident, seen=None):
        if ident in confirmed:
            return True
        seen = set() if seen is None else seen
        if ident in seen or ident not in tasks:
            return False
        seen.add(ident)
        return any(has_confirmed_ancestor(parent, seen) for parent in tasks[ident]['after'])
    same_payload = ('argv', 'cwd', 'resources', 'environment', 'requires_status', 'labels',
                    'required_paths', 'code_files', 'exclusive', 'stall_seconds', 'timeout_seconds')
    for old, new in aliases.items():
        a, b = tasks[old], tasks[new]
        assert a['group'] == b['group'] == 'b19_stage2_v1'
        assert all(a[key] == b[key] for key in same_payload), ('changed_scientific_retry_payload', old, new)
        assert [canonical_task(parent, aliases) for parent in a['after']] == [
            canonical_task(parent, aliases) for parent in b['after']], ('changed_dependency_meaning', old, new)
        if old not in confirmed:
            assert not (POOL / 'claims' / old / 'STARTED.json').exists(), ('superseded_descendant_was_started', old)
            assert not (POOL / 'results' / (old + '.json')).exists(), ('superseded_descendant_has_outcome', old)
            assert has_confirmed_ancestor(old), ('superseded_task_not_blocked_by_verified_root', old)
        canonical_task(old, aliases)
    return aliases


def complete_gate():
    for branch in BRANCHES:
        path = branch_root(branch) / 'acceptance/FULL_RESULTS_V1.json'
        if not path.exists() or read(path)['status'] != 'PASS_B19_FULL_OWN_BASE_WORKFLOW_ACCEPTANCE':
            return False
    previous = B16 / 'stage2_vlm_posttraining_distillation_v1/acceptance/ALL_18_AND_REPORT_COMPLETE.json'
    if not previous.exists():
        return False
    costs = ROOT / 'analysis/PER_ROUTE_COSTS_V1.json'
    if not costs.exists() or not read(costs)['status'].startswith('PASS'):
        return False
    for dependency in sorted((ROOT / 'resources').glob('ADDITIONAL_RELEASE_DEPENDENCY_*.json')):
        required = Path(read(dependency)['required_completion'])
        if not required.exists() or not read(required).get('status', '').startswith('PASS'):
            return False
    tasks = {path.stem: read(path) for path in (POOL / 'tasks').glob('b19_s2_*.json')}
    tasks = {ident: task for ident, task in tasks.items() if task['group'] == 'b19_stage2_v1'}
    aliases = validated_aliases(tasks)
    effective = {canonical_task(ident, aliases) for ident in tasks}
    for ident in effective:
        path = POOL / 'results' / (ident + '.json')
        if not path.exists() or read(path)['status'] != 'COMPLETE':
            return False
    output = ROOT / 'acceptance/SCIENCE_TASKS_CLOSED_FOR_RELEASE_V2.json'
    if not output.exists():
        save(output, dict(status='PASS_ALL_SEVEN_SCIENCE_AND_REQUIRED_PUBLIC_CPU_TASKS_CLOSED',
            time=stamp(), release_requires_each_nodes_own_full_lifecycle_mean=True,
            minimum_mean_percent=75, effective_task_count=len(effective), preserved_superseded_ids=len(aliases),
            recovery_alias_provenance=ref(ALIAS_FILE) if ALIAS_FILE.exists() else None,
            old_failure_and_blocked_records_not_relabelled_complete=True))
    return True
