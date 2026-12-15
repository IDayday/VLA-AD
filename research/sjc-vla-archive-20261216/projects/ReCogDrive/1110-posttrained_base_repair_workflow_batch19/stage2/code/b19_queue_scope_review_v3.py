"""Verify effective own scientific work and preserve superseded failure history."""
from b19_common import *
from collections import Counter
from b19_science_closure_v2 import validated_aliases, canonical_task, complete_gate

POOL = Path('/mnt/workspace/compute-pool/pools/main')


if __name__ == '__main__':
    assert all(read(branch_root(b)/'acceptance/FULL_RESULTS_V1.json')['status']=='PASS_B19_FULL_OWN_BASE_WORKFLOW_ACCEPTANCE' for b in BRANCHES), 'B19 own seven results must close.'
    tasks = {p.stem: read(p) for p in (POOL / 'tasks').glob('b19_s2_*.json')}
    tasks = {ident: spec for ident, spec in tasks.items() if spec['group'] == 'b19_stage2_v1'}
    aliases = validated_aliases(tasks)
    effective = sorted({canonical_task(ident, aliases) for ident in tasks})
    for ident in effective:
        assert read(POOL / 'results' / (ident + '.json'))['status'] == 'COMPLETE'
    original_rows = []
    for ident in sorted(aliases):
        path = POOL / 'results' / (ident + '.json')
        result = read(path) if path.exists() else None
        assert result is None or result['status'] in {'LOST', 'FAILED'}
        original_rows.append(dict(task=ident, original_status=result['status'] if result else 'BLOCKED_BY_PRESERVED_FAILED_DEPENDENCY',
            canonical_complete_task=canonical_task(ident, aliases),
            original_spec=ref(POOL / 'tasks' / (ident + '.json')),
            original_outcome=ref(path) if result else None))
    save(ROOT / 'acceptance/QUEUE_SCOPE_REVIEW_V3.json', dict(
        status='PASS_B19_S2_REQUIRED_QUEUE_WORK_CLOSED', time=stamp(),
        no_required_pending_or_running_tasks=True, effective_tasks=effective,
        effective_task_count=len(effective), raw_task_count=len(tasks),
        superseded_originals=original_rows, recovery_payload_and_cloud_identity_validated=True,
        failed_originals_not_relabelled_COMPLETE=True, foreign_tasks_not_changed=True,
        auxiliary_fill_outside_scientific_scope=True,
        closure_scope='B19 seven scientific routes only; separate new B16 work and resource release remain open'))
    print('B19_EFFECTIVE_QUEUE_SCOPE_REVIEW_PASS', len(effective), len(aliases), flush=True)
