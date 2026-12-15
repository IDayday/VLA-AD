"""Explicit first-wave recovery through the public submit API, after cloud death.

Never calls StopJob, resolve, drain or changes a worker/global control. It only
reuses committed feedback and submits unchanged own tasks with rewired IDs.
Run only after the primary agent verifies actual terminal instances and resolves
their old claims. A read-only graph proposal alone never authorizes this script.
"""
from b19_common import *
import argparse
import hashlib
import subprocess
from b19_release_nodes_v1 import TERMINAL
import b19_science_closure_v2 as closure

sys.path.insert(0, '/mnt/workspace/compute-pool')
from poollib.common import Pool
from poollib.queue import submit

POOL = Path('/mnt/workspace/compute-pool/pools/main')
DEST = ROOT / 'resources/replacement_nodes_v1/recovery_execution_v2'
SAME = ('argv', 'cwd', 'resources', 'environment', 'requires_status', 'labels',
        'required_paths', 'code_files', 'exclusive', 'stall_seconds', 'timeout_seconds')


def main(args):
    proposal_path, proofs_path = Path(args.plan), Path(args.terminal_proofs)
    assert proposal_path.resolve().is_relative_to(ROOT.resolve())
    assert proofs_path.resolve().is_relative_to(ROOT.resolve())
    proposal, proofs = read(proposal_path), read(proofs_path)
    assert proposal['status'] == 'READ_ONLY_RECOVERY_DEPENDENCY_PROPOSAL_NOT_SUBMITTED_NOT_A_FAILURE_CLAIM'
    roots, aliases = proposal['hypothetical_roots'], proposal['aliases']
    assert set(proofs) == set(roots)
    assert args.apply, 'Explicit --apply is required; use graph_plan_v1.py for a read-only proposal.'
    if closure.ALIAS_FILE.exists():
        current = read(closure.ALIAS_FILE)
        assert current['aliases'] == aliases, 'This first-wave tool cannot replace an existing different recovery graph.'
        closure.validated_aliases({p.stem: read(p) for p in (POOL / 'tasks').glob('b19_s2_*.json')})
        print('B19_FEEDBACK_RECOVERY_ALREADY_APPLIED', flush=True)
        return
    pool, old_specs, confirmed = Pool(POOL), {}, []
    allowed = {row['job'] for row in read(ROOT / 'resources/NODE_AUTHORIZATION_V1.json')['nodes']}
    for row in proposal['topological_rows']:
        ident = row['original_task']
        path = POOL / 'tasks' / (ident + '.json')
        assert ref(path) == row['original_specification'], ('stale_original_task_proposal', ident)
        spec = read(path)
        assert spec['group'] == 'b19_stage2_v1'
        old_specs[ident] = spec
        if ident in roots:
            assert '_feedback_rest_p' in ident, 'Only the preverified resumable feedback kernel is supported.'
            start = read(POOL / 'claims' / ident / 'STARTED.json')
            assert read(POOL / 'results' / (ident + '.json'))['status'] in {'LOST', 'FAILED'}
            proof_path = Path(proofs[ident])
            assert proof_path.resolve().is_relative_to(ROOT.resolve())
            cloud = read(proof_path)
            assert cloud['Status'] in TERMINAL and cloud['JobId'] in allowed
            assert start['owner']['instance_id'] == cloud['JobId']
            confirmed.append(dict(task=ident, terminal_cloud_identity=ref(proof_path)))
        else:
            assert not (POOL / 'claims' / ident / 'STARTED.json').exists()
            assert not (POOL / 'results' / (ident + '.json')).exists()
        assert row['proposed_after'] == [aliases.get(parent, parent) for parent in spec['after']]
        for portable, expected in spec['code_files'].items():
            assert sha(pool.resolve(portable)) == expected, ('frozen_source_changed', portable)
    stamp_id = hashlib.sha256(json.dumps(aliases, sort_keys=True).encode()).hexdigest()[:16]
    folder = DEST / stamp_id
    preflight = folder / 'ARCHIVE_PREFLIGHT_COMPLETE.json'
    provenance = dict(proposal=ref(proposal_path), terminal_proofs=ref(proofs_path), confirmed_roots=confirmed, recovery_executor=ref(Path(__file__)))
    if preflight.exists():
        assert read(preflight)['provenance'] == provenance
    else:
        assert not any((POOL / 'tasks' / (new + '.json')).exists() for new in aliases.values()), 'Existing new attempts need their retained preflight.'
        folder.mkdir(parents=True, exist_ok=True)
        for ident in roots:
            output = subprocess.run([sys.executable, '-u', '-B', str(ROOT / 'code/b19_feedback_recovery_inventory_v1.py'),
                '--task', ident, '--archive-orphans', '--cloud-terminal-proof', proofs[ident]],
                check=True, capture_output=True, text=True)
            save(folder / (ident + '_inventory_stdout.json'), dict(stdout=output.stdout, stderr=output.stderr))
        save(preflight, dict(status='PASS_TERMINAL_OWN_ROOTS_AND_ORPHAN_ARCHIVE_PREFLIGHT',
                            time=stamp(), provenance=provenance))
    new_records = []
    for row in proposal['topological_rows']:
        old, new = row['original_task'], row['proposed_task']
        spec = old_specs[old]
        path = POOL / 'tasks' / (new + '.json')
        if path.exists():
            actual = read(path)
        else:
            res = spec['resources']
            actual = submit(pool, spec['argv'], res['cpus'], res['memory_gb'], res['gpus'],
                ident=new, group=spec['group'], priority=(args.root_priority if old in roots else spec['priority']), cwd=spec['cwd'],
                environment=spec['environment'], after=row['proposed_after'], requires_status=spec['requires_status'],
                labels=spec['labels'], required_paths=spec['required_paths'], code_files=list(spec['code_files']),
                exclusive=spec['exclusive'], stall_seconds=spec['stall_seconds'], timeout_seconds=spec['timeout_seconds'])
        assert all(actual[key] == spec[key] for key in SAME)
        assert actual['after'] == row['proposed_after']
        record = ROOT / 'resources/submissions' / (new + '.json')
        entry = dict(id=new, original_task=old, actual_public_task_path=str(path),
                     immutable_scientific_payload_sha256=hashlib.sha256(json.dumps({key:actual[key] for key in SAME},sort_keys=True).encode()).hexdigest(),
                     recovery_root_scheduling_priority=args.root_priority if old in roots else None,
                     priority_is_scheduling_only_not_scientific_payload=True,
                     priority_may_be_managed_by_existing_own_priority_controller=True,
                     recovery_preflight=ref(preflight), scientific_payload_unchanged=True)
        if record.exists():
            assert read(record) == entry
        else:
            save(record, entry)
        new_records.append(entry)
    value = dict(status='APPLIED_OWN_TASK_RECOVERY_GRAPH_WITH_PRESERVED_ORIGINALS',
        time=stamp(), aliases=aliases, confirmed_roots=confirmed, provenance=provenance,
        preflight=ref(preflight), submitted_records=new_records,
        original_LOST_and_blocked_tasks_preserved=True, no_scientific_payload_or_budget_changes=True)
    candidate = folder / 'VALIDATED_CANDIDATE_ALIAS_GRAPH.json'
    if candidate.exists():
        assert read(candidate)['aliases'] == aliases
    else:
        save(candidate, value)
    default = closure.ALIAS_FILE
    try:
        closure.ALIAS_FILE = candidate
        closure.validated_aliases({p.stem: read(p) for p in (POOL / 'tasks').glob('b19_s2_*.json')})
    finally:
        closure.ALIAS_FILE = default
    save(default, read(candidate))
    print('B19_VERIFIED_FEEDBACK_RECOVERY_GRAPH_APPLIED', len(roots), len(aliases), str(default), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', required=True)
    parser.add_argument('--terminal-proofs', required=True)
    parser.add_argument('--root-priority', type=int, default=139, help='Resume partial roots before new rest feedback140; F118 and CPU99 remain ahead.')
    parser.add_argument('--apply', action='store_true')
    main(parser.parse_args())
