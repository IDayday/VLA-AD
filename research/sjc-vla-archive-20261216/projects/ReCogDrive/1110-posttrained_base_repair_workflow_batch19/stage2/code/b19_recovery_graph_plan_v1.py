"""Read-only proposed dependency rewiring; never submits or resolves tasks."""
from b19_common import *
import argparse
sys.path.insert(0, '/mnt/workspace/compute-pool')
from poollib.common import Pool

POOL = Path('/mnt/workspace/compute-pool/pools/main')
DEST = ROOT / 'resources/replacement_nodes_v1/recovery_preparation/dependency_plans'


def main(args):
    pool = Pool(POOL)
    tasks = {path.stem: read(path) for path in (POOL / 'tasks').glob('b19_s2_*.json')}
    tasks = {ident: task for ident, task in tasks.items() if task['group'] == 'b19_stage2_v1'}
    assert args.roots and set(args.roots) <= set(tasks)
    affected = set(args.roots)
    while True:
        added = {ident for ident, task in tasks.items() if affected.intersection(task['after'])}
        if added <= affected:
            break
        affected |= added
    remaining = set(affected)
    ordered = []
    while remaining:
        ready = sorted(ident for ident in remaining if not (set(tasks[ident]['after']) & remaining))
        assert ready, 'Unexpected dependency cycle'
        ordered.extend(ready)
        remaining -= set(ready)
    aliases = {ident: ident + '_' + args.suffix for ident in ordered}
    assert len(set(aliases.values())) == len(aliases)
    assert all(len(ident) <= 128 for ident in aliases.values())
    rows, hashes = [], {}
    for ident in ordered:
        task = tasks[ident]
        result = POOL / 'results' / (ident + '.json')
        start = POOL / 'claims' / ident / 'STARTED.json'
        state = read(result)['status'] if result.exists() else 'RUNNING' if start.exists() else 'NOT_STARTED'
        for portable, expected in task['code_files'].items():
            actual = Path(pool.resolve(portable))
            if str(actual) not in hashes:
                hashes[str(actual)] = sha(actual)
            assert hashes[str(actual)] == expected, ('frozen_source_changed', portable)
        proposed_after = [aliases.get(parent, parent) for parent in task['after']]
        assert ident not in proposed_after and aliases[ident] not in proposed_after
        rows.append(dict(original_task=ident, proposed_task=aliases[ident], current_observed_state=state,
            original_specification=ref(POOL / 'tasks' / (ident + '.json')),
            original_after=task['after'], proposed_after=proposed_after,
            resources=task['resources'], original_priority=task['priority'],
            original_result=ref(result) if result.exists() else None,
            original_start=ref(start) if start.exists() else None,
            original_argv=task['argv'], fixed_output_directory_reentrancy_not_assumed=True))
    output = DEST / ('proposal_' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S') + '.json')
    save(output, dict(status='READ_ONLY_RECOVERY_DEPENDENCY_PROPOSAL_NOT_SUBMITTED_NOT_A_FAILURE_CLAIM',
        time=stamp(), hypothetical_roots=args.roots, aliases=aliases, topological_rows=rows,
        frozen_source_files_checked=len(hashes), source_hashes=hashes,
        already_complete_nodes_in_affected_proposal=[row['original_task'] for row in rows if row['current_observed_state'] == 'COMPLETE'],
        requires_actual_terminal_cloud_identity_and_public_LOST_resolution_before_any_retry=True,
        original_failed_tasks_and_receipts_must_be_retained=True,
        status_file_dependencies_remain_unchanged_when_their_declared_output_identity_is_unchanged=True,
        resource_limits_training_budgets_models_data_and_noise_not_modified=True,
        public_retry_alone_does_not_rewire_descendants=True,
        no_queue_node_cloud_or_scientific_output_mutations=True))
    print('B19_RECOVERY_GRAPH_PROPOSAL ' + json.dumps(dict(roots=args.roots, affected_tasks=len(rows),
        frozen_sources_checked=len(hashes), evidence=str(output))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--roots', nargs='+', required=True)
    parser.add_argument('--suffix', default='replacement_attempt1')
    main(parser.parse_args())
