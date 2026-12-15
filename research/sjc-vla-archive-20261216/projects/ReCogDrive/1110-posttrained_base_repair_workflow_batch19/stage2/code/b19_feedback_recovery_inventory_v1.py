"""Inventory one feedback shard; archive only confirmed-dead uncommitted files."""
from b19_common import *
import argparse
import shutil
from b19_release_nodes_v1 import TERMINAL

POOL = Path('/mnt/workspace/compute-pool/pools/main')
RECOVERY = ROOT / 'resources/replacement_nodes_v1/recovery_preparation'


def arguments(task):
    assert task['group'] == 'b19_stage2_v1' and task['id'].startswith('b19_s2_')
    argv = task['argv']
    assert any(Path(value).name == 'b19_feedback_v1.py' for value in argv)
    assert 'pool' in argv
    def option(name, default=None):
        return argv[argv.index(name) + 1] if name in argv else default
    branch, scope, subset = option('--branch'), option('--scope', 'formal'), option('--subset', 'all')
    assert branch in BRANCHES and scope == 'formal' and subset in {'all', 'teacher', 'rest'}
    return branch, scope, subset, int(option('--pool', 0)), int(option('--world', 768))


def main(args):
    spec_path = POOL / 'tasks' / (args.task + '.json')
    spec = read(spec_path)
    branch, scope, subset, pool, world = arguments(spec)
    root = branch_root(branch)
    manifest = read(root / 'resources/FEEDBACK_CASES.json')
    cases = manifest['cases']
    assert len(cases) == 115434
    teachers = manifest['teacher32']
    teacher_set = set(teachers)
    indices = (teachers if subset == 'teacher' else
               [index for index in range(115434) if index not in teacher_set] if subset == 'rest' else
               list(range(115434)))
    assigned = [index for rank in range(pool * 64, pool * 64 + 64) for index in indices[rank::world]]
    assert len(set(assigned)) == len(assigned) and pool * 64 + 64 <= world
    completed, missing, orphans = [], [], []
    for index in assigned:
        case = cases[index]
        folder = root / 'feedback/K32' / scope / 'cases' / case['token']
        complete = folder / 'COMPLETE.json'
        if complete.exists():
            completed.append(index)
            continue
        missing.append(index)
        files = ([folder / 'OUTPUTS.npz'] if (folder / 'OUTPUTS.npz').exists() else [])
        if folder.exists():
            files += sorted(folder.glob('OUTPUTS.npz.*.tmp'))
            files += sorted(folder.glob('COMPLETE.json.*.tmp'))
        for path in files:
            orphans.append(dict(index=index, token=case['token'], path=str(path), bytes=path.stat().st_size))
    proof, archived = None, []
    if args.archive_orphans:
        assert args.cloud_terminal_proof, 'A cloud terminal identity proof is mandatory'
        assert Path(args.cloud_terminal_proof).resolve().is_relative_to(ROOT.resolve())
        state = read(args.cloud_terminal_proof)
        assert state['Status'] in TERMINAL
        started = read(POOL / 'claims' / args.task / 'STARTED.json')
        assert started['owner']['node'] == state['JobId'] + '-master-0'
        result = read(POOL / 'results' / (args.task + '.json'))
        assert result['status'] in {'LOST', 'FAILED', 'INVALID'}
        # This first-attempt tool intentionally refuses other started attempts
        # of the same shard. Their process ownership requires separate review.
        for path in (POOL / 'tasks').glob('b19_s2_' + branch.lower() + '_*.json'):
            other = read(path)
            if other['id'] == args.task:
                continue
            try:
                same = arguments(other) == (branch, scope, subset, pool, world)
            except (AssertionError, ValueError):
                same = False
            assert not (same and (POOL / 'claims' / other['id'] / 'STARTED.json').exists()), (
                'another_started_attempt_requires_its_own_cloud_owner_review', other['id'])
        proof = ref(args.cloud_terminal_proof)
        archive = root / 'recovery/orphans' / args.task / datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')
        for item in orphans:
            source = Path(item['path'])
            assert not (source.parent / 'COMPLETE.json').exists()
            destination = archive / item['token'] / source.name
            assert source.resolve().is_relative_to(root.resolve())
            assert destination.resolve().is_relative_to(root.resolve())
            assert not destination.exists()
            before = ref(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            save(destination.with_name(destination.name + '.MOVE_INTENT.json'), dict(
                status='OWN_CONFIRMED_DEAD_UNCOMMITTED_FILE_ARCHIVE_INTENT', time=stamp(),
                task=args.task, source=before, destination=str(destination), terminal_identity=proof))
            shutil.move(str(source), str(destination))
            assert ref(destination)['sha256'] == before['sha256']
            save(destination.with_name(destination.name + '.MOVED.json'), dict(
                status='PASS_ORPHAN_BYTES_PRESERVED_NOT_OVERWRITTEN', time=stamp(),
                source=before, destination=ref(destination)))
            archived.append(dict(source=before, destination=ref(destination), bytes=item['bytes']))
    label = 'archived_orphans' if args.archive_orphans else 'readonly_inventory'
    output = RECOVERY / 'inventories' / (args.task + '_' + label + '_' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S') + '.json')
    save(output, dict(status='PASS_OWN_SHARD_RECOVERY_INVENTORY_NOT_A_FULL_POPULATION_ACCEPTANCE',
        time=stamp(), task=args.task, specification=ref(spec_path), branch=branch, scope=scope,
        subset=subset, pool=pool, world=world, assigned_cases=len(assigned),
        completed_case_markers=len(completed), missing_case_markers=len(missing),
        missing_global_indices=missing, uncommitted_files=orphans, archived_files=archived,
        confirmed_terminal_cloud_identity=proof,
        valid_completed_cases_never_moved_or_overwritten=True,
        assignment_is_exact_frozen_worker_rank_partition=True,
        existing_complete_markers_not_substituted_for_fresh_full_merge_and_scientific_acceptance=True,
        no_pool_retry_or_dependency_changes_performed=True))
    print('B19_FEEDBACK_RECOVERY_INVENTORY ' + json.dumps(dict(task=args.task,
        assigned=len(assigned), complete=len(completed), missing=len(missing), orphan_files=len(orphans),
        archived_files=len(archived), evidence=str(output))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', required=True)
    parser.add_argument('--archive-orphans', action='store_true')
    parser.add_argument('--cloud-terminal-proof')
    main(parser.parse_args())
