"""Schedule the frozen local-consensus pair after the primary external and HUGSIM results."""

from datetime import datetime, timezone
import os
from pathlib import Path

from interleave_campaigns import ALPA_AGG, NAV_AGG, RUNTIME, TASK, read, sha, write
from local_consensus_queue import CAMPAIGN
from promote_navsafe_balanced import SPECS, copy_exact, task_file, unclaimed
from submit_campaign import submit


ARCHIVE = TASK / 'records/edge-cluster/edge-external-local-consensus-priority-archive'
PRIORITY = RUNTIME / 'local-consensus-priority.json'
HUG_RECEIPT = TASK / 'records/edge-cluster/hugsim-main-comparison-priority.json'


def main():
    earlier = read(CAMPAIGN)
    hug = read(HUG_RECEIPT)
    necessary = sorted(row['replacement'] for row in hug['replacements'].values())
    if len(set(necessary)) != 4 or any(not task_file(ident).is_file() for ident in necessary):
        raise ValueError('Need the four actual registered corrected-heading comparisons')
    order = [ALPA_AGG, NAV_AGG, *necessary]
    current = {ident: read(task_file(ident)) for ident in earlier['tasks']}
    signatures = {ident: sha(task_file(ident)) for ident in current}
    new_names = {ident: ident + '-p12' for ident in current}
    if (len(current) != 25 or PRIORITY.exists() or any(not unclaimed(ident) or task_file(new_names[ident]).exists()
             or signatures[ident] != sha(SPECS / f'{ident}.json') or signatures[ident] != earlier['tasks'][ident]['sha256']
             or current[ident]['group'] != 'c4-vla1202-edge' for ident in current)):
        raise ValueError('The local-consensus comparison is already assigned or has changed since freezing')

    ARCHIVE.mkdir(exist_ok=False)
    staged = []
    setup = {}
    workspace = str(TASK.parents[1])
    try:
        for ident, old in current.items():
            new = new_names[ident]
            job = earlier['tasks'][ident]['job']
            command = [arg.replace('{workspace}', workspace) for arg in old['argv'][old['argv'].index('--') + 1:]]
            original_dependencies = old['after']
            parents = [new_names.get(name, name) for name in original_dependencies]
            if ident in ('c4-e4-lc-alpa-gate-v1', 'c4-e4-lc-navsafe-gate-v1'):
                parents.extend(order)
            paths = [Path(path.replace('{workspace}', workspace)) for path in old['code_files'] if '/src/edge_external/' in path]
            gates = [Path(path) for path in old['required_paths'] if Path(path).is_relative_to(TASK)]
            submit(new, command, paths, gpus=old['resources']['gpus'], priority=-12, job=job, deps=parents, gates=[PRIORITY, *gates])
            staged.append(new)
            setup[new] = {'job': job, 'sha256': sha(task_file(new)), 'old_sha256': signatures[ident], 'original': ident,
                          'priority': -12, 'depends_on': parents}
        for ident in current:
            if not unclaimed(ident) or sha(task_file(ident)) != signatures[ident]:
                raise ValueError(f'Leave any newly assigned task intact: {ident}')
            os.rename(task_file(ident), ARCHIVE / f'{ident}.json')
        if any(sha(ARCHIVE / f'{ident}.json') != signature for ident, signature in signatures.items()):
            raise ValueError('Unclaimed local-consensus queue archive changed')
        data = {'registered_utc': datetime.now(timezone.utc).isoformat(), 'tasks': setup, 'additional_gate_prerequisites': order,
                'unchanged_original_campaign_sha256': sha(CAMPAIGN), 'hug_priority_receipt_sha256': sha(HUG_RECEIPT),
                'official_populations': earlier['official_populations'], 'arms': earlier['arms'], 'original_specs_sha256': signatures}
        write(ARCHIVE / 'receipt.json', data)
        write(PRIORITY, data)
        print(PRIORITY)
    except BaseException:
        for ident in reversed(staged):
            if not unclaimed(ident):
                raise RuntimeError(f'Do not remove an unexpectedly claimed task: {ident}')
            os.rename(task_file(ident), ARCHIVE / f'{ident}.cancelled.json')
        for ident in current:
            source = ARCHIVE / f'{ident}.json'
            if source.is_file() and not task_file(ident).exists() and sha(source) == signatures[ident]:
                copy_exact(source, task_file(ident))
        raise


if __name__ == '__main__':
    main()
