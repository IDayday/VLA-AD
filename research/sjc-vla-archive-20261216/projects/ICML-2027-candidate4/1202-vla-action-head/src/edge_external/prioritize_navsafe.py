"""Make the verified NavSafe campaigns runnable ahead of lower-priority external work."""

from datetime import datetime, timezone
import os
from pathlib import Path

from interleave_campaigns import NAV, NAV_AGG, NAV_SRC, RELEASE, RUNTIME, TASK, read, sha, write
from reprioritize_local_consensus import PRIORITY as LOCAL_PREVIOUS
from promote_navsafe_balanced import SPECS, copy_exact, task_file, unclaimed
from submit_campaign import DLC, HERE, SECOND_DLC, submit


ARCHIVE = TASK / 'records/edge-cluster/edge-external-navsafe-priority-archive'
READY = RUNTIME / 'navsafe-priority.json'
LOCAL_GATE = 'c4-e4-lc-navsafe-gate-v1-p12'
LOCAL_SHARDS = [f'c4-e4-lc-navsafe-balanced-shard-{i:02}-v1-p12' for i in range(4)]
LOCAL_AGG = 'c4-e4-lc-navsafe-aggregate-v1-p12'
OLD_SHARDS = [f'c4-e4-navsafe-paired-interleave-{i:02}-v3' for i in (1, 3)]


def main():
    original = [LOCAL_GATE, *LOCAL_SHARDS, LOCAL_AGG, *OLD_SHARDS, NAV_AGG]
    local_scope, old_scope = read(LOCAL_PREVIOUS), read(RELEASE)
    expected = {ident: local_scope['tasks'][ident]['sha256'] if ident in local_scope['tasks'] else old_scope['new_specs_sha256'][ident]
                for ident in original}
    old = {ident: read(task_file(ident)) for ident in original}
    if READY.exists() or any(not unclaimed(ident) or sha(task_file(ident)) != sig or sha(SPECS / f'{ident}.json') != sig
                            for ident, sig in expected.items()):
        raise ValueError('Leave already acquired NavSafe rollouts untouched')
    if any(old[ident]['group'] != 'c4-vla1202-edge' for ident in original):
        raise ValueError('The NavSafe schedule may only touch these project-owned definitions')
    steps = {ident: ident.removesuffix('-p12') + '-navprio' for ident in [LOCAL_GATE, *LOCAL_SHARDS, LOCAL_AGG]}
    steps.update({ident: ident + '-navprio' for ident in OLD_SHARDS})
    steps[NAV_AGG] = NAV_AGG
    ARCHIVE.mkdir(exist_ok=False)
    staged = []
    published = {}
    workspace = str(TASK.parents[1])

    def specification(ident, priority, *, after=None):
        spec = old[ident]
        command = [x.replace('{workspace}', workspace) for x in spec['argv'][spec['argv'].index('--') + 1:]]
        binding, = [value.rsplit('/', 1)[-1] for value in spec['required_paths'] if value.rsplit('/', 1)[-1] in (DLC, SECOND_DLC)]
        paths = [Path(x.replace('{workspace}', workspace)) for x in spec['code_files'] if '/src/edge_external/' in x]
        deps = [steps.get(dep, dep) for dep in spec['after']] if after is None else after
        inputs = [Path(x) for x in spec['required_paths'] if Path(x).is_relative_to(TASK) and x != str(LOCAL_PREVIOUS)]
        dest = steps[ident]
        submit(dest, command, paths, gpus=spec['resources']['gpus'], priority=priority, job=binding, deps=deps, gates=[READY, *inputs])
        staged.append(dest)
        published[dest] = {'job': binding, 'priority': priority, 'after': deps, 'old': ident, 'task_sha256': sha(task_file(dest))}

    try:
        specification(LOCAL_GATE, -18, after=[])
        specification(OLD_SHARDS[1], -16)
        specification(OLD_SHARDS[0], -15)
        for i, ident in enumerate(LOCAL_SHARDS):
            specification(ident, -16 if i < 2 else -15)
        specification(LOCAL_AGG, -16)
        for ident in original:
            if not unclaimed(ident) or sha(task_file(ident)) != expected[ident]:
                raise ValueError(f'NavSafe task changed before archival: {ident}')
            os.rename(task_file(ident), ARCHIVE / f'{ident}.json')
        specification(NAV_AGG, -16)
        if any(sha(ARCHIVE / f'{ident}.json') != sig for ident, sig in expected.items()):
            raise ValueError('Original NavSafe task bytes did not survive the archive')
        data = {'registered_utc': datetime.now(timezone.utc).isoformat(), 'reserved_navsafe_job': SECOND_DLC,
                'other_job_allows_earlier_hugsim': DLC, 'original_specs_sha256': expected, 'tasks': published,
                'gate_dependencies_removed': old[LOCAL_GATE]['after'], 'unchanged_old_manifest_sha256': sha(RELEASE),
                'unchanged_local_manifest_sha256': sha(LOCAL_PREVIOUS), 'navsafe_population_per_arm': 280}
        write(ARCHIVE / 'receipt.json', data)
        write(READY, data)
        print(READY)
    except BaseException:
        for ident in reversed(staged):
            if not unclaimed(ident):
                raise RuntimeError(f'Newly acquired NavSafe task must remain on its node: {ident}')
            os.rename(task_file(ident), ARCHIVE / f'{ident}.not-activated.json')
        for ident in original:
            src = ARCHIVE / f'{ident}.json'
            if src.is_file() and not task_file(ident).exists() and sha(src) == expected[ident]:
                copy_exact(src, task_file(ident))
                copy_exact(src, SPECS / f'{ident}.json')
        raise


if __name__ == '__main__':
    main()
