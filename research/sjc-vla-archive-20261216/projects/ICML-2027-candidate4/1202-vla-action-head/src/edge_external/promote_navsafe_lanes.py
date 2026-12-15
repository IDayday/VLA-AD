"""Promote only unclaimed NavSafe science to a verified two-lane scheduler."""

from datetime import datetime, timezone
import os
from pathlib import Path
from time import sleep

from interleave_campaigns import NAV, NAV_AGG, NAV_SRC, RUNTIME, TASK, read, sha, write
from local_c4_entry import ADAPTER, ARMS
from navsafe_16card_lanes import OUTPUT, PLAN
from prioritize_navsafe import READY as PLAN_TASKS
from promote_navsafe_balanced import SPECS, copy_exact, task_file, unclaimed
from stage_navsafe_expert import STAGE as EXPERT_TASKS
from submit_campaign import BASELINE, DLC, HERE, SECOND_DLC, submit


GATE = 'c4-e4-navsafe-two-lane-physical-v1'
LOCAL_AGG = 'c4-e4-lc-navsafe-aggregate-v1-navprio'
EXPERT_AGG = 'c4-e4-navsafe-expert-matched-aggregate-v1'
DEST = RUNTIME / 'navsafe-two-lane-promotion.json'
ARCHIVE = TASK / 'records/edge-cluster/edge-external-navsafe-two-lane-production-archive'


def frozen_tasks():
    current = read(PLAN_TASKS)['tasks']
    expert = read(EXPERT_TASKS)['tasks']
    definitions = {}
    for index in (1, 3):
        name = f'c4-e4-navsafe-paired-interleave-{index:02}-v3-navprio'
        definitions[name] = index, NAV / f'paired-interleave-{index:02}-v3', BASELINE, NAV_AGG, current[name]['task_sha256']
    for index in range(4):
        gate = f'c4-e4-lc-navsafe-balanced-shard-{index:02}-v1-navprio'
        definitions[gate] = index, NAV / 'local-consensus' / f'balanced-shard-{index:02}-v1', ARMS, LOCAL_AGG, current[gate]['task_sha256']
        name = f'expert-matched-balanced-{index:02}-v1'
        task = f'c4-e4-navsafe-{name}'
        definitions[task] = index, NAV / name, ('expert',), EXPERT_AGG, expert[task]['sha256']
    return definitions, {NAV_AGG: current[NAV_AGG]['task_sha256'], LOCAL_AGG: current[LOCAL_AGG]['task_sha256'],
                         EXPERT_AGG: expert[EXPERT_AGG]['sha256']}


def promote():
    proof = OUTPUT / 'accepted.json'
    if not proof.is_file():
        print('Native NavSafe single-lane production retained at this throughput decision')
        return
    result = read(proof)
    if (result['status'] != 'NAVSAFE_PHYSICAL_TWO_LANES_EQUIVALENT_FASTER' or not result['same_outputs']
            or result['full_scenes'] != 32 or len(result['devices']) != 16 or result['speedup'] <= 1
            or result['plan_sha256'] != sha(PLAN) or set(result['arms']) != {*BASELINE, *ARMS, 'expert'}):
        raise ValueError('No physical numerical-equivalence and throughput proof for every NavSafe actor')
    available, aggregate_signatures = frozen_tasks()
    eligible = {ident: spec for ident, spec in available.items() if unclaimed(ident) and not spec[1].exists() and unclaimed(spec[3])}
    if not eligible:
        print('Every eligible NavSafe scope was already assigned to its original lane setup')
        return
    original_signatures = {ident: spec[-1] for ident, spec in eligible.items()}
    original_signatures.update({spec[3]: aggregate_signatures[spec[3]] for spec in eligible.values()})
    old = {ident: read(task_file(ident)) for ident in original_signatures}
    if DEST.exists() or any(old[ident]['group'] != 'c4-vla1202-edge' or sha(task_file(ident)) != sig
                            or sha(SPECS / f'{ident}.json') != sig for ident, sig in original_signatures.items()):
        raise ValueError('Existing project task metadata changed before two-lane deployment')
    ARCHIVE.mkdir(exist_ok=False)
    new, staged = {}, []
    workspace = str(TASK.parents[1])

    def archive(ident):
        if not unclaimed(ident) or sha(task_file(ident)) != original_signatures[ident]:
            raise ValueError(f'Skip an unexpectedly claimed NavSafe scope: {ident}')
        os.rename(task_file(ident), ARCHIVE / f'{ident}.json')

    def register(original, ident, command, sources, deps):
        spec = old[original]
        binding, = [path.rsplit('/', 1)[-1] for path in spec['required_paths'] if path.rsplit('/', 1)[-1] in (DLC, SECOND_DLC)]
        inputs = [Path(path) for path in spec['required_paths'] if Path(path).is_relative_to(TASK)]
        submit(ident, command, sources, gpus=spec['resources']['gpus'], priority=spec['priority'], job=binding,
               deps=deps, gates=[DEST, proof, *inputs])
        staged.append(ident)

    try:
        gpu_sources = [HERE/name for name in dict.fromkeys((*NAV_SRC, *ADAPTER, 'navsafe_balanced_lanes.py',
                                                           'navsafe_16card_lanes.py', 'throughput_navsafe.py'))]
        for ident, (index, result_dir, arms, _, _) in eligible.items():
            suffix = ['--local'] if arms == ARMS else []
            replacement = ident + '-lanes'
            register(ident, replacement, ['{python}', '-B', 'src/edge_external/navsafe_balanced_lanes.py',
                                          result_dir.name, '--shard', index, '--arms', *arms, *suffix], gpu_sources, [*old[ident]['after'], GATE])
            new[ident] = replacement
        for ident in new:
            if unclaimed(ident) and not eligible[ident][1].exists():
                archive(ident)
        sleep(8)
        for ident in tuple(new):
            old_path = ARCHIVE / f'{ident}.json'
            if not old_path.is_file() or not unclaimed(ident) or eligible[ident][1].exists():
                if old_path.is_file() and not task_file(ident).exists():
                    copy_exact(old_path, task_file(ident))
                target = new.pop(ident)
                os.rename(task_file(target), ARCHIVE / f'{target}.superseded.json')
                staged.remove(target)
        for aggregate in sorted({eligible[ident][3] for ident in new}):
            spec = old[aggregate]
            archive(aggregate)
            command = [arg.replace('{workspace}', workspace) for arg in spec['argv'][spec['argv'].index('--') + 1:]]
            codes = [Path(path.replace('{workspace}', workspace)) for path in spec['code_files'] if '/src/edge_external/' in path]
            register(aggregate, aggregate, command, codes, [new.get(ident, ident) for ident in spec['after']])
        archived = {ident: sha(ARCHIVE / f'{ident}.json') for ident in original_signatures if (ARCHIVE/f'{ident}.json').is_file()}
        if any(original_signatures[ident] != digest for ident, digest in archived.items()):
            raise ValueError('Original physical-science scheduling bytes did not survive the archive')
        receipt = {'registered_utc': datetime.now(timezone.utc).isoformat(), 'replacements': new, 'physical_proof_sha256': sha(proof),
                   'previous_spec_sha256': archived, 'replacement_spec_sha256': {ident: sha(task_file(ident)) for ident in staged}}
        write(ARCHIVE / 'receipt.json', receipt)
        write(DEST, receipt)
        print(DEST)
    except BaseException:
        for ident in reversed(staged):
            if not unclaimed(ident):
                raise RuntimeError(f'Preserve any unexpectedly active NavSafe lane assignment: {ident}')
            os.rename(task_file(ident), ARCHIVE / f'{ident}.cancelled.json')
        for ident, expected in original_signatures.items():
            path = ARCHIVE / f'{ident}.json'
            if path.is_file() and not task_file(ident).exists() and sha(path) == expected:
                copy_exact(path, task_file(ident))
                copy_exact(path, SPECS / f'{ident}.json')
        raise


if __name__ == '__main__':
    promote()
