"""Reuse the high-priority native-expert receipts in the low-priority teacher panel."""

from datetime import datetime, timezone
import os

from interleave_campaigns import NAV_AGG, NAV_SRC, TASK, read, sha, write
from navsafe_expert_comparison import EXPERT_NAMES
from navsafe_runner import ROOT
from promote_navsafe_balanced import SPECS, copy_exact, task_file, unclaimed
from stage_navsafe_expert import STAGE
from submit_campaign import BASELINE, DLC, HERE, SECOND_DLC, submit


ARCHIVE = TASK / 'records/edge-cluster/edge-external-navsafe-expert-reuse-archive'
READY = ARCHIVE / 'receipt.json'


def main():
    expert = read(STAGE)
    ref_complete = 'c4-e4-navsafe-expert-matched-aggregate-v1'
    if ref_complete not in expert['tasks'] or expert['same_camera_physics_freeze_sha256'] != sha(ROOT / 'freeze.json'):
        raise ValueError('The reused native expert must have the unchanged NavSafe physical and camera protocol')
    originals = ['c4-e4-navsafe-extra-gate-v1', *(f'c4-e4-navsafe-extra-shard-{i:02}-v1' for i in range(8)),
                 'c4-e4-navsafe-extra-aggregate-v2']
    digests = {ident: sha(task_file(ident)) for ident in originals}
    if any(not unclaimed(ident) or sha(SPECS / f'{ident}.json') != digest
           or read(task_file(ident))['group'] != 'c4-vla1202-edge' for ident, digest in digests.items()):
        raise ValueError('Do not replace a supplemental job that is already assigned or changed')
    ARCHIVE.mkdir(exist_ok=False)
    staged = []
    command = ['{python}', '-B', 'src/edge_external/navsafe_runner.py']
    codes = [HERE / name for name in NAV_SRC]

    def put(name, args, gpus, priority, job, dependencies, inputs=()):
        ident = 'c4-e4-navsafe-' + name
        submit(ident, args, codes, gpus=gpus, priority=priority, job=job, deps=dependencies, gates=[READY, *inputs])
        staged.append(ident)
        return ident

    teacher = 'teacher-native-soft-mix'
    try:
        name = 'teacher-matched-gate-v2'
        gate = put(name, [*command, 'gate', name, '--arms', teacher], 16, 12, DLC, [NAV_AGG],
                   [ROOT / 'freeze.json', ROOT / 'paired-aggregate-v1/complete.json'])
        tasks, batches = [gate], [name]
        for i in range(8):
            name = f'teacher-matched-shard-{i:02}-v2'
            tasks.append(put(name, [*command, 'full', name, '--shard', i, '--shards', 8, '--arms', teacher],
                             16, 13, DLC if i < 4 else SECOND_DLC, [gate], [ROOT / batches[0] / 'accepted.json']))
            batches.append(name)
        old_pair = ['paired-gate-v1', *(f'paired-interleave-{i:02}-v3' for i in range(4))]
        results = [*old_pair, *batches, *EXPERT_NAMES]
        put('extra-aggregate-v3', [*command, 'aggregate', 'extra-aggregate-v3', '--arms', *BASELINE, teacher, 'expert',
                                  '--batches', *results], 0, 14, DLC, [NAV_AGG, *tasks, ref_complete])
        for ident in originals:
            path = task_file(ident)
            if not unclaimed(ident) or sha(path) != digests[ident]:
                raise ValueError(f'Keep the original assignment {ident} intact')
            os.rename(path, ARCHIVE / f'{ident}.json')
        if any(sha(ARCHIVE / f'{ident}.json') != value for ident, value in digests.items()):
            raise ValueError('Did not preserve the original supplemental task bytes')
        write(READY, {'registered_utc': datetime.now(timezone.utc).isoformat(), 'native_expert_task': ref_complete,
                      'native_expert_campaign_sha256': sha(STAGE), 'unchanged_priorities': [12, 13, 14],
                      'original_specs_sha256': digests, 'replacement_specs_sha256': {i: sha(task_file(i)) for i in staged}})
    except BaseException:
        for ident in reversed(staged):
            if not unclaimed(ident):
                raise RuntimeError(f'New supplemental assignment unexpectedly started: {ident}')
            os.rename(task_file(ident), ARCHIVE / f'{ident}.cancelled.json')
        for ident in originals:
            old = ARCHIVE / f'{ident}.json'
            if old.is_file() and not task_file(ident).exists() and sha(old) == digests[ident]:
                copy_exact(old, task_file(ident))
        raise
    print(READY)


if __name__ == '__main__':
    main()
