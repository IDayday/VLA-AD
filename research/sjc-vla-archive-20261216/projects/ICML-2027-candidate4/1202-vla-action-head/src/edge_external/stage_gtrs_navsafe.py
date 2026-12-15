"""Reserve the eligible GTRS reference evaluation after the ongoing NavSafe priority arm."""

from interleave_campaigns import NAV_SRC
from gtrs_teacher_navsafe import ADAPTER, ARM, CASES, FORMAL, LOCK, NAV, NATIVE, sha
from navsafe_runner import write
from promote_navsafe_balanced import task_file
from submit_campaign import HERE, SECOND_DLC, submit


def stage():
    existing = 'c4-e4-ungated-navsafe-full-native-v1'
    v2 = 'c4-e4-gtrs-three-students-navtest-v2-v1'
    entry = ['{python}', '-B', 'src/edge_external/gtrs_teacher_navsafe.py']
    sources = [HERE / path for path in dict.fromkeys((*NAV_SRC, *ADAPTER, 'gtrs_teacher_actor.py',
                 'navsafe_expert_comparison.py', 'navsafe_hard_reference.py', 'ungated_results.py'))]
    common = [NATIVE / 'B-eligible.json', LOCK, NAV / 'freeze.json']
    tasks = {}

    def add(label, args, after, gates, *, gpus=16):
        task = 'c4-e4-gtrs-navsafe-' + label
        path = task_file(task)
        if not path.is_file():
            submit(task, [*entry, *args], sources, gpus=gpus, priority=-15 if gpus else -21,
                   job=SECOND_DLC, deps=after, gates=[*common, *gates])
        tasks[task] = sha(path)
        return task

    gate = add('gate-v1', ['gate', CASES[0], '--arms', ARM], (v2, existing), (NAV / 'dsw-v1/matched-input-dsw.json',))
    audit = add('gate-native-v1', ['aggregate', 'gate'], (gate,), (), gpus=0)
    rollouts = []
    for index, name in enumerate(CASES[1:]):
        rollout = add(f'balanced-{index:02}-v1', ['balanced', name, '--shard', str(index)],
                      (audit,), (NAV / 'schedule.json', NAV / 'matched-gate/complete.json'))
        rollouts.append(rollout)
    add('full-native-v1', ['aggregate', 'full'], rollouts, (), gpus=0)
    write(FORMAL / 'navsafe-queue.json', {'after_official_navsim_v2': v2, 'after_ongoing_native_navsafe': existing,
                                        'tasks': tasks, 'new_arms': [ARM], 'result': str(NAV / 'matched-full/complete.json')})


if __name__ == '__main__':
    stage()
