"""Dispatch only the two predeclared same-bank seeds after a recorded TUNE decision.

Preparing this file does not submit work.  Reuses the already accepted feedback
and teacher, and retains fresh, independent A3 and F initialization per seed.
"""
from s215_common_v1 import *
import subprocess

EXTRA = ROOT / 'S216_targeted_build'
GROUP = 'b16_s216_conditional_training_repeats_v1'


def main():
    decision_path = EXTRA / 'REPEAT_DECISION_V1.json'
    decision = read(decision_path)
    assert decision['status'] == 'OPEN_S216_TWO_DECLARED_TRAINING_REPEATS'
    assert decision['basis_population'] == 'TUNE'
    assert decision['ordinary_TEST_not_used_for_decision']
    assert decision['seeds'] == [20261026, 20261028]
    primary = EXTRA / 'ACCEPTANCE_V1.json'
    assert read(primary)['status'].startswith('PASS')
    preparation = read(EXTRA / 'optional_repeats/PREPARATION_V1.json')
    smoke = read(EXTRA / 'optional_repeats/DSW_ACCEPTANCE_V1.json')
    assert smoke['status'].startswith('PASS')
    tasks = []

    def submit(ident, gpu, cpu, mem, args, after, codes):
        command = ['/mnt/workspace/compute-pool/bin/pool', 'submit',
                   '--id', ident, '--group', GROUP, '--gpus', str(gpu),
                   '--cpus', str(cpu), '--mem-gb', str(mem),
                   '--priority', str(read(ROOT / 'resources/SYN_LOWEST_PRIORITY_V1.json')['priority']),
                   '--stall-seconds', '2400']
        for dep in after:
            command += ['--after', dep]
        for code in codes:
            command += ['--code', str(code)]
        result = json.loads(subprocess.check_output(
            command + ['--', '{python}', '-u', '-B'] + list(map(str, args)), text=True))
        save(ROOT / 'resources/tasks' / f'{ident}.json', result)
        tasks.append(ident)
        return ident

    code = [B16 / 'resources/TRAIN_BUILD.json', B16 / 'code/score_ddp.py']
    for entry in preparation['models']:
        path = entry['config']['path']
        assert ref(path) == entry['config']
        cfg = read(path)
        assert cfg['seed'] == entry['seed'] and cfg['S216_conditional_training_repeat']
        assert cfg['real_only_A3_and_F_training'] and cfg['synthetic_use'] == 'library construction only'
        prefix = f'b16_s216_S{cfg["seed"]}'
        train = submit(prefix + '_A_v1', 16, 96, 384,
                       [B16 / 'code/train_job.py', 'train', '--config', path],
                       ['b16_s216_bank_independent_accept_v2'], code)
        predict = submit(prefix + '_predict_v1', 16, 96, 384,
                         [B16 / 'code/train_job.py', 'predict', '--config', path], [train], code)
        scorer = submit(prefix + '_F_v1', 16, 96, 384,
                        [B16 / 'code/score_launch_v2.py', '--config', path], [predict], code)
        submit(prefix + '_accept_v1', 0, 12, 64,
               [ROOT / 'code/s216_repeat_accept_v1.py', '--config', path], [scorer],
               [B16 / 'code/accept_one_ablation.py', ROOT / 'code/s215_common_v1.py'])
    save(ROOT / 'resources/S216_REPEAT_TASK_GRAPH_V1.json', dict(
        status='SUBMITTED_TWO_S216_SAME_LIBRARY_FULL_TRAINING_REPEATS',
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(), group=GROUP,
        decision=ref(decision_path), primary=ref(primary), tasks=tasks,
        preparation=ref(EXTRA / 'optional_repeats/PREPARATION_V1.json'),
        fresh_A3_and_F=True, same_feedback_and_teacher=True, no_node_binding=True))
    print('S216_CONDITIONAL_REPEATS_SUBMITTED', len(tasks), flush=True)


if __name__ == '__main__':
    main()
