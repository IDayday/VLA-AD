"""Submit ready Stage2 scorer and CPU geometry after DSW acceptance."""
from pathlib import Path
import json
import subprocess
from s201_actual_matching_v1 import read, ref, save

ROOT = Path(__file__).resolve().parents[1]
B16 = ROOT.parent
POOL = '/mnt/workspace/compute-pool/bin/pool'
GROUP = 'b16_s2_first_ready_v1'


def submit(ident, gpus, cpus, memory, priority, parents, argv, requirements=(), codes=()):
    command = [POOL, 'submit', '--id', ident, '--group', GROUP,
               '--gpus', str(gpus), '--cpus', str(cpus), '--mem-gb', str(memory),
               '--priority', str(priority), '--stall-seconds', '1800']
    for parent in parents:
        command += ['--after', parent]
    for path, status in requirements:
        command += ['--require-status', str(path) + '=' + status]
    for path in codes:
        command += ['--code', str(path)]
    task = json.loads(subprocess.check_output(command + ['--'] + list(map(str, argv)), text=True))
    save(ROOT / 'resources/tasks' / (ident + '.json'), task)
    return ident


def main():
    assert read(ROOT / 'resources/S2_01_DSW_GATE_V1.json')['status'] == 'PASS_B16_S2_ACTUAL_MATCHED_F_DSW'
    assert read(ROOT / 'resources/S206_smoke/COMPLETE.json')['status'] == 'PASS_B16_S2_BOOTSTRAP_DSW_MATH'
    config = ROOT / 'configs/S2_01_ACTUAL_FIXED.json'
    script = ROOT / 'code/s201_actual_matching_v1.py'
    codes = [script, ROOT / 'code/s201_accept_v1.py', ROOT / 'resources/EXECUTION_SCOPE_V2.json',
             B16 / 'code/score_ddp.py', B16 / 'code/score_launch_v2.py',
             B16 / 'resources/TRAIN_BUILD.json', B16 / 'frozen/train_v1/b13_common.py',
             B16 / 'frozen/train_v1/b13_v2_policy_math.py']
    real = submit('b16_s2_01_actual_F_real16_v1', 16, 96, 384, 130, [],
                  ['{python}', '-u', '-B', B16 / 'code/score_launch_v2.py',
                   '--config', config, '--scope', 'real16', '--steps', '2'],
                  [(ROOT / 'resources/S2_01_DSW_GATE_V1.json', 'PASS_B16_S2_ACTUAL_MATCHED_F_DSW')], codes)
    gate = submit('b16_s2_01_actual_F_real16_accept_v1', 0, 8, 48, 128, [real],
                  ['{python}', '-u', '-B', script, 'real16_gate'], codes=codes)
    formal = submit('b16_s2_01_actual_F_formal_v1', 16, 96, 384, 132, [gate],
                    ['{python}', '-u', '-B', B16 / 'code/score_launch_v2.py', '--config', config],
                    [(ROOT / 'resources/S2_01_REAL16_GATE_V1.json', 'PASS_B16_S2_ACTUAL_MATCHED_F_REAL16')], codes)
    accept = submit('b16_s2_01_actual_F_independent_accept_v1', 0, 8, 64, 128, [formal],
                    ['{python}', '-u', '-B', ROOT / 'code/s201_accept_v1.py'], codes=codes)
    bootstrap = submit('b16_s2_06_session_bootstrap64_v1', 0, 8, 32, 140, [],
                       ['{python}', '-u', '-B', ROOT / 'code/s206_bootstrap_geometry_v1.py'],
                       [(ROOT / 'resources/S206_smoke/COMPLETE.json', 'PASS_B16_S2_BOOTSTRAP_DSW_MATH')],
                       [ROOT / 'code/s206_bootstrap_geometry_v1.py', ROOT / 'resources/EXECUTION_SCOPE_V2.json'])
    save(ROOT / 'resources/FIRST_READY_TASK_GRAPH_V1.json', dict(
        status='SUBMITTED_B16_STAGE2_FIRST_READY_TASKS', group=GROUP,
        tasks=[real, gate, formal, accept, bootstrap],
        first_stage_inflight_and_task_order_unchanged=True,
        actual_original_G_feedback_reused=True, no_A_training_for_S201=True,
        cpu_analysis_can_share_spare_cpus=True,
        remaining_stage2_still_being_prepared=True,
    ))
    print('STAGE2_FIRST_READY_SUBMITTED', 5, flush=True)


if __name__ == '__main__':
    main()
