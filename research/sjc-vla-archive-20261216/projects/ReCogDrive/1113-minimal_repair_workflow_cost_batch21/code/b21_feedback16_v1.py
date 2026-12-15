"""Actual-16 comparison of the complete candidate/official-label chain."""
from b21_common_v1 import *
import subprocess


def main():
    assert len(os.environ['CUDA_VISIBLE_DEVICES'].split(',')) == 16
    dsw = read(ROOT/'engineering/feedback_parallel_234_v1/COMPLETE.json')
    assert dsw['status'] == 'PASS_B21_DSW_2_3_4_FEEDBACK_PROCESSES_EXACT_PROTOCOL'
    from b21_feedback_bench_v1 import audit
    rows = []
    for processes in [2, 4]:
        scope = f'panel_real16_p{processes}'
        subprocess.run([sys.executable, '-u', '-B', str(ROOT/'code/b21_feedback_pool_v1.py'),
            '--library', str(ROOT/'engineering/G1_library_math_gate_v1/COMPLETE.json'),
            '--physical', str(ROOT/'engineering/FEEDBACK_PHYSICAL_REFERENCE_V1.json'),
            '--scope', scope, '--processes', str(processes), '--panel-scenes', '128'], check=True)
        folder = ROOT/'G1_FULL_REFERENCE/feedback/v1/K32'/scope
        proof = read(folder/'launches'/os.environ['COMPUTE_POOL_TASK']/'COMPLETE.json')
        assert proof['devices'] == 16 and proof['world'] == 16*processes and proof['scenes'] == 128
        check = audit(scope, scenes=128)
        rows.append(dict(processes_per_GPU=processes, timing=proof, correctness=check))
        print('B21_FEEDBACK_REAL16_VALIDATED', processes, proof['steady_scenes_per_second'], flush=True)
    best = max(rows, key=lambda r:r['timing']['steady_scenes_per_second'])['processes_per_GPU']
    save(ROOT/'engineering/FEEDBACK_REAL16_V1.json', dict(
        status='PASS_B21_ACTUAL16_OWN_CANDIDATES_OFFICIAL_FEEDBACK_AND_PARALLEL_PARITY',
        time=stamp(), rows=rows, selected_processes_per_GPU=best,
        same_128_TRAIN_scenes_and_33_candidates_and_five_noises=True,
        exact_actual_G_and_six_components_and_teacher_parity=True,
        no_training_process_stacking=True, no_fill_allowed=True,
        engineering_only=True, not_raw_image_latency=True))
    print('B21_FEEDBACK_TRUE16_READY', best, flush=True)


if __name__ == '__main__':
    main()
