"""Prepare now; submit the two authorized full workflows only after Batch21 is accepted."""
from pathlib import Path
import argparse, copy, datetime, hashlib, json, subprocess

R = Path(__file__).resolve().parents[1]
OUT = R / 'a5_k2_k3_extension_v1'
POOL = '/mnt/workspace/compute-pool/bin/pool'
GROUP = 'b16_a5_k2_k3_v1'


def read(path):
    return json.loads(Path(path).read_text())


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert read(path) == value, path
    else:
        with path.open('x') as f:
            json.dump(value, f, indent=2); f.write('\n')


def prepare():
    base = read(R / 'resources/NEW_BASELINE.json')
    assert base['status'] == 'FROZEN_B16_NEW_K32_MAIN_CONFIGURATION'
    rows = []
    for K in [2, 3]:
        library = R / f'libraries/NEW/A5_K_D48_K{K}_C0/COMPLETE.json'
        lib = read(library)
        assert lib['K'] == K and lib['dose'] == base['dose'] == 1.
        cfg = copy.deepcopy(read(base['config']['path']))
        cfg.pop('engineering_recovery', None)
        folder = R / 'feedback' / lib['branch'] / lib['variant']
        cfg.update(name=f'B16_A5_K{K}_S20261027', K=K,
            workflow_root=str(OUT / f'K{K}/workflow_v1'),
            feedback=str(folder / f'K{K}/merged/v1/L0/COMPLETE.json'),
            behavior_teacher=str(folder / 'teacher/COMPLETE.json'),
            delta_path=str(folder / 'teacher/delta.npy'),
            source_baseline=ref(R / 'resources/NEW_BASELINE.json'), ablation_library=ref(library),
            initialization='same declared native IL G, zero noise adapter and native Nav1 F; no historical trained A/F')
        config = OUT / 'configs' / f'K{K}.json'
        write(config, cfg)
        rows.append(dict(K=K, library=ref(library), config=ref(config), kind='A5_K', dimension=48))
    return rows


def submit(ident, gpu, cpu, memory, deps, argv, codes=(), status=()):
    path = OUT / 'resources/tasks' / (ident + '.json')
    if path.exists():
        return ident
    cmd = [POOL, 'submit', '--id', ident, '--group', GROUP, '--gpus', str(gpu),
        '--cpus', str(cpu), '--mem-gb', str(memory), '--priority', '90', '--stall-seconds', '1800']
    for dep in deps:
        cmd += ['--after', dep]
    for source in codes:
        cmd += ['--code', str(source)]
    for source, expected in status:
        cmd += ['--require-status', str(source) + '=' + expected]
    result = json.loads(subprocess.check_output(cmd + ['--'] + list(map(str, argv)), text=True))
    write(path, result)
    return ident


def run():
    b21 = R.parent / '1113-minimal_repair_workflow_cost_batch21/acceptance/FINAL_DELIVERY_V1.json'
    assert b21.exists() and read(b21).get('all_required_work_complete') is True, 'No formal K2/K3 enqueue before actual B21 final acceptance'
    assert read(OUT / 'resources/DSW_GATE_V2.json')['status'] == 'PASS_K2_K3_NATIVE_G_A_F_DSW'
    models = prepare(); tasks = []
    fcodes = [R / 'frozen/feedback_v1' / name for name in ['b16_feedback_worker.py', 'b16_feedback_merge.py', 'b16_cross_kv.py']]
    fcodes += [R / 'resources/TRAIN_BUILD.json']
    tcodes = [R / 'resources/TRAIN_BUILD.json', R / 'code/score_ddp.py', R / 'code/train_job.py', R / 'code/score_launch_v2.py']
    for model in models:
        K = model['K']; path = model['library']['path']; cp = model['config']['path']
        lib = read(path); folder = R / 'feedback' / lib['branch'] / lib['variant']; prefix = f'b16_a5_k{K}'
        real = submit(prefix + '_actual16_v1', 16, 160, 512, [],
            ['{python}', '-u', '-B', R / 'code/feedback_job.py', 'pool', '--library', path, '--scope', 'real16'], fcodes,
            [(folder / f'K{K}/DSW_GATE.json', 'PASS_B13_IL_FULL_FEEDBACK_DSW')])
        gate = submit(prefix + '_actual16_accept_v1', 0, 8, 48, [real],
            ['{python}', '-u', '-B', R / 'code/accept_k23_real16_v1.py', '--library', path])
        feedback = []
        for shard in range(4):
            feedback.append(submit(prefix + f'_feedback_s{shard:02d}_v1', 16, 160, 512, [gate],
                ['{python}', '-u', '-B', R / 'code/feedback_job.py', 'pool', '--library', path,
                 '--pool', shard, '--world', 256], fcodes))
        teacher = submit(prefix + '_teacher_v1', 0, 16, 48, feedback,
            ['{python}', '-u', '-B', R / 'code/prepare_teacher.py', '--library', path])
        official = submit(prefix + '_mixed_official_gate_v1', 0, 8, 48, feedback,
            ['{python}', '-u', '-B', R / 'code/check_actual_policy_gate.py', '--library', path], fcodes)
        merge = submit(prefix + '_full_feedback_merge_v1', 0, 32, 128, [official],
            ['{python}', '-u', '-B', R / 'code/feedback_job.py', 'merge', '--library', path], fcodes)
        accepted = submit(prefix + '_source_accept_v1', 0, 8, 48, [teacher, merge],
            ['{python}', '-u', '-B', R / 'code/accept_library_k23_v1.py', '--library', path])
        train = submit(prefix + '_A_four_epochs_v1', 16, 96, 384, [teacher],
            ['{python}', '-u', '-B', R / 'code/k23_measured_stage_v1.py', 'train', '--config', cp], tcodes)
        predict = submit(prefix + '_A_full_prediction_v1', 16, 96, 384, [train],
            ['{python}', '-u', '-B', R / 'code/k23_measured_stage_v1.py', 'predict', '--config', cp], tcodes)
        score = submit(prefix + '_F_train_and_all_evaluations_v1', 16, 96, 384, [predict, accepted],
            ['{python}', '-u', '-B', R / 'code/k23_measured_stage_v1.py', 'score', '--config', cp], tcodes)
        final = submit(prefix + '_independent_accept_v1', 0, 8, 48, [score],
            ['{python}', '-u', '-B', R / 'code/accept_one_ablation_k23_v1.py', '--config', cp])
        model.update(final=final, score=score)
        tasks += [real, gate] + feedback + [teacher, official, merge, accepted, train, predict, score, final]
    write(OUT / 'resources/TASK_GRAPH_V1.json', dict(status='SUBMITTED_K2_K3_MATCHED_FULL_WORKFLOWS',
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(), models=models, tasks=tasks,
        B21_final_acceptance=ref(b21), priority=90, no_fixed_node_binding=True,
        routine_four_long_course_TUNE_priority_minimum=150, one_training_seed=20261027))
    print('K2_K3_FINITE_FULL_WORKFLOWS_SUBMITTED', len(tasks), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('action', choices=['prepare', 'submit'])
    a = p.parse_args()
    if a.action == 'prepare':
        print(json.dumps(prepare(), indent=2))
    else:
        run()
