"""Append three complete low-dimension workflows without mutating existing queue tasks."""
from pathlib import Path
import copy
import datetime
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[1]
POOL = '/mnt/workspace/compute-pool/bin/pool'
GROUP = 'b16_lowdim_libraries_v1'


def read(path):
    return json.loads(Path(path).read_text())


def ref(path):
    path = Path(path)
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as handle:
        json.dump(data, handle, indent=2)
        handle.write('\n')


def submit(ident, gpu, cpu, mem, priority, dependencies, argv, codes=(), required=()):
    record = ROOT / 'resources/tasks' / (ident + '.json')
    if record.exists():
        old = read(record)
        assert old['id'] == ident and old['group'] == GROUP
        return ident
    command = [POOL, 'submit', '--id', ident, '--group', GROUP,
               '--gpus', str(gpu), '--cpus', str(cpu), '--mem-gb', str(mem),
               '--priority', str(priority), '--stall-seconds', '1800']
    for dep in dependencies:
        command += ['--after', dep]
    for code in codes:
        command += ['--code', str(code)]
    for path, status in required:
        command += ['--require-status', str(path) + '=' + status]
    receipt = json.loads(subprocess.check_output(command + ['--'] + list(map(str, argv)), text=True))
    write(record, receipt)
    return ident


def main():
    assert read(ROOT / 'resources/LOW_DIMENSION_DSW_ACCEPTANCE_V1.json')['status'] == 'PASS_THREE_LOW_DIMENSION_ACTUAL_G_DSW_SMOKES'
    baseline = read(ROOT / 'resources/NEW_BASELINE.json')
    source = read(baseline['config']['path'])
    proof = read(ROOT / 'resources/LOW_DIMENSION_LIBRARIES_V1.json')
    assert proof['dimensions'] == [16, 12, 8]
    feedback_codes = [ROOT / 'frozen/feedback_v1' / name for name in
                      ['b16_feedback_worker.py', 'b16_feedback_merge.py', 'b16_cross_kv.py']]
    feedback_codes += [ROOT / 'resources/TRAIN_BUILD.json']
    train_codes = [ROOT / 'resources/TRAIN_BUILD.json', ROOT / 'code/score_ddp.py']
    models, tasks = [], []
    for i, path in enumerate(proof['libraries'], 17):
        lib = read(path)
        slug, prefix = f'n{i:02d}', f'b16_NEW_n{i:02d}'
        folder = ROOT / 'feedback/NEW' / lib['variant']
        config = copy.deepcopy(source)
        config.update(name=f'B16_NEW_{slug}_S{baseline["seed"]}', K=32,
                      workflow_root=str(ROOT / 'workflow/NEW'),
                      feedback=str(folder / 'K32/merged/v1/L0/COMPLETE.json'),
                      behavior_teacher=str(folder / 'teacher/COMPLETE.json'),
                      delta_path=str(folder / 'teacher/delta.npy'),
                      source_baseline=ref(ROOT / 'resources/NEW_BASELINE.json'),
                      ablation_library=ref(path),
                      initialization='same declared native IL G and zero noise adapter; native DrivoR F/H; no historical learned initialization')
        config.pop('engineering_recovery', None)
        cp = ROOT / 'configs/NEW' / (slug + '.json')
        if cp.exists():
            assert read(cp) == config
        else:
            write(cp, config)
        models.append(dict(slug=slug, variant=lib['variant'], kind=lib['kind'], K=32,
                           dimension=lib['dimension'], construction_seed=0,
                           config=ref(cp), library=ref(path)))
        real = submit(prefix + '_real16_v1', 16, 160, 512, 112, [],
                      ['{python}', '-u', '-B', ROOT / 'code/feedback_job.py', 'pool',
                       '--library', path, '--scope', 'real16'], feedback_codes,
                      [(folder / 'K32/DSW_GATE.json', 'PASS_B13_IL_FULL_FEEDBACK_DSW')])
        real_gate = submit(prefix + '_real16_accept_v1', 0, 8, 48, 90, [real],
                           ['{python}', '-u', '-B', ROOT / 'code/accept_low_dimension_real16_v1.py', '--library', path])
        tasks += [real, real_gate]
        feedback = []
        for shard in range(16):
            task = submit(prefix + f'_feedback_p{shard:02d}_v1', 16, 160, 512, 116, [real_gate],
                          ['{python}', '-u', '-B', ROOT / 'code/feedback_job.py', 'pool',
                           '--library', path, '--pool', shard, '--world', 1024], feedback_codes)
            feedback.append(task)
        tasks += feedback
        teacher = submit(prefix + '_teacher_v1', 0, 16, 48, 95, feedback,
                         ['{python}', '-u', '-B', ROOT / 'code/prepare_teacher.py', '--library', path])
        official = submit(prefix + '_official_policy_gate_v1', 0, 8, 48, 90, feedback,
                          ['{python}', '-u', '-B', ROOT / 'code/check_actual_policy_gate.py', '--library', path], feedback_codes)
        merge = submit(prefix + '_merge_v1', 0, 32, 128, 95, [official],
                       ['{python}', '-u', '-B', ROOT / 'code/feedback_job.py', 'merge', '--library', path], feedback_codes)
        accepted = submit(prefix + '_source_accept_v1', 0, 8, 48, 90, [teacher, merge],
                          ['{python}', '-u', '-B', ROOT / 'code/accept_library.py', '--library', path])
        train = submit(prefix + '_train_v1', 16, 96, 384, 100, [teacher],
                       ['{python}', '-u', '-B', ROOT / 'code/train_job.py', 'train', '--config', cp], train_codes)
        predict = submit(prefix + '_predict_v1', 16, 96, 384, 105, [train],
                         ['{python}', '-u', '-B', ROOT / 'code/train_job.py', 'predict', '--config', cp], train_codes)
        score = submit(prefix + '_scorer_v1', 16, 96, 384, 100, [predict, accepted],
                       ['{python}', '-u', '-B', ROOT / 'code/score_launch_v2.py', '--config', cp], train_codes)
        final = submit(prefix + '_independent_accept_v1', 0, 8, 48, 90, [score],
                       ['{python}', '-u', '-B', ROOT / 'code/accept_one_ablation.py', '--config', cp])
        tasks += [teacher, official, merge, accepted, train, predict, score, final]
    assert len(models) == 3 and len(tasks) == 78
    result = dict(status='SUBMITTED_THREE_LOWER_DIMENSION_FULL_WORKFLOWS',
                  time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  models=models, tasks=tasks, no_existing_task_changed=True,
                  public_queue=True, one_matching_training_seed_each=baseline['seed'])
    write(ROOT / 'resources/LOW_DIMENSION_TASK_GRAPH_V1.json', result)
    original = read(ROOT / 'resources/LIBRARY_TASK_GRAPH.json')
    assert len(original['models']) == 17
    write(ROOT / 'resources/LIBRARY_TASK_GRAPH_EXTENDED_V1.json',
          dict(status='SUBMITTED_B16_WITH_USER_LOW_DIMENSION_EXTENSION',
               models=original['models'] + models, tasks=original['tasks'] + tasks,
               original_graph=ref(ROOT / 'resources/LIBRARY_TASK_GRAPH.json'),
               appended_graph=ref(ROOT / 'resources/LOW_DIMENSION_TASK_GRAPH_V1.json')))
    print('LOW_DIMENSION_FULL_WORKFLOWS_SUBMITTED', len(models), len(tasks), flush=True)


if __name__ == '__main__':
    main()
