"""One own static library -> complete accepted A/F workflow in the public pool."""
from pathlib import Path
import argparse
import copy
import json
import subprocess
from s201_actual_matching_v1 import read, ref, save

ROOT = Path(__file__).resolve().parents[1]
B16 = ROOT.parent
POOL = '/mnt/workspace/compute-pool/bin/pool'
GROUP = 'b16_s2_static_libraries_v1'


def real16_accept(path):
    import numpy as np
    lib = read(path); K = lib['K']
    folder = B16 / 'feedback/S2' / lib['variant'] / f'K{K}'
    ranks = [read(folder / f'real16/workers/rank{i:03d}/COMPLETE.json') for i in range(64)]
    assert all(x['scenes'] == 2 and x['K'] == K for x in ranks)
    assert len({x['physical_device'] for x in ranks}) == 16
    records = list((folder / 'real16/cases').glob('*/COMPLETE.json'))
    assert len(records) == len({read(x)['index'] for x in records}) == 128
    one = list((folder / 'DSW/cases').glob('*/COMPLETE.json')); assert len(one) == 1
    first = read(one[0]); left = np.load(first['arrays']['path'])
    right = np.load(read(folder / 'real16/cases' / first['token'] / 'COMPLETE.json')['arrays']['path'])
    trajectory_error = float(abs(left['trajectories'] - right['trajectories']).max())
    terms_error = float(abs(left['terms'] - right['terms']).max())
    assert trajectory_error < 2e-4 and terms_error < 1e-8
    assert np.array_equal(left['delta'], right['delta'])
    assert np.array_equal(left['components'][..., :2], right['components'][..., :2])
    save(folder / 'REAL16_ACCEPTANCE_V1.json', dict(
        status='PASS_B16_S2_STATIC_G_REAL16', K=K, scenes=128, devices=16,
        library=ref(path), DSW_trajectory_error=trajectory_error, DSW_terms_error=terms_error,
        DSW_NC_DAC_exact=True, full_scientific_acceptance_still_required=True))
    print('S2_STATIC_LIBRARY_REAL16_PASS', lib['variant'], flush=True)


def submit(ident, gpus, cpus, memory, priority, parents, argv, codes=(), required=()):
    receipt = ROOT / 'resources/tasks' / (ident + '.json')
    if receipt.exists():
        old = read(receipt); assert old['id'] == ident and old['group'] == GROUP
        return ident
    cmd = [POOL, 'submit', '--id', ident, '--group', GROUP, '--gpus', str(gpus),
           '--cpus', str(cpus), '--mem-gb', str(memory), '--priority', str(priority),
           '--stall-seconds', '1800']
    for parent in parents: cmd += ['--after', parent]
    for code in codes: cmd += ['--code', str(code)]
    for path, status in required: cmd += ['--require-status', str(path) + '=' + status]
    task = json.loads(subprocess.check_output(cmd + ['--'] + list(map(str, argv)), text=True))
    save(receipt, task)
    return ident


def dispatch(path, slug):
    library = read(path); K = library['K']
    assert library['branch'] == 'S2'
    folder = B16 / 'feedback/S2' / library['variant']
    assert read(folder / f'K{K}/DSW_GATE.json')['status'] == 'PASS_B13_IL_FULL_FEEDBACK_DSW'
    baseline = read(B16 / 'resources/NEW_BASELINE.json')
    cfg = copy.deepcopy(read(baseline['config']['path']))
    cfg.update(name=f'B16_S2_{slug}_S20261027', K=K,
               workflow_root=str(ROOT / 'workflow'),
               feedback=str(folder / f'K{K}/merged/v1/L0/COMPLETE.json'),
               behavior_teacher=str(folder / 'teacher/COMPLETE.json'),
               delta_path=str(folder / 'teacher/delta.npy'),
               source_baseline=ref(B16 / 'resources/NEW_BASELINE.json'),
               ablation_library=ref(path), no_CEM=True, no_synthetic=True,
               initialization='same declared native IL G and zero noise adapter; native Nav1 F; no historical learned initialization')
    cfg.pop('engineering_recovery', None)
    cp = ROOT / 'configs' / (slug + '.json')
    if cp.exists():
        assert read(cp) == cfg
    else:
        save(cp, cfg)
    feedback_codes = [B16 / 'frozen/feedback_v1' / name for name in
                      ['b16_feedback_worker.py', 'b16_feedback_merge.py', 'b16_cross_kv.py']]
    codes = [B16 / 'resources/TRAIN_BUILD.json', B16 / 'code/score_ddp.py',
             ROOT / 'code/accept_static_workflow_v1.py']
    prefix = 'b16_s2_' + slug
    priority = 150 if library['kind'] == 'S205_RANDOM_SPACE' else 160
    real = submit(prefix + '_real16_v1', 16, 160, 512, priority, [],
                  ['{python}', '-u', '-B', B16 / 'code/feedback_job.py', 'pool', '--library', path,
                   '--scope', 'real16'], feedback_codes)
    gate = submit(prefix + '_real16_accept_v1', 0, 8, 48, 128, [real],
                  ['{python}', '-u', '-B', Path(__file__), 'real16_accept', '--library', path])
    tasks = [real, gate]; shards = []
    for shard in range(16):
        shards.append(submit(prefix + f'_feedback_p{shard:02d}_v1', 16, 160, 512, priority + 5, [gate],
                             ['{python}', '-u', '-B', B16 / 'code/feedback_job.py', 'pool',
                              '--library', path, '--pool', shard, '--world', '1024'], feedback_codes))
    tasks += shards
    teacher = submit(prefix + '_teacher_v1', 0, 16, 48, 135, shards,
                     ['{python}', '-u', '-B', B16 / 'code/prepare_teacher.py', '--library', path])
    policy = submit(prefix + '_official_policy_gate_v1', 0, 8, 48, 128, shards,
                    ['{python}', '-u', '-B', B16 / 'code/check_actual_policy_gate.py', '--library', path], feedback_codes)
    merge = submit(prefix + '_merge_v1', 0, 32, 128, 135, [policy],
                   ['{python}', '-u', '-B', B16 / 'code/feedback_job.py', 'merge', '--library', path], feedback_codes)
    accepted = submit(prefix + '_source_accept_v1', 0, 8, 48, 128, [teacher, merge],
                      ['{python}', '-u', '-B', B16 / 'code/accept_library.py', '--library', path])
    train = submit(prefix + '_train_v1', 16, 96, 384, 140, [teacher],
                   ['{python}', '-u', '-B', B16 / 'code/train_job.py', 'train', '--config', cp], codes)
    predict = submit(prefix + '_predict_v1', 16, 96, 384, 145, [train],
                     ['{python}', '-u', '-B', B16 / 'code/train_job.py', 'predict', '--config', cp], codes)
    score = submit(prefix + '_scorer_v1', 16, 96, 384, 140, [predict, accepted],
                   ['{python}', '-u', '-B', B16 / 'code/score_launch_v2.py', '--config', cp], codes)
    final = submit(prefix + '_independent_accept_v1', 0, 8, 48, 128, [score],
                   ['{python}', '-u', '-B', ROOT / 'code/accept_static_workflow_v1.py', '--config', cp], codes)
    tasks += [teacher, policy, merge, accepted, train, predict, score, final]
    save(ROOT / 'resources' / (slug + '_TASK_GRAPH_V1.json'), dict(
        status='SUBMITTED_B16_S2_STATIC_LIBRARY_FULL_WORKFLOW', group=GROUP,
        config=ref(cp), library=ref(path), tasks=tasks, no_first_stage_task_changed=True))
    print('S2_STATIC_FULL_WORKFLOW_SUBMITTED', slug, len(tasks), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['dispatch', 'real16_accept'])
    parser.add_argument('--library', required=True); parser.add_argument('--slug')
    args = parser.parse_args()
    real16_accept(args.library) if args.action == 'real16_accept' else dispatch(args.library, args.slug)
