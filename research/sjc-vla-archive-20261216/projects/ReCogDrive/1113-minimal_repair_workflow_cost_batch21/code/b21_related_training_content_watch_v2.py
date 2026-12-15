"""CPU-only bounded content checks, once per remaining declared A/F course.

No science submission, GPU work, task cancellation or node mutation occurs here.
"""
from b21_common_v1 import *
import math
import subprocess

K23 = B16 / 'a5_k2_k3_extension_v1'
VIS = B16 / 'stage2_k32_visual_ablation_v1'


def checked_small_course(mode, kind, task, cfg_path):
    cfg = read(cfg_path)
    if kind == 'A':
        out = K23 / 'acceptance' / f'K{cfg["K"]}_A_FIRST_CONTENT_V1.json'
        run = Path(cfg['workflow_root']) / 'runs' / cfg['name'] / 'formal'
        live_path = run / 'epoch1/LIVE.json'
        done = run / 'COMPLETE.json'
    else:
        out = VIS / 'acceptance' / (mode + '_FIRST_CONTENT_V1.json')
        run = Path(cfg['workflow_root']) / 'F/formal'
        live_path = run / 'LIVE.json'
        done = run / 'COST_AND_COURSE.json'
    if out.exists():
        return True
    start_path = POOL / 'claims' / task / 'STARTED.json'
    if not start_path.exists():
        return False
    start = read(start_path)
    age = (datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(start['time'])).total_seconds()
    if age < 300 and not done.exists():
        return False
    live = read(live_path)
    assert math.isfinite(live['loss']) and math.isfinite(live['gradient']) and live['gradient'] > 0
    rows = [read(run / f'epoch1/rank{r:02d}_EXPOSURE.json') for r in range(16)]
    assert all(any(row['valid']) for row in rows)
    if kind == 'A':
        assert all(r['calls'] == 3 and len(r['indices']) == 2 for r in rows)
        expected = 32
    else:
        assert all(len(r['indices']) == 4 and r['parameters_with_nonzero_gradient'] > 0 for r in rows)
        expected = 64
    indices = [int(i) for r in rows for i in r['indices']]
    train = set(read(NV / 'resources/DATA.json')['indices']['TRAIN'])
    assert len(indices) == len(set(indices)) == expected and set(indices) <= train
    value = dict(status='PASS_DECLARED_TRAINING_FIRST_CONTENT', time=stamp(), mode=mode, kind=kind,
        task=task, node=start['owner']['node'], seconds_after_start=age, live=live,
        exact_TRAIN_first_global_batch=True, checked_ranks=16, full_course_already_finished=done.exists(),
        not_final_model_or_score_acceptance=True)
    # These evidence files are outside B21, explicitly bounded to the two
    # other user-authorized task roots; B21's save helper stays unchanged.
    assert out.resolve().is_relative_to(K23) or out.resolve().is_relative_to(VIS)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x') as f:
        json.dump(value, f, indent=2); f.write('\n')
    print('DECLARED_COURSE_CONTENT_PASS', mode, kind, age, flush=True)
    return True


def main():
    folder = ROOT / 'engineering/related_training_content_v1'
    folder.mkdir(parents=True, exist_ok=True)
    old = None
    while True:
        completed = []
        for group in ['G1_FULL_REFERENCE', 'G2_INITIAL_ONLY']:
            graph = read(ROOT / 'resources/A_PREDICTION_AND_F_FORMAL_DAG_V1.json')
            item = next(r for r in graph['groups'] if r['group'] == group)
            cfg = read(item['config']['path'])
            for stage in ['A', 'F']:
                out = ROOT / 'engineering/first_formal_training_v1' / f'{group}_{stage}.json'
                if out.exists():
                    completed.append(group + '_' + stage); continue
                start_path = POOL / 'claims' / item[stage] / 'STARTED.json'
                if not start_path.exists():
                    continue
                started = read(start_path)
                seconds = (datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(started['time'])).total_seconds()
                course = Path(cfg['workflow_root']) / ('runs' if stage == 'A' else 'scorers') / cfg['name'] / 'formal/B21_COST_AND_COURSE_ACCEPTANCE.json'
                if seconds < 300 and not course.exists():
                    continue
                # The one-shot verifier records its actual check timestamp and
                # validates gradients (A), finite loss, exposure and source data.
                subprocess.run([sys.executable, '-B', str(ROOT / 'code/b21_training_early_audit_v2.py'),
                    '--group', group, '--stage', stage], check=True)
                completed.append(group + '_' + stage)
        for K in [2, 3]:
            if checked_small_course(f'K{K}', 'A', f'b16_a5_k{K}_A_four_epochs_v2', K23 / f'configs/K{K}.json'):
                completed.append(f'K{K}_A')
        for mode, key in [('NO_DINO', 'no_dino'), ('REUSE_RCD', 'reuse_rcd')]:
            if checked_small_course(mode, 'F', 'b16_vis_k32_' + key + '_F_four_epochs_v2', VIS / f'configs/{mode}.json'):
                completed.append('VIS_' + mode)
        if completed != old:
            print(json.dumps(dict(event='RELATED_COURSES_CONTENT_PROGRESS', time=stamp(), completed=completed)), flush=True)
            old = completed
        save(folder / 'LIVE.json', dict(status='MONITORING_ACTUAL_FIRST_COURSE_CONTENT', time=stamp(), pid=os.getpid(), completed=completed), replace=True)
        if len(completed) == 8:
            save(folder / 'COMPLETE.json', dict(status='PASS_ALL_EIGHT_DECLARED_TRAINING_FIRST_CONTENT_CHECKS', time=stamp(), completed=completed))
            return
        time.sleep(30)


if __name__ == '__main__':
    main()
