"""Fresh A3/FH ordinary workflow for the matched IL/v2 full-space library."""
from b13_common import *
from b13_il_existing_k1 import BASE, FEEDBACK_BASE
import argparse

WF = BASE / 'workflow'
SEEDS = [20261026, 20261027, 20261028]


def configs():
    return [BASE / 'configs' / ('K1BEST_S' + str(seed) + '.json') for seed in SEEDS]


def prepare():
    check_code()
    if (BASE / 'CONFIGS.json').exists():
        assert all(read(p)['K']==1 for p in configs())
        return
    source = FEEDBACK_BASE / 'K1/merged/v1/L0/COMPLETE.json'
    feedback = read(source)
    assert feedback['dose'] == 1.5 and feedback['K'] == 1 and feedback['scenes'] == 115434
    template = read(read(RUN / 'workflow/MAIN_SELECTION.json')['representative_config']['path'])
    paths = []
    for seed, path in zip(SEEDS, configs()):
        cfg = dict(template, K=1, name='SUP_IL_V2_K1BEST_S' + str(seed), seed=seed,
            workflow_root=str(WF), behavior_teacher=str(source), feedback=str(source),
            delta_path=feedback['arrays']['delta'], delta_multiplier=1.,
            initialization='original IL native G and zero noise adapter; original native front DrivoR FH',
            teacher_count=32768, comparison_source=ref(RUN / 'workflow/MAIN_SELECTION.json'),
            expert_count_ablation='Base plus strongest full-TUNE-Oracle single existing fixed expert; exact physical feedback subset; fresh A3/FH',
            no_historical_learned_init=True)
        assert cfg['course'] == 'DIRECT3' and cfg['learning_rate'] == 1e-5
        assert 'auxiliary_kind' not in cfg
        atomic(path, cfg, True); paths.append(str(path))
    atomic(BASE / 'CONFIGS.json', dict(status='READY_SUPPLEMENT_IL_K1BEST_NATIVE_WORKFLOWS',
        time=stamp(), configs=paths, feedback=ref(source), same_declared_initialization_and_budget=True), True)


def A_smoke():
    environment('supplement_IL_k1best/A_DSW'); check_code()
    import torch
    from b13_v1_core import Data, make_model
    assert __import__('socket').gethostname().startswith('dsw-')
    assert torch.cuda.device_count() == 1 and torch.cuda.mem_get_info()[0] > 80 * (1 << 30)
    torch.set_num_threads(1); cfg = read(configs()[0]); torch.manual_seed(cfg['seed'])
    data = Data(cfg); model = make_model(cfg).cuda(); model.set_calls(3)
    e = {k: v.cuda() for k, v in data.batch(data.ids[:2]).items()}
    before = model.frozen_hash(); output = model(e)
    assert output['trajectory'].shape == (2, 2, 8, 3) and model.calls == 3
    loss = 16 * (output['endpoints'][:, :, -1] - e['target']).square().mean()
    assert torch.isfinite(loss); loss.backward()
    gradient = torch.nn.utils.clip_grad_norm_(model.bridge.parameters(), 1., error_if_nonfinite=True)
    assert gradient > 0 and before == model.frozen_hash()
    atomic(BASE / 'A_DSW_GATE.json', dict(status='PASS_SUPPLEMENT_IL_K1BEST_NATIVE_A_DSW',
        time=stamp(), hostname=__import__('socket').gethostname(), loss=float(loss), gradient=float(gradient),
        calls=3, candidates=2, original_IL_initialization=True, frozen_parameters_preserved=True), True)


def A_gate():
    check_code(); cfg = read(configs()[0]); run = WF / 'runs' / cfg['name'] / 'real16'
    for epoch in range(1, 5):
        folder = run / f'epoch{epoch}'; d = read(folder / 'COMPLETE.json')
        assert d['engineering_only'] and d['calls'] == 3 and any(row['gradient'] > 0 for row in d['trace'])
        final = [read(folder / f'rank{rank:02d}_FINAL.json') for rank in range(16)]
        assert len({row['weights_sha256'] for row in final}) == 1
        ids = [i for rank in range(16) for i in read(folder / f'rank{rank:02d}_EXPOSURE.json')['indices']]
        assert len(ids) == len(set(ids)) == 32
    atomic(BASE / 'A_REAL16_GATE.json', dict(status='PASS_SUPPLEMENT_IL_K1BEST_NATIVE_A_REAL16',
        time=stamp(), all16_rank_weights_equal=True, unique_global_first_batch=32, calls=3), True)


def score_pack():
    check_code(); devices = os.environ['CUDA_VISIBLE_DEVICES'].split(','); assert len(devices) == 3
    folder = BASE / 'score_pack'; folder.mkdir(parents=True, exist_ok=True); children = []
    for device, path in zip(devices, configs()):
        cfg = read(path)
        assert read(WF / 'predictions' / cfg['name'] / 'formal/COMPLETE.json')['scenes'] == 115434
        log = (folder / (cfg['name'] + '.log')).open('x')
        child = subprocess.Popen([sys.executable, '-u', '-B', str(Path(__file__).parent / 'b13_il_score.py'),
            '--config', str(path)], env=dict(os.environ, CUDA_VISIBLE_DEVICES=device), stdout=log, stderr=subprocess.STDOUT)
        children.append((child, log))
    failures = []
    for child, log in children:
        rc = child.wait(); log.close()
        if rc: failures.append(rc)
    assert not failures, failures
    atomic(folder / 'COMPLETE.json', dict(status='COMPLETE_SUPPLEMENT_IL_K1BEST_SCORE_PACK',
        time=stamp(), models=3, one_training_process_per_GPU=True), True)


def accept():
    check_code(); import numpy as np
    import b13_il_accept as kernel
    kernel.BASE = WF
    models = []
    for path in configs():
        cfg = read(path); model = kernel.check_model(cfg, accepted_K={1}, config_path=path)
        assert model['name'] == cfg['name'] and model['K'] == 1 and model['dose'] == 1.5
        # Original checker computes from the supplied own paths, but its return
        # metadata formats the historic default config path. Correct that field.
        model['config'] = ref(path); models.append(model)
    main = read(RUN / 'workflow/MAIN_SELECTION.json'); statistics = {}
    for pop in ['TRAIN', 'TUNE', 'TEST']:
        values = np.array([next(r['ePDMS'] for r in m['rows'] if r['main'] and r['population'] == pop) for m in models])
        statistics[pop] = dict(mean=float(values.mean()), training_seed_SD=float(values.std(ddof=1)),
            values=values.tolist(), formal_K10_ePDMS=main['statistics'][pop]['mean'],
            delta_K10=float(values.mean() - main['statistics'][pop]['mean']))
    atomic(BASE / 'ACCEPTANCE.json', dict(status='PASS_SUPPLEMENT_IL_K1BEST_NATIVE_FULL_THREE_SEEDS',
        time=stamp(), models=models, statistics=statistics, source_main=ref(RUN / 'workflow/MAIN_SELECTION.json'),
        full_TRAIN_TUNE_TEST=True, actual_selected_policy_EC_independently_recomputed=True,
        original_own_IL_G_initialization_and_full_TUNE_selection=True), True)
    print('IL_K1BEST_ORDINARY_ACCEPTED', statistics['TEST'], flush=True)


def dispatch():
    check_code(); code = Path(__file__).parent; control = Path(__file__).resolve(); tasks = []
    merged = FEEDBACK_BASE / 'K1/merged/v1/L0/COMPLETE.json'
    tasks.append(submit('b13_sup_il_k1best_configs', control, ['prepare'], cpu=16,
        needs=[need(merged, 'COMPLETE_B13_IL_FULL_POLICY_LIBRARY')], priority=260))
    tasks.append(submit('b13_sup_il_k1best_A_real16', code / 'b13_v1_launch.py', ['launch', '--config', configs()[0],
        '--scope', 'real16', '--steps', 2], gpu=16, cpu=80,
        needs=[need(BASE / 'A_DSW_GATE.json', 'PASS_SUPPLEMENT_IL_K1BEST_NATIVE_A_DSW')], priority=266))
    tasks.append(submit('b13_sup_il_k1best_A_gate', control, ['A_gate'], cpu=16,
        needs=[need(WF / 'runs' / 'SUP_IL_V2_K1BEST_S20261026' / 'real16/COMPLETE.json', 'COMPLETE_B13_CORE_COURSE')], priority=260))
    preds = []
    for seed, path in zip(SEEDS, configs()):
        name = 'SUP_IL_V2_K1BEST_S' + str(seed)
        tasks.append(submit('b13_sup_il_k1best_S' + str(seed) + '_A', code / 'b13_v1_launch.py', ['launch', '--config', path],
            gpu=16, cpu=80, needs=[need(BASE / 'A_REAL16_GATE.json', 'PASS_SUPPLEMENT_IL_K1BEST_NATIVE_A_REAL16')], priority=280))
        tasks.append(submit('b13_sup_il_k1best_S' + str(seed) + '_pred', code / 'b13_v1_prediction.py', ['pool', '--config', path],
            gpu=16, cpu=80, needs=[need(WF / 'runs' / name / 'formal/COMPLETE.json', 'COMPLETE_B13_CORE_COURSE')], priority=275))
        preds.append(need(WF / 'predictions' / name / 'formal/COMPLETE.json', 'COMPLETE_B13_V1_PREDICTIONS'))
    tasks.append(submit('b13_sup_il_k1best_FH', control, ['score_pack'], gpu=3, cpu=48, needs=preds, priority=285))
    tasks.append(submit('b13_sup_il_k1best_accept', control, ['accept'], cpu=32,
        needs=[need(BASE / 'score_pack/COMPLETE.json', 'COMPLETE_SUPPLEMENT_IL_K1BEST_SCORE_PACK')], priority=260))
    atomic(ROOT / 'resources/submissions/supplement_IL_k1best_workflow_v1.json', dict(time=stamp(), tasks=tasks,
        DSW_A_smoke_deferred_until_own_full_feedback=True, full_fresh_native_three_seed_models=True,
        uses_shared_original_scorer_math_with_own_paths=True, independent_K1_report_still_required=True), True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('action', choices=['prepare', 'A_smoke', 'A_gate', 'score_pack', 'accept', 'dispatch'])
    globals()[p.parse_args().action]()
