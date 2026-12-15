"""Additional IL/v2 ordinary end-to-end control using the frozen formal K10 bank."""
from b13_common import *
import argparse

BASE = ROOT / 'supplement_20261106_e2e/IL_v2_light'
WF = BASE / 'workflow'
SEEDS = [20261026, 20261027, 20261028]


def configs():
    return [BASE / 'configs' / ('LIGHT_S' + str(seed) + '.json') for seed in SEEDS]


def prepare():
    check_code()
    main = read(RUN / 'workflow/MAIN_SELECTION.json')
    assert main['K'] == 10 and main['dose'] == 1.5 and not main['uses_TEST']
    template = read(main['representative_config']['path'])
    feedback = read(template['feedback'])
    assert feedback['K'] == 10 and feedback['dose'] == 1.5 and feedback['scenes'] == 115434
    assert feedback['official_mixed_policy_gate']['path'].endswith('MIXED_POLICY_GATE.json')
    for seed, path in zip(SEEDS, configs()):
        cfg = dict(template, name='SUP_IL_V2_LIGHT_S' + str(seed), seed=seed,
            auxiliary_kind='TOKEN_READOUT', course='DIRECT3', learning_rate=1e-4,
            workflow_root=str(WF), initialization='fresh random two-block Token readout; original native front DrivoR FH',
            no_historical_learned_init=True, comparison_source=ref(RUN / 'workflow/MAIN_SELECTION.json'),
            teacher_count=32768, light_blocks=2, light_width=256, light_queries=8,
            native_auxiliary_calls=0, supplement_plan=ref(ROOT / 'supplement_20261106_e2e/PLAN.md'))
        atomic(path, cfg, True)
    atomic(BASE / 'CONFIGS.json', dict(status='READY_SUPPLEMENT_IL_V2_LIGHT_CONFIGS', time=stamp(),
        configs=list(map(str, configs())), main=ref(RUN / 'workflow/MAIN_SELECTION.json'),
        identical_feedback=ref(template['feedback']), no_new_candidates_or_G_generation=True,
        teacher_scenes=32768, auxiliary_epochs=4, scorer_train_scenes=85813,
        scorer_epochs=4, light_lr=1e-4, native_lr=1e-5,
        not_a_pure_parameter_or_step_count_ablation=True), True)


def smoke():
    environment('supplement_IL_v2_light/DSW'); check_code()
    import torch
    from b13_v1_core import Data, make_model
    assert torch.cuda.device_count() == 1 and torch.cuda.mem_get_info()[0] > 80 * (1 << 30)
    torch.set_num_threads(1)
    cfg = read(configs()[0]); torch.manual_seed(cfg['seed'])
    data = Data(cfg); model = make_model(cfg).cuda()
    e = {k: v.cuda() for k, v in data.batch(data.ids[:2]).items()}
    optimizer = torch.optim.AdamW(model.bridge.parameters(), lr=1e-4, weight_decay=.0001)
    before = model.bridge['output'].weight.detach().clone()
    o = model(e); assert o['trajectory'].shape == (2, 11, 8, 3) and model.calls == 0
    loss = 16 * (o['endpoints'][:, :, -1] - e['target']).square().mean()
    assert torch.isfinite(loss)
    loss.backward(); gradient = torch.nn.utils.clip_grad_norm_(model.bridge.parameters(), 1., error_if_nonfinite=True)
    assert gradient > 0; optimizer.step()
    change = float((before - model.bridge['output'].weight).abs().max()); assert change > 0
    atomic(BASE / 'DSW_GATE.json', dict(status='PASS_SUPPLEMENT_IL_V2_LIGHT_DSW', time=stamp(),
        hostname=__import__('socket').gethostname(), device=torch.cuda.get_device_name(0),
        loss=float(loss), gradient=float(gradient), parameter_update=change,
        candidate_count=11, auxiliary_calls=0, parameters=sum(p.numel() for p in model.parameters()),
        actual_forward_backward_and_update=True, no_DLC_single_card_task=True), True)
    print('IL_V2_LIGHT_DSW_PASS', float(loss), float(gradient), flush=True)


def gate():
    check_code(); cfg = read(configs()[0]); run = WF / 'runs' / cfg['name'] / 'real16'
    checks = []
    for epoch in range(1, 5):
        path = run / f'epoch{epoch}'; done = read(path / 'COMPLETE.json')
        ranks = [read(path / f'rank{rank:02d}_FINAL.json') for rank in range(16)]
        assert done['engineering_only'] and done['calls'] == 0
        assert len({row['weights_sha256'] for row in ranks}) == 1
        exposure = [i for rank in range(16) for i in read(path / f'rank{rank:02d}_EXPOSURE.json')['indices']]
        assert len(exposure) == len(set(exposure)) == 32
        assert any(row['gradient'] > 0 for row in done['trace'])
        checks.append(dict(epoch=epoch, calls=0, unique_global_first_batch=32))
    atomic(BASE / 'REAL16_GATE.json', dict(status='PASS_SUPPLEMENT_IL_V2_LIGHT_REAL16',
        time=stamp(), checks=checks, all16_rank_weights_equal=True), True)


def score_pack():
    check_code(); devices = os.environ['CUDA_VISIBLE_DEVICES'].split(','); assert len(devices) == 3
    folder = BASE / 'score_pack'; folder.mkdir(parents=True, exist_ok=True)
    children = []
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
    atomic(folder / 'COMPLETE.json', dict(status='COMPLETE_SUPPLEMENT_IL_V2_LIGHT_SCORE_PACK',
        time=stamp(), models=3, one_training_process_per_GPU=True), True)


def accept():
    check_code()
    import numpy as np
    from b13_v2_policy_math import compose
    meta = read(NV / 'resources/DATA.json'); models = []; scores = {pop: [] for pop in ['TRAIN', 'TUNE', 'TEST']}
    for path in configs():
        cfg = read(path); run = WF / 'scorers' / cfg['name'] / 'formal'
        done = read(run / 'COMPLETE.json'); assert not done['engineering_only']
        selection = read(run / 'SELECTION.json'); curves = [read(run / f'epoch{epoch}/evaluation/TUNE/COMPLETE.json') for epoch in range(5)]
        epoch = max(curves, key=lambda row: (row['ePDMS'], -row['epoch']))['epoch']
        assert epoch == selection['epoch'] == done['main_epoch'] and not selection['uses_TEST']
        for e in range(1, 5):
            p = WF / 'runs' / cfg['name'] / f'formal/epoch{e}'; trained = read(p / 'COMPLETE.json')
            assert trained['calls'] == 0 and trained['exposed'] == 32768 and not trained['engineering_only']
            assert sha(trained['weights']['path']) == trained['weights']['sha256']
            ranks = [read(p / f'rank{rank:02d}_FINAL.json') for rank in range(16)]
            assert len({row['weights_sha256'] for row in ranks}) == 1
            assert any(row['gradient'] > 0 for row in trained['trace'])
            assert read(run / f'epoch{e}/COMPLETE.json')['exposed'] == 85813
        pred = read(WF / 'predictions' / cfg['name'] / 'formal/COMPLETE.json')
        assert pred['scenes'] == 115434 and not pred['uses_actual_nine_trajectories_as_input']
        assert sha(pred['result']['path']) == pred['result']['sha256']
        feedback = read(cfg['feedback']); arrays = feedback['arrays']
        terms = np.load(arrays['terms'], mmap_mode='r'); edges = np.load(arrays['edge'], mmap_mode='r')
        previous = np.load(feedback['previous']); rows = []
        for pop in scores:
            receipt = run / f'epoch{epoch}/evaluation/{pop}/COMPLETE.json'; result = read(receipt)
            assert sha(result['result']['path']) == result['result']['sha256']
            with np.load(result['result']['path']) as z:
                ids = np.array(meta['indices'][pop]); assert np.array_equal(ids, z['indices'])
                assert z['scores'].shape == (len(ids), 11) and np.isfinite(z['scores']).all()
                assert np.array_equal(z['choice'], z['scores'].argmax(1))
                where = {int(i): j for j, i in enumerate(ids)}
                p = np.array([where.get(int(previous[i]), -1) for i in ids])
                selected = compose(terms[ids], edges[ids], p, z['choice'])
                baseline = compose(terms[ids], edges[ids], p, np.zeros(len(ids), np.int64))
                assert np.max(abs(selected - z['selected_per_noise'])) < 1e-10
                assert np.max(abs(baseline - z['Base_per_noise'])) < 1e-10
                assert abs(selected.mean() - result['ePDMS']) < 1e-10
                scores[pop].append(float(selected.mean()))
            rows.append(dict(population=pop, ePDMS=result['ePDMS'], Base_ePDMS=float(baseline.mean()),
                delta=result['delta'], source=ref(receipt)))
        models.append(dict(seed=cfg['seed'], name=cfg['name'], epoch=epoch, config=ref(path), rows=rows))
    main = read(RUN / 'workflow/MAIN_SELECTION.json')
    statistics = {pop: dict(mean=float(np.mean(values)), training_seed_SD=float(np.std(values, ddof=1)),
        values=values, formal_core_ePDMS=main['statistics'][pop]['mean'],
        delta_core=float(np.mean(values) - main['statistics'][pop]['mean'])) for pop, values in scores.items()}
    atomic(BASE / 'ACCEPTANCE.json', dict(status='PASS_SUPPLEMENT_IL_V2_LIGHT_FULL_ORDINARY_THREE_SEEDS',
        time=stamp(), models=models, statistics=statistics, source_main=ref(RUN / 'workflow/MAIN_SELECTION.json'),
        exact_mixed_policy_EC_recomputed=True, same_frozen_K10_L15_candidates=True,
        no_Oracle_used_as_ordinary=True, no_TEST_epoch_selection=True), True)
    print('IL_V2_LIGHT_ORDINARY_ACCEPTED', statistics['TEST'], flush=True)


def report():
    check_code()
    import numpy as np
    from b13_report import write, table
    from b13_finalize_reports import validate_html
    done = read(BASE / 'ACCEPTANCE.json')
    assert done['status'] == 'PASS_SUPPLEMENT_IL_V2_LIGHT_FULL_ORDINARY_THREE_SEEDS'
    main = read(RUN / 'workflow/MAIN_SELECTION.json')
    baseline = next(g for g in read(RUN / 'workflow/FINAL_ACCEPTANCE.json')['groups'] if g['K'] == 10 and g['dose'] == 1.5)
    own = []; reference = []; meta = read(NV / 'resources/DATA.json'); ids = np.array(meta['indices']['TEST'])
    for collection, target in [(done['models'], own), (baseline['models'], reference)]:
        for model in collection:
            row = next(r for r in model['rows'] if r['population'] == 'TEST' and r.get('main', True))
            receipt = read(row['source']['path'])
            with np.load(receipt['result']['path']) as z:
                assert np.array_equal(ids, z['indices']); target.append(z['selected_per_noise'].mean(1))
    delta = np.stack(own).mean(0) - np.stack(reference).mean(0)
    sessions = np.array([meta['rows'][int(i)]['session'] for i in ids])
    names, inverse = np.unique(sessions, return_inverse=True)
    counts = np.bincount(inverse); sums = np.bincount(inverse, weights=delta)
    draws = np.random.default_rng(2026110602).integers(len(names), size=(5000, len(names)))
    interval = np.quantile(sums[draws].sum(1) / counts[draws].sum(1), [.025, .975]).tolist()
    rows = []
    for pop in ['TRAIN', 'TUNE', 'TEST']:
        value = done['statistics'][pop]; base = main['statistics'][pop]['Base_ePDMS']
        rows.append([pop, f'{base:.4f}', f'{value["mean"]:.4f}', f'{value["training_seed_SD"]:.4f}',
            f'{value["mean"] - base:+.4f}', f'{main["statistics"][pop]["mean"]:.4f}', f'{value["delta_core"]:+.4f}'])
    models = [[m['seed'], m['epoch'], *[f'{next(r["ePDMS"] for r in m["rows"] if r["population"] == pop):.4f}'
        for pop in ['TRAIN', 'TUNE', 'TEST']]] for m in done['models']]
    comparison = done['statistics']['TEST']['delta_core']
    conclusion = ('本预算下直接读出低于正式三步方案，支持保留原动作模型提供的行为先验。' if comparison < -.05 else
        '两条路线的普通成绩接近，需要结合区间判断；不能据此预设三步方案必要。' if comparison <= .05 else
        '本次直接读出更高，说明正式三步路线并非该设置下的唯一有效选择。')
    artifact = write('supplement_il_v2_e2e.html', 'IL／v2端到端补充：直接Token行为读出与三步辅助', [
        ('结论与完整普通成绩', '<p>' + conclusion + '</p>' + table(
            ['范围', 'IL Base', '直接读出均值', 'seed SD', '直接读出ΔBase', '正式三步均值', '直接−三步'], rows)
            + '<p>两边均为单前视、冻结原IL及同一K10／λ1.5专家库；普通选择来自S0信息，固定沿用S0—S4。这里是实际整组政策ePDMS，不是Oracle，也不是固定Base邻居条件得分。</p>'),
        ('比较改变了什么', '<p>直接路线随机初始化两层注意力、256维、8个轨迹点query，读取修复后的接口Token和车辆状态；三步路线继承原IL动作模型。两者使用相同32768教师样本、四轮终态监督和完整85813例评分训练，F/H均从原生DrivoR初始化、按完整TUNE选轮。直接路线学习率1e−4，原三步1e−5，因此比较完整编码方案，不把差异全部归于层数、参数量或调用次数。</p><p>实际候选轨迹仅用于离线监督与真实评价。两路线推理时都不先生成所有完整原动作候选。该补充没有重新优化专家或更换正式主方法。</p>'),
        ('重复与不确定性', table(['训练seed', 'TUNE选轮', 'TRAIN', 'TUNE', 'TEST'], models)
            + f'<p>TEST直接−三步均值变化{comparison:+.4f}，按{len(names)}个采集会话整组重采样5000次的95%区间为[{interval[0]:+.4f}, {interval[1]:+.4f}]。区间以已训练模型为条件，未做多重比较校正；三seed均值不是部署集成。TEST历史上多次观察，不是全新盲测。</p>'),
        ('协议与证据', '<details><summary>来源、预算和评价边界</summary><p>配置、DSW及真实16卡门、全部预测、逐场景选择、原始反馈和验收保存在<code>'
            + str(BASE) + '</code>。v2六分项监督与实际混合政策EC组合沿用正式流程；没有增添新分项头或以Oracle选模型。此处未新增部署时延测试，不能把RL端的旧计时当成IL实测。</p></details>')],
        finalizing=True, notice='完整普通模型端到端消融；不替代原IL/v2正式主结果。')
    atomic(BASE / 'REPORT_DELIVERY.json', dict(status='PASS_SUPPLEMENT_IL_V2_LIGHT_REPORT', time=stamp(),
        report=artifact, source=ref(BASE / 'ACCEPTANCE.json'), TEST_session95CI=interval,
        sessions=len(names), resamples=5000, HTML_validation=validate_html(artifact['path'])), True)


def dispatch():
    check_code(); code = Path(__file__).parent; script = Path(__file__).resolve(); tasks = []
    assert read(BASE / 'DSW_GATE.json')['status'] == 'PASS_SUPPLEMENT_IL_V2_LIGHT_DSW'
    original_done = need(ROOT / 'stage10_single_expert_control_v1/REPORT_DELIVERY.json', 'PASS_B13_K1_NATIVE_COMPLETE_REPORT_DELIVERY')
    first = configs()[0]; name = read(first)['name']
    tasks.append(submit('b13_sup_il_light_real16', code / 'b13_v1_launch.py', ['launch', '--config', first, '--scope', 'real16', '--steps', 2],
        gpu=16, cpu=80, needs=[original_done], priority=125))
    tasks.append(submit('b13_sup_il_light_real16_gate', script, ['gate'], cpu=16,
        needs=[need(WF / 'runs' / name / 'real16/COMPLETE.json', 'COMPLETE_B13_CORE_COURSE')], priority=120))
    preds = []
    for path in configs():
        cfg = read(path); prefix = 'b13_sup_il_light_S' + str(cfg['seed'])
        tasks.append(submit(prefix + '_A', code / 'b13_v1_launch.py', ['launch', '--config', path], gpu=16, cpu=80,
            needs=[need(BASE / 'REAL16_GATE.json', 'PASS_SUPPLEMENT_IL_V2_LIGHT_REAL16')], priority=140))
        tasks.append(submit(prefix + '_pred', code / 'b13_v1_prediction.py', ['pool', '--config', path], gpu=16, cpu=80,
            needs=[need(WF / 'runs' / cfg['name'] / 'formal/COMPLETE.json', 'COMPLETE_B13_CORE_COURSE')], priority=135))
        preds.append(need(WF / 'predictions' / cfg['name'] / 'formal/COMPLETE.json', 'COMPLETE_B13_V1_PREDICTIONS'))
    tasks.append(submit('b13_sup_il_light_FH', script, ['score_pack'], gpu=3, cpu=48, needs=preds, priority=145))
    tasks.append(submit('b13_sup_il_light_accept', script, ['accept'], cpu=24,
        needs=[need(BASE / 'score_pack/COMPLETE.json', 'COMPLETE_SUPPLEMENT_IL_V2_LIGHT_SCORE_PACK')], priority=120))
    tasks.append(submit('b13_sup_il_light_report', script, ['report'], cpu=16,
        needs=[need(BASE / 'ACCEPTANCE.json', 'PASS_SUPPLEMENT_IL_V2_LIGHT_FULL_ORDINARY_THREE_SEEDS')], priority=120))
    atomic(ROOT / 'resources/submissions/supplement_IL_v2_light_v1.json', dict(time=stamp(), tasks=tasks,
        formal_starts_after_original_K1_report=True, no_single_card_DLC_engineering=True,
        exact_formal_K10_L15_main_reference=True), True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['prepare', 'smoke', 'gate', 'score_pack', 'accept', 'report', 'dispatch'])
    globals()[parser.parse_args().action]()
