"""Stage S225 as an additive chapter; preserve the accepted native report."""
from half_common_v1 import *
import base64
import html
import shutil


def table(headers, rows, left=()):
    def cells(tag, row):
        return ''.join('<' + tag + (' class="left"' if j in left else '') + '>' +
                       html.escape(str(value)) + '</' + tag + '>'
                       for j, value in enumerate(row))
    return '<div class="scroll"><table><thead><tr>' + cells('th', headers) + \
        '</tr></thead><tbody>' + ''.join('<tr>' + cells('td', row) + '</tr>'
                                       for row in rows) + '</tbody></table></div>'


def statistics(half, main, base, sessions):
    import numpy as np
    delta = (half - main).mean(1)
    unique, inverse = np.unique(sessions, return_inverse=True)
    sums = np.bincount(inverse, weights=delta)
    counts = np.bincount(inverse)
    draws = np.random.default_rng(20261116).integers(0, len(unique), (5000, len(unique)))
    boot = sums[draws].sum(1) / counts[draws].sum(1)
    quality = base.mean(1)
    masks = [quality < 70, (quality >= 70) & (quality <= 90), quality > 90]
    groups = []
    for label, mask in zip(['<70', '[70,90]', '>90'], masks):
        entry = dict(group=label, scenes=int(mask.sum()))
        for name, values in [('half', half), ('main', main)]:
            change = (values - base).mean(1)
            entry[name] = dict(ePDMS=float(values[mask].mean()),
                               delta_Base=float(change[mask].mean()),
                               contribution=float(change[mask].sum() / len(change)))
        entry['half_minus_main'] = float(delta[mask].mean())
        entry['half_minus_main_contribution'] = float(delta[mask].sum() / len(delta))
        groups.append(entry)
    return dict(mean_half_minus_main=float(delta.mean()),
                session_paired_95CI=np.quantile(boot, [.025, .975]).tolist(),
                sessions=int(len(unique)), groups=groups,
                half_per_noise=half.mean(0).tolist(), main_per_noise=main.mean(0).tolist(),
                scene_improved=int((delta > 1e-9).sum()),
                scene_worse=int((delta < -1e-9).sum()),
                scene_tied=int((abs(delta) <= 1e-9).sum()))


def main():
    runtime = ROOT / 'runtime/report'
    runtime.mkdir(parents=True, exist_ok=True)
    os.environ['MPLCONFIGDIR'] = str(runtime / 'matplotlib')
    os.environ['XDG_CACHE_HOME'] = str(runtime / 'cache')
    os.environ['TMPDIR'] = str(runtime)
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    native_root = B16 / 'stage2_native_posttraining_v1'
    prior_path = native_root / 'acceptance/SIX_GROUPS_FINAL_ACCEPTANCE_V1.json'
    prior = read(prior_path)
    assert prior['status'] == 'PASS_NATIVE_SIX_LOGICAL_GROUPS_EIGHT_DECLARED_RUNS_AND_COMBINED_REPORT'
    target = Path(prior['report']['path'])
    assert ref(target) == prior['report'], 'Do not overwrite an unreviewed edit.'
    archive = ROOT / 'source_audit/prior_native_accepted'
    archive.mkdir(parents=True, exist_ok=True)
    for source in [target, prior_path]:
        destination = archive / source.name
        assert not destination.exists()
        shutil.copy2(source, destination)
        assert sha(destination) == sha(source)
    accepted_path = ROOT / 'accepted/B16_S225_K32_L05_S20261027.json'
    accepted = read(accepted_path)
    assert accepted['status'] == 'PASS_B16_FULL_ORDINARY_SELECTED_POLICY'
    assert accepted['nominal_lambda'] == .5 and accepted['effective_alpha'] == 1.
    baseline = read(B16 / 'resources/NEW_BASELINE.json')
    assert baseline['dose'] == 1. and baseline['native_alpha'] == 2.
    cfg = read(accepted['config']['path'])
    cfg_main = read(baseline['config']['path'])
    assert cfg['seed'] == baseline['seed'] == 20261027
    for key in ['course', 'epochs', 'global_batch', 'learning_rate', 'reset_optimizer_at',
                'driver_conditions', 'native_head_source', 'teacher_count']:
        assert cfg[key] == cfg_main[key], key
    main_teacher = read(cfg_main['behavior_teacher'])
    half_teacher = read(cfg['behavior_teacher'])
    assert np.array_equal(np.load(main_teacher['teacher_final']['path'])['indices'],
                          np.load(half_teacher['teacher_final']['path'])['indices'])
    assert cfg.get('delta_multiplier', 1.) == 1.
    meta = read(W / '1102-navsim_v2_epdms_evaluation/resources/DATA.json')
    main_feedback = read(baseline['feedback']['path'])
    main_epoch_root = Path(baseline['scorer']['path']).parent
    populations = []
    main_rows, oracle_rows, group_rows, noise_rows = [], [], [], []
    for pop, count in [('TRAIN', 85813), ('TUNE', 17475), ('TEST', 12146)]:
        half_metric_ref = accepted['population_metrics'][pop]['source']
        assert ref(half_metric_ref['path']) == half_metric_ref
        half_metric = read(half_metric_ref['path'])
        main_metric_path = main_epoch_root / f'evaluation/{pop}/COMPLETE.json'
        main_metric = read(main_metric_path)
        for metric in [half_metric, main_metric]:
            assert metric['scenes'] == count and metric['choice_fixed_for_S0_S4']
            assert metric['ordinary'] and metric['single_front'] and metric['exact_selected_policy_EC']
            assert ref(metric['result']['path']) == metric['result']
        half_z = np.load(half_metric['result']['path'])
        main_z = np.load(main_metric['result']['path'])
        assert np.array_equal(half_z['indices'], main_z['indices'])
        assert np.array_equal(half_z['Base_per_noise'], main_z['Base_per_noise'])
        half_values, main_values = half_z['selected_per_noise'], main_z['selected_per_noise']
        base = main_z['Base_per_noise']
        assert half_values.shape == main_values.shape == base.shape == (count, 5)
        assert np.isfinite(half_values).all() and np.isfinite(main_values).all()
        sessions = np.array([meta['rows'][int(i)]['session'] for i in main_z['indices']])
        stats = statistics(half_values, main_values, base, sessions)
        half_oracle = next(row for row in accepted['Oracle'] if row['population'] == pop)
        main_oracle = next(row for row in main_feedback['rows'] if row['population'] == pop)
        for row in [half_oracle, main_oracle]:
            assert row['scenes'] == count and row['fixed_scene_choice_S0_S4']
            assert row['not_an_ordinary_result'] and ref(row['result']['path']) == row['result']
            z = np.load(row['result']['path'])
            assert np.array_equal(z['indices'], main_z['indices'])
            assert abs(float(z['selected_ePDMS'].mean()) - row['Oracle_ePDMS']) < 1e-9
        entry = dict(population=pop, scenes=count, indices=main_z['indices'].tolist(),
                     half_metric=half_metric_ref, main_metric=ref(main_metric_path),
                     half_oracle=half_oracle, main_oracle=main_oracle,
                     half_ePDMS=float(half_values.mean()), main_ePDMS=float(main_values.mean()),
                     Base_ePDMS=float(base.mean()),
                     half_Base_choice_fraction=float((half_z['choice'] == 0).mean()),
                     main_Base_choice_fraction=float((main_z['choice'] == 0).mean()), **stats)
        populations.append(entry)
        ci = stats['session_paired_95CI']
        main_rows.append([pop, count, f'{entry["Base_ePDMS"]:.4f}',
                          f'{entry["main_ePDMS"]:.4f}', f'{entry["half_ePDMS"]:.4f}',
                          f'{entry["half_ePDMS"]-entry["Base_ePDMS"]:+.4f}',
                          f'{stats["mean_half_minus_main"]:+.4f}', f'[{ci[0]:+.4f}, {ci[1]:+.4f}]'])
        oracle_rows.append([pop, f'{main_oracle["Oracle_ePDMS"]:.4f}',
                            f'{half_oracle["Oracle_ePDMS"]:.4f}',
                            f'{half_oracle["Oracle_ePDMS"]-main_oracle["Oracle_ePDMS"]:+.4f}',
                            f'{100*entry["main_Base_choice_fraction"]:.2f}%',
                            f'{100*entry["half_Base_choice_fraction"]:.2f}%'])
        noise_rows.append([pop, 'λ1'] + [f'{v:.4f}' for v in stats['main_per_noise']])
        noise_rows.append([pop, 'λ0.5'] + [f'{v:.4f}' for v in stats['half_per_noise']])
        for group in stats['groups']:
            group_rows.append([pop, group['group'], group['scenes'],
                               f'{group["main"]["delta_Base"]:+.4f}',
                               f'{group["half"]["delta_Base"]:+.4f}',
                               f'{group["half_minus_main"]:+.4f}',
                               f'{group["half_minus_main_contribution"]:+.4f}'])
        assert abs(sum(g['half_minus_main_contribution'] for g in stats['groups']) -
                   stats['mean_half_minus_main']) < 1e-9
    test = populations[-1]
    assert abs(test['mean_half_minus_main'] - accepted['main_TEST_delta']) < 1e-9
    assert np.max(abs(np.array(test['session_paired_95CI']) -
                      accepted['TEST_session_paired_95pct'])) < 1e-9
    folder = ROOT / 'analysis/report'
    folder.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))
    x = np.arange(3)
    for ax, key, title in [(axes[0], 'ePDMS', 'Ordinary fixed-choice policy'),
                           (axes[1], 'oracle', 'Computed hindsight oracle')]:
        for offset, name, color in [(-.17, 'main', '#355d7e'), (.17, 'half', '#69a88d')]:
            y = [d[f'{name}_ePDMS'] if key == 'ePDMS' else d[f'{name}_oracle']['Oracle_ePDMS']
                 for d in populations]
            bars = ax.bar(x + offset, y, width=.32, color=color,
                          label='lambda=1, alpha=2' if name == 'main' else 'lambda=0.5, alpha=1')
            ax.bar_label(bars, fmt='%.3f', fontsize=9, padding=3)
        ax.set_xticks(x, ['TRAIN', 'TUNE', 'TEST'])
        ax.set_ylim(82, 99)
        ax.set_ylabel('ePDMS, mean S0-S4')
        ax.set_title(title)
        ax.grid(axis='y', alpha=.18)
        ax.legend(fontsize=8)
    fig.tight_layout()
    figure = folder / 'half_strength_ordinary_and_oracle.png'
    assert not figure.exists()
    fig.savefig(figure, dpi=180)
    plt.close(fig)
    result = ROOT / 'analysis/HALF_STRENGTH_COMPARISON_V1.json'
    save(result, dict(status='PASS_S225_EXACT_MATCHED_HALF_STRENGTH_COMPARISON',
                      main=ref(B16 / 'resources/NEW_BASELINE.json'),
                      scientific_acceptance=ref(accepted_path),
                      main_config=baseline['config'], half_config=accepted['config'],
                      populations=populations, one_training_seed=20261027,
                      teacher_identity_audit=ref(ROOT / 'acceptance/'
                          'MATCHED_TEACHER_INDICES_AND_NO_DOUBLE_SCALE_V1.json'),
                      actual_prediction_audit=ref(ROOT / 'acceptance/early/'
                          'ROOT_FULL_PREDICTION_OUTPUT_V1.json'),
                      first_actual16_epoch_audit=ref(ROOT / 'acceptance/early/'
                          'ROOT_FIRST_EPOCH_ACTUAL16_V1.json'),
                      exact_teacher_indices_and_order=True, no_double_scaling=True,
                      no_automatic_main_promotion=True, figure=ref(figure),
                      code=ref(__file__), session_bootstrap_repetitions=5000))
    section = '<section id="half-strength"><h2>干预减半：少改一点，是否更容易选对？</h2>'
    section += '<p>正式新主配置使用λ＝1，即原生α＝2、限幅2D0；本组仅把同一组32个物理偏置严格减半，得到λ＝0.5、有效α＝1、限幅1D0。Base保持零。配对来源、D48、K32、专家方向和顺序均不变，三步辅助模型与评分网络分别从相同声明初始化重新训练。</p>'
    section += table(['范围', '场景数', 'IL Base', '主配置λ1', '半力度λ0.5',
                      '半力度−Base', '半力度−主配置', '差值会话95%区间'], main_rows)
    section += f'<p class="note">半力度TEST为{test["half_ePDMS"]:.4f}，相对主配置{test["mean_half_minus_main"]:+.4f}分。此处为同一预定训练seed20261027的一次匹配对照；会话区间描述已训练模型的场景差异，不包含训练seed波动。主配置91.0365保持冻结。</p>'
    section += '<figure><img alt="S225/half_strength_ordinary_and_oracle" src="data:image/png;base64,' + base64.b64encode(figure.read_bytes()).decode() + '"><figcaption>相同构库与训练流程，只改变干预尺度；左为实际普通选择，右为按完整候选真实反馈计算的事后Oracle。Oracle不是可部署成绩，两类分数均重算所选完整策略的相邻EC。</figcaption></figure>'
    section += '<details><summary>力度改变的是候选质量，还是选择行为？</summary>'
    section += table(['范围', 'λ1 Oracle', 'λ0.5 Oracle', 'Oracle变化',
                      'λ1选Base比例', 'λ0.5选Base比例'], oracle_rows)
    section += '<p>Oracle变化反映候选集合可提供的收益变化，普通分数还包含选择能力的影响；Base选择比例只描述部署行为，不等于误干预率。更低力度可能减少损伤，也可能牺牲修复幅度，需同时看两类结果，不能仅凭更温和就推断更好。</p></details>'
    section += '<details><summary>固定质量组：修复与误伤各占多少？</summary>'
    section += table(['范围', '原IL质量组', '场景数', 'λ1相对Base', 'λ0.5相对Base',
                      '半力度组内变化', '对总体差值贡献'], group_rows)
    section += '<p>按原IL五噪声均分固定分为&lt;70、[70,90]和&gt;90，恰90归中间组。总体差值为各组贡献之和；对原IL的改善与半力度相对主配置的差值分开解释。</p></details>'
    section += '<details><summary>完整五噪声结果与匹配训练细节</summary>'
    section += table(['范围', '力度', 'S0', 'S1', 'S2', 'S3', 'S4'], noise_rows)
    section += '<p>A3采用DIRECT3四轮、相同32,768个TRAIN教师场景、global batch32、学习率1e−5和[1,3]优化器重置；F从相同Nav1初始化、当前前视、原六头与损失出发，用全部85,813个真实TRAIN训练四轮，global batch64，完整TUNE选权重。各自真实G5候选反馈、联合评分和选择器均匹配重算，不复用λ1选择结果。普通模型根据S0信息选择一个固定专家用于S0—S4，五个评价噪声不是五个训练seed。原始测试集已在历史研究中使用，本次不宣称盲测。</p>'
    section += '<p>在线结构及候选数量与主方法一致；本组未另测当前新权重的原图端到端时延，不把历史计时写成新实测。物理RMS从2D0降为D0，D0＝0.2133620776740851；静态偏置已经包含λ，动作头前不再次乘尺度。</p>'
    section += '<p>复核入口均位于本批<code>stage2_half_strength_v1/</code>：<code>analysis/HALF_STRENGTH_COMPARISON_V1.json</code>保存本表、分组和原始数组来源；<code>accepted/B16_S225_K32_L05_S20261027.json</code>保存完整科学验收与权重来源；<code>config/S225_K32_L05.json</code>、<code>library/LIBRARY.json</code>和<code>resources/TASK_GRAPH_V1.json</code>记录配置、物理库与执行依赖。正式主配置的既有接受与报告均保留，当前HTML只加入本章节。</p></details></section>'
    old = target.read_text()
    assert '<section id="half-strength">' not in old
    assert '<section id="repeat">' in old
    new = old.replace('<section id="repeat">', section + '<section id="repeat">', 1)
    nav = '<a href="#half-strength">干预力度减半对照</a>'
    new = new.replace('<a href="#repeat">', nav + '<a href="#repeat">', 1)
    stage = folder / 'ablation_comprehensive_with_half_strength.html'
    assert not stage.exists()
    stage.write_text(new)
    save(ROOT / 'acceptance/HALF_REPORT_STAGED_V1.json',
         dict(status='STAGED_S225_ADDITIVE_CHAPTER', report=ref(stage),
              prior_native_acceptance=ref(prior_path), previous_report=prior['report'],
              prior_report_archive=ref(archive / target.name),
              normalized=ref(result), figure=ref(figure), generator=ref(__file__),
              not_yet_promoted=True))
    print('S225_REPORT_STAGED_FOR_VISUAL_AND_INDEPENDENT_QA', flush=True)


if __name__ == '__main__':
    main()
