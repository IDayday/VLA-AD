"""Add explicit, source-derived scientific conclusions to the final reports."""
from pathlib import Path
import hashlib
import html
import json

from report_base_sections_clear_v1 import render as base_render


def read(path):
    return json.loads(Path(path).read_text())


def ref(path):
    path = Path(path)
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def table(headers, rows, css_class='interpretation-table'):
    return '<div class="tablebox"><table class="' + css_class + '"><thead><tr>' + ''.join(
        '<th>' + html.escape(str(x)) + '</th>' for x in headers
    ) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join('<td>' + html.escape(str(x)) + '</td>' for x in row) + '</tr>' for row in rows
    ) + '</tbody></table></div>'


def render(root, models, baseline):
    sections = base_render(root, models, baseline)
    assert len(models) == 22
    main = baseline['TEST']
    metric = lambda model: model['result']['population_metrics']['TEST']['ePDMS']
    oracle = lambda model: next(row['Oracle_ePDMS'] for row in model['result']['Oracle']
                               if row['population'] == 'TEST')
    random = {}
    for kind in ['A1_SHUFFLE', 'A3_RANDOM_GROUP', 'A4_RANDOM384']:
        group = [model for model in models if model['kind'] == kind]
        assert len(group) == 3
        random[kind] = dict(mean=sum(map(metric, group)) / 3,
                            minimum=min(map(metric, group)), maximum=max(map(metric, group)),
                            max_Oracle=max(map(oracle, group)))
    independent_random = random['A4_RANDOM384']
    assert independent_random['max_Oracle'] < main
    sections['frontend'] = (
        '<section id="frontend_findings"><h2>结论：方向的来源，比任意增加扰动更重要</h2>'
        '<p>三套跨会话打乱配对的普通TEST均值为'
        f"{random['A1_SHUFFLE']['mean']:.4f}，大小匹配随机分组为{random['A3_RANDOM_GROUP']['mean']:.4f}，"
        f"独立随机384维偏置为{independent_random['mean']:.4f}，均低于冻结主方法{main:.4f}。"
        f"随机384维三库中最高Oracle也只有{independent_random['max_Oracle']:.4f}，低于主方法的普通成绩。"
        '这部分差距不能只归因于选择器：随机库本身也没有提供同样好的候选。</p>'
        '<p>这些对照支持同场景配对、方向分组与修复方向来源的整体价值。随机384维对照同时改变方向和空间约束，'
        '不能将其全部差距单独归因于D48投影。三个构库重复也不能代替多个训练种子的重复。</p></section>'
    ) + sections['frontend']
    dimensions = {model['dimension']: model for model in models if model['kind'] == 'A2_DIMENSION'}
    assert set(dimensions) == {4, 8, 12, 16, 24, 96, 192, 384}
    high = {dimension: metric(dimensions[dimension]) for dimension in [24, 96, 192, 384]}
    high[48] = main
    span = max(high.values()) - min(high.values())
    lower_rows = []
    for dimension in [4, 8, 12, 16]:
        model = dimensions[dimension]
        result = model['result']
        lo, hi = result['TEST_session_paired_95pct']
        lower_rows.append([f'D{dimension}', f'{metric(model):.4f}',
                           f"{result['main_TEST_delta']:+.4f}", f'[{lo:+.4f}, {hi:+.4f}]'])
    sections['dimension'] = (
        '<section id="dimension_findings"><h2>结论：中高维结果接近，更低维单独检验</h2>'
        f'<p>D24／48／96／192／384的普通TEST范围为{min(high.values()):.4f}—{max(high.values()):.4f}，'
        f'最大差仅{span:.4f}分。全384维为{metric(dimensions[384]):.4f}，与D48接近。'
        '当前固定中心配方没有显示全维会明显过拟合，也不能据此证明48维是唯一必要的选择。</p>'
        '<p>下表补齐更低维的普通模型。区间是会话配对区间；跨零意味着本次没有分出明确差异，'
        '并非证明两方案等价，也不代表训练种子波动已经被排除。</p>'
        + table(['空间', '普通TEST', '对冻结D48差值', '会话配对95%区间'], lower_rows)
        + '<p>各空间保持同一分组和物理幅度，但实际修复向量随投影变化。这里使用固定偏置，'
        '不将结论扩大为所有全维条件MLP的泛化表现。</p></section>'
    ) + sections['dimension']
    k_models = {model['K']: model for model in models if model['kind'] == 'A5_K'}
    assert set(k_models) == {1, 4, 8, 16}
    k_values = {k: metric(model) for k, model in k_models.items()}
    k_values[32] = main
    assert oracle(k_models[1]) < main
    sections['curves'] = (
        '<section id="K_findings"><h2>结论：单个全局固定中心不够，多专家收益逐渐收窄</h2>'
        '<p>K1／4／8／16／32的普通TEST依次为'
        + '／'.join(f'{k_values[k]:.4f}' for k in [1, 4, 8, 16, 32])
        + f'。K1的Oracle仅{oracle(k_models[1]):.4f}，已低于主方法的普通成绩，'
        '说明一个全局固定方向无法替代这组多模式修复。该结论不否定更强的单个条件修复器。</p>'
        '<p>这条曲线固定场景曝光与初始化；候选数和计算量随K增加。每点只有一个匹配训练种子，'
        '不把本次较大K更高的观察当成所有数据或预算下的最优规律。原图成本另表给出。</p></section>'
    ) + sections['curves']
    direct = next(model for model in models if model['kind'] == 'A6_DIRECT')
    fb = read(baseline['feedback']['path'])
    main_oracle = next(row['Oracle_ePDMS'] for row in fb['rows'] if row['population'] == 'TEST')
    native = read(root / 'accepted/A7_OFFICIAL_NAV2_REFERENCE_V1.json')
    sections['selection'] = (
        '<section id="selection_findings"><h2>行为编码对照的结论</h2>'
        f'<p>直接候选读出的普通TEST为{metric(direct):.4f}，三步主方法为{main:.4f}，'
        f'本次相差{main - metric(direct):.4f}分。结果支持整个行为映射方案；两组同时存在容量与初始化差异，'
        '不能把全部收益只归因于去噪步数。</p>'
        f"<p>官方Nav2权重、官方v2系数、原生四视角、零适配实际轨迹评分为"
        f"{native['population_metrics']['TEST']['ePDMS']:.4f}。它与已训练的前视内部选择在权重、适配和视野上都有差异，"
        '因此保留为现成系统参照，不据此断言内部材料比真实轨迹拥有更多信息。</p></section>'
    )
    summary_rows = [
        ['配对与方向', f"随机384维均值{independent_random['mean']:.4f}",
         '学到的修复方向提供更好的候选；与随机方向的差距不只来自选择失败。'],
        ['专家数量', f'K1 {k_values[1]:.4f} → K32 {main:.4f}',
         '本固定算子族需要多种修法；收益随数量增加逐渐收窄。'],
        ['空间维度', f'D24—384普通最大差{span:.4f}',
         '未观察到D48性能必要性或全维明显过拟合，更低维点按完整结果判断。'],
        ['行为摘要', f'直接读出{metric(direct):.4f}；三步主方法{main:.4f}',
         '整体行为编码方案有用；容量、初始化也不同，不能把全部差距只算在步数上。'],
        ['现成评分器', f"官方Nav2零适配{native['population_metrics']['TEST']['ePDMS']:.4f}",
         '保留为实际轨迹参照；它同时改变权重、训练适配与视野，不是纯候选材料对照。'],
        ['仍未兑现的上限', f'联合Oracle {main_oracle:.4f}；差{main_oracle - main:.4f}',
         '候选足够好与普通选择准确仍有差距；本批不将其唯一归因于信息缺失。'],
    ]
    sections['summary'] = (
        '<section id="conclusion_findings"><h2>本批最明确的收获与尚未证明的部分</h2>'
        '<style>.interpretation-summary th:nth-child(3),.interpretation-summary td:nth-child(3){text-align:left}</style>'
        + table(['问题', '核心观察', '结论及边界'], summary_rows, 'interpretation-summary')
        + '<p>主方法保留冻结时选定的D48／K32／λ1代表。后来的维度消融即使出现微小更高TEST观察，'
        '也不自动改写比较基准。TEST已经参与历史研究，所有结论保留这一限制。</p></section>'
    ) + sections['summary']
    evidence = dict(
        status='FROZEN_SOURCE_DERIVED_FINAL_INTERPRETATIONS',
        baseline=ref(root / 'resources/NEW_BASELINE.json'),
        source_results=[model['receipt'] for model in models],
        random_construction_statistics=random, high_dimension_values=high,
        high_dimension_TEST_span=span, low_dimension_rows=lower_rows,
        K_TEST_values=k_values, main_Oracle=main_oracle,
        main_selection_gap=main_oracle - main,
        summary_rows=summary_rows,
    )
    target = root / 'resources/FINAL_INTERPRETATION_EVIDENCE_V1.json'
    if target.exists():
        assert read(target) == json.loads(json.dumps(evidence))
    else:
        with target.open('x') as handle:
            json.dump(evidence, handle, ensure_ascii=False, indent=2)
            handle.write('\n')
    return sections
