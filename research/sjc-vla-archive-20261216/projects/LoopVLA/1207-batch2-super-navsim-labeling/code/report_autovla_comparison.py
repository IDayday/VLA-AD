"""Render the paired AutoVLA-D and Super CoC audit in the batch report."""
import json
from html import escape

from select_autovla_comparison import ROOT, read

STUDY_ID = 'autovla-d-super-coc'
EXPANDED_ID = f'{STUDY_ID}-600'
GROUPS = {'all': '配对深审合计', 'random': '随机抽取', 'targeted': '场景补充'}
STRATA = {
    'random': '随机', 'lane_change_or_brake': '变道或减速', 'yield': '让行',
    'vru': '行人或自行车', 'roadworks': '施工或路障', 'left_turn': '左转', 'right_turn': '右转',
}
PREF = {'auto': 'AutoVLA-D 更好', 'super': 'Super 更好', 'close': '相近'}
FIELDS = {
    'critical_components_analysis': '场景要素分析', 'ego_vehicle_motion_analysis': '自车运动分析',
    'trajectory_analysis': '轨迹分析', 'chain_of_causation': '因果链',
}


def cells(*values):
    return '<tr>' + ''.join(f'<td>{value}</td>' for value in values) + '</tr>'


def render_cases(reviews, pairs, folder, highlights):
    cases = []
    for case in reviews:
        p = pairs[case['token']]
        ix = case['audit_id']
        image = f"{folder}/{case['image']}"
        heading = f"{ix:02d} · {STRATA[case['stratum']]} · {PREF[case['preference']]}"
        reason = escape(p['autovla_explanation_clean'])
        meta = escape(' / '.join(p['autovla']['meta_behaviour'].values()))
        yes = escape(', '.join(k for k, v in p['autovla']['critical_objects'].items() if v == 'yes'))
        sup_fields = p['super']['coc'] if p['super'] else {}
        super_text = ''.join(f'<p><b>{label}</b> {escape(sup_fields[key])}</p>'
                             for key, label in FIELDS.items() if sup_fields.get(key))
        if not super_text:
            super_text = '<p>生成失败，原始错误见逐条记录。</p>'
        open_case = ' open' if ix in highlights else ''
        cases.append((ix, f'''<details id="autovla-coc-case-{ix:02d}"{open_case}><summary>{heading} · {case['auto']['total']} / {case['super']['total']}</summary>
<p><code>{p['token']}</code> · <a href="{image}">打开原尺寸画面和真实轨迹</a></p>
<img src="{image}" alt="场景 {ix} 的相机截图和真实轨迹" loading="lazy"
style="width:100%;height:auto;border-radius:.5rem;background:#edf3f1">
<p><b>证据</b> {escape(case['evidence_note'])}</p>
<p><b>AutoVLA-D · {case['auto']['total']} 分</b> {escape(case['auto']['note'])}</p>
<p class="muted">{meta} · {yes}</p><blockquote>{reason}</blockquote>
<p><b>Super · {case['super']['total']} 分</b> {escape(case['super']['note'])}</p>
<blockquote>{super_text}</blockquote></details>'''))
    ordered = sorted(cases, key=lambda pair: (pair[0] not in highlights, pair[0]))
    return ''.join(html for _, html in ordered)


def expanded_section(ref, folder):
    receipt = ROOT / 'comparison-600.json'
    if not receipt.is_file():
        return ''
    combined = read(receipt)
    conclusion = read(ROOT / 'expanded-conclusions.json')
    with (ROOT / 'paired-labels-600.jsonl').open() as stream:
        pairs = {row['token']: row for row in map(json.loads, stream)}
    assert combined['status'] == 'PASS' and combined['cases'] == len(pairs) == 600
    assert combined['manual']['all']['n'] == 72
    groups = [
        ('合计', combined['manual']['all']), ('随机抽样', combined['manual']['random']),
        ('分层补充', combined['manual']['targeted']),
        ('首批', combined['round_manual'][0]['all']), ('新增批', combined['round_manual'][1]['all']),
    ]
    quality_rows = []
    for label, result in groups:
        preference = result['preference']
        quality_rows.append(cells(
            label, result['n'], f"{result['auto']['total']:.1f}", f"{result['super']['total']:.1f}",
            f"{result['delta']:+.1f}",
            ' / '.join(str(preference.get(source, 0)) for source in ('auto', 'super', 'close')),
        ))
    dimensions = ''
    for label, name in [('实际动作 / 40', 'motion'), ('场景事实 / 35', 'facts'), ('因果解释 / 25', 'causation')]:
        totals = combined['manual']['all']
        dimensions += cells(label, f"{totals['auto'][name]:.1f}", f"{totals['super'][name]:.1f}")
    style_rows = ''
    for label, metric in [
        ('合计', combined['text']['all']), ('随机抽样', combined['text']['random']),
        ('分层补充', combined['text']['targeted']),
        ('首批', read(ROOT / 'text-metrics.json')['all']),
        ('新增批', read(ROOT / 'round-2/text-metrics.json')['all']),
    ]:
        style_rows += cells(
            label, metric['paired'], metric['auto_explanation']['words_median'],
            metric['super_coc']['words_median'], metric['super_all_fields']['words_median'],
            metric['super_only_chain'],
        )
    field_counts = '、'.join(f"{label} {combined['text']['all']['super_fields'].get(key, 0)}"
                            for key, label in FIELDS.items())
    evidence = render_cases(combined['reviews'][36:], pairs, folder, set(conclusion['highlight_ids']))
    paragraphs = ''.join(f'<p>{escape(p)}</p>' for p in conclusion['quality'])
    style_notes = ''.join(f'<p>{escape(p)}</p>' for p in conclusion['style'])
    return f'''<section id="{EXPANDED_ID}">
<h2>AutoVLA-D 与 Super · 扩样至 600 条</h2>
<p><strong>{escape(conclusion['summary'])}</strong></p>
<div class="metrics"><div class="metric">有效同场景配对<strong>{combined['labeled']}/{combined['cases']}</strong></div>
<div class="metric">相机与轨迹逐条深审<strong>72</strong></div></div>
<h3>CoC 质量</h3>
<table><thead><tr><th>样本</th><th>深审条数</th><th>AutoVLA-D</th><th>Super</th><th>Super 差值</th><th>AutoVLA-D 优 / Super 优 / 相近</th></tr></thead>
<tbody>{''.join(quality_rows)}</tbody></table>
{paragraphs}
<details><summary>质量分项</summary>
<table><thead><tr><th>分项</th><th>AutoVLA-D</th><th>Super</th></tr></thead><tbody>{dimensions}</tbody></table>
<p>同一评审知道标签来源，按实际动作 40 分、场景事实 35 分和因果解释 25 分评定。相差 5 分起记偏好。两批沿用前 4 秒的共同核验窗，并另行读 Super 的后续描述。<a href="{folder}/review-rubric.md">评分量表</a></p></details>
<h3>写作风格</h3>
<table><thead><tr><th>样本</th><th>配对</th><th>AutoVLA-D 解释中位词数</th><th>Super 因果链中位词数</th><th>Super 全字段中位词数</th><th>Super 只输出因果链</th></tr></thead>
<tbody>{style_rows}</tbody></table>
<p>Super 字段非空覆盖为{field_counts}。300 条随机样本加 300 条分层补充样本，覆盖 {combined['logs']} 个日志和 {combined['sessions']} 个采集 session。</p>
{style_notes}
<h3>新增样本的配对画面与判读</h3>
{evidence}
<details><summary>输入、原文和运行凭据</summary>
<p>新增批次使用发布版 Super、同一官方生成入口与 DSW 单卡。按 token 排除首批 300 条，分别冻结 150 条随机和 150 条补充。AutoVLA-D 采用单帧前视及 4 秒专家未来，Super 采用多视角历史及 6.4 秒实测未来。比较范围为这两套标注流程。</p>
<p><a href="{folder}/paired-labels-600.jsonl">600 条配对原文和轨迹</a> · <a href="{folder}/comparison-600.json">合并统计与 72 条深审</a> · <a href="{folder}/round-2/manifest.json">新增 300 条清单</a> · <a href="{folder}/round-2/cohort.json">新增抽样回执</a></p>
<p><a href="{folder}/round-2/review.tsv">新增逐条判读</a> · <a href="{folder}/round-2/evidence.json">新增相机和轨迹证据</a> · <a href="{folder}/round-2/super/rank-00-receipt.json">新增单卡回执</a> · <a href="{folder}/round-2/dsw-inference.log">推理日志</a> · <a href="{ref}/code/combine_autovla_comparison.py">去重和合并统计入口</a></p>
</details></section>'''


def section(ref):
    accepted = ROOT / 'review-accepted.json'
    if not accepted.is_file():
        return '', ''
    quality = read(accepted)
    conclusion = read(ROOT / 'conclusions.json')
    style = read(ROOT / 'text-metrics.json')
    cohort = read(ROOT / 'cohort.json')
    run = read(ROOT / 'super/rank-00-receipt.json')
    folder = f'{ref}/work/{ROOT.name}'
    with (ROOT / 'paired-labels.jsonl').open() as stream:
        pairs = {row['token']: row for row in map(json.loads, stream)}
    n = quality['manual']['all']['n']
    m = style['all']['paired']
    assert quality['status'] == 'PASS' and quality['cases'] == run['total'] == 300 and n == 36
    assert m == run['completed'] == len(pairs) - run['failed']
    recovery = ''
    if (ROOT / 'interruption.json').is_file():
        event = read(ROOT / 'interruption.json')
        recovery = (f"<p>第一段在 {event['completed_at_interrupt']} 条落盘后收到终止信号。"
                    "续跑按已落盘 token 接续相同的权重与逐 token 种子。"
                    f'<a href="{folder}/interruption.json">中断回执</a> · '
                    f'<a href="{folder}/dsw-resume.log">续跑日志</a></p>')

    bullets = ''.join(f'<p>{escape(item)}</p>' for item in conclusion['overview'])
    table = ''
    for key, name in GROUPS.items():
        set_ = quality['manual'][key]
        tally = set_['preference']
        table += cells(f"{name} · {set_['n']}", f"{set_['auto']['total']:.1f}",
                       f"{set_['super']['total']:.1f}", f"{set_['delta']:+.1f}",
                       f"{tally.get('auto', 0)} / {tally.get('super', 0)} / {tally.get('close', 0)}")
    dimensions = ''
    for label, key in [('实际动作 / 40', 'motion'), ('场景事实 / 35', 'facts'), ('因果解释 / 25', 'causation')]:
        q = quality['manual']['all']
        dimensions += cells(label, f"{q['auto'][key]:.1f}", f"{q['super'][key]:.1f}")
    lengths = ''
    for group, label in [('all', '全部有效配对'), ('random', '随机样本'), ('targeted', '补充场景')]:
        metric = style[group]
        lens = [str(metric[k]['words_median']) for k in ('auto_explanation', 'super_coc', 'super_all_fields')]
        lengths += cells(label, metric['paired'], *lens)
    field_counts = '、'.join(f"{label} {style['all']['super_fields'].get(key, 0)}"
                            for key, label in FIELDS.items())
    case_html = render_cases(quality['reviews'], pairs, folder, set(conclusion['highlight_ids']))
    overlap = cohort['autovla_loopvla_overlap']
    single_sentence = escape(conclusion['summary'])
    style_notes = ''.join(f'<p>{escape(p)}</p>' for p in conclusion['style'])
    scope = ''.join(f'<p>{escape(p)}</p>' for p in conclusion['scope'])
    expansion = expanded_section(ref, folder)
    navigation = (f'<a href="#{EXPANDED_ID}">两套 CoC · 600 条</a>' if expansion else
                  f'<a href="#{STUDY_ID}">两套 CoC 配对复核</a>')
    return navigation, expansion + f'''<section id="{STUDY_ID}">
<h2>AutoVLA-D 与 Super · NAVTRAIN CoC</h2>
<p><strong>{single_sentence}</strong></p>
{bullets}
<div class="metrics"><div class="metric">有效同场景配对<strong>{m}/{run['total']}</strong></div>
<div class="metric">相机与轨迹逐条深审<strong>{n}</strong></div></div>
<h3>CoC 质量</h3>
<table><thead><tr><th>深审样本</th><th>AutoVLA-D</th><th>Super</th><th>Super 差值</th><th>AutoVLA-D 优 / Super 优 / 相近</th></tr></thead>
<tbody>{table}</tbody></table>
<p>同一案例两套 CoC 共用真实动作、相机与目标日志。相差至少 5 分记为有意义偏好。前 4 秒使用共同口径，Super 明确的后续描述单列观察。</p>
<details><summary>分项评分与评分方式</summary>
<table><thead><tr><th>分项</th><th>AutoVLA-D</th><th>Super</th></tr></thead><tbody>{dimensions}</tbody></table>
<p><a href="{folder}/review-rubric.md">逐项评分量表</a> · <a href="{folder}/review.tsv">逐条人工判读</a></p></details>
<h3>写作风格</h3>
<table><thead><tr><th>同场景样本</th><th>对数</th><th>AutoVLA-D 解释词数中位数</th><th>Super 因果链词数中位数</th><th>Super 全字段合并词数中位数</th></tr></thead>
<tbody>{lengths}</tbody></table>
<p>Super 字段非空覆盖为{field_counts}，仅因果链非空 {style['all']['super_only_chain']} 条。AutoVLA-D 词数统计移除了外层 thinking 标签，发布原文完整保留。</p>
{style_notes}
<h3>配对画面与判读</h3>
{case_html}
<h3>样本与适用范围</h3>
<p>AutoVLA-D 原始发布 {cohort['autovla_source_rows']:,} 条，对齐 LoopVLA 的 TRAIN {overlap['TRAIN']:,}、TUNE {overlap['TUNE']:,}、NAVTEST {overlap['TEST']:,}。从同时属于两项目 TRAIN 且有实测轨迹的 {cohort['eligible_train']:,} 条中抽取 150 条随机样本和 150 条分层补充样本。覆盖 {cohort['train_logs']} 个日志。Super 使用发布权重，DSW 单张 PPU-ZW810E，输入为截至 t0 的六槽四帧相机上下文及真实历史和 6.4 秒实测未来。</p>
{scope}
<details><summary>数据、程序与执行凭据</summary>
<p><a href="{folder}/PLAN.md">抽审计划</a> · <a href="{folder}/cohort.json">交集与抽样覆盖</a> · <a href="{folder}/source-release.json">发布来源核对</a> · <a href="{folder}/manifest.json">300 条清单</a> · <a href="{folder}/paired-labels.jsonl">两套标注与真实轨迹</a> · <a href="{folder}/text-metrics.json">风格统计</a> · <a href="{folder}/evidence.json">原始图像和轨迹来源</a> · <a href="{folder}/review-accepted.json">复核验收</a></p>
<p><a href="{folder}/super/rank-00-receipt.json">单卡回执</a> · <a href="{folder}/dsw-inference.log">推理日志</a> · <a href="{ref}/code/select_autovla_comparison.py">抽样入口</a> · <a href="{ref}/code/autovla_comparison.py">证据与统计入口</a> · <a href="{ref}/code/annotate.py">生成入口</a> · <a href="{ref}/code/accept_autovla_comparison.py">验收入口</a></p>
{recovery}
<p><a href="https://github.com/ShivaTeam/AutoVLA-D#release">AutoVLA-D 官方发布</a> · <a href="https://arxiv.org/html/2611.12382v1#A3">AutoVLA-D 论文标注提示</a> · <a href="https://github.com/NVlabs/alpamayo2/blob/59776920bbd981f2c989213bba5ee8594e71ed1d/README.md#text-task-notebooks">NVIDIA 官方自动标注</a></p>
</details></section>'''
